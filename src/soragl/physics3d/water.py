"""Water that bodies float in, are slowed by, and make waves on.

A box of water with a height-field surface, not particles: numpy needs ~5 ms a step for 300
fluid particles, and this costs the same however big the lake is. Coupling goes both ways:
bodies feel buoyancy and drag and rock on the waves, and the volume they push aside
raises the surface around them.
"""

from dataclasses import dataclass

import numpy as np
import rapier3d as rp

from soragl.graphics.scene3d import Mesh, smooth_vertices
from soragl.physics3d.world import World

GRID = 3  # a shape is cut into up to GRID**3 pieces
BLUR = 2  # times the volume a body pushes aside is smoothed over the grid
CALM = 1e-4  # metres: waves smaller than this are flattened, and then cost nothing
DRIFT = 0.015  # m/s: a floating body moving slower may sleep. Rapier's own limit, 0.4,
# would freeze things that are still slowly rising or sinking


@dataclass(frozen=True)
class _Pieces:
    """A body cut up for the water to push on, in the body's own space."""

    points: np.ndarray  # (n, 3): their middles
    spans: np.ndarray  # (n, 3) metres: their size
    volumes: np.ndarray  # (n,)


class Water:
    """Still water filling the box from `low` to `high`; its surface is at `high`'s y.

    Works on every dynamic body that comes near. Give colliders a real density: Rapier's
    default is 1 kg/m3, a balloon next to water's 1000. A body's `gravity_scale` is the
    water's to set while it's wet (that's how it floats), and is put back afterwards.

    `splash` is an optional `ParticleEmitter`, for looks only: it bursts where things fall
    in, and its `max_particles` is the budget. Add it to `scene.emitters` as well.
    """

    def __init__(
        self,
        world: World,
        low,
        high,
        density: float = 1000.0,  # kg/m3
        drag: float = 1.0,  # like a drag coefficient: grows with speed squared
        thickness: float = 0.5,  # per second: drag at low speed; 0.5 water, 20 goo
        flow=(0.0, 0.0, 0.0),  # m/s: a current
        ripple_time: float = 3.0,  # seconds for waves to die down to a third
        cells: int = 64,  # along the longer side; sets the cost
        splash=None,
        splash_speed: float = 2.0,  # m/s: slower things slip in without one
    ):
        self.world = world
        self.low, self.high = np.array(low, float), np.array(high, float)
        self.density, self.drag, self.thickness = density, drag, thickness
        self.flow = np.array(flow, float)
        self.ripple_time = ripple_time
        self.splash, self.splash_speed = splash, splash_speed
        size = self.high - self.low
        if (size <= 0).any():
            raise ValueError(f"water needs low < high, got {low} and {high}")
        self.cell = max(size[0], size[2]) / cells
        shape = max(2, round(size[0] / self.cell)), max(2, round(size[2] / self.cell))
        self.heights = np.zeros(shape)  # metres above still water, by (x, z) cell
        self.before = self.heights  # the same one step ago, to draw in between
        self._speed = np.zeros(shape)
        self._pushed = np.zeros(shape)  # cubic metres of body in each column
        self._pieces: dict = {}
        self._soaked: dict = {}  # the share of each body that was under last step
        self._weights: dict = {}  # each wet body's gravity scale on land
        # long waves run at sqrt(g * depth); past half a cell a step they'd blow up
        run = np.sqrt(np.linalg.norm([*world.rapier.gravity]) * size[1])
        self._pull = min(run / self.cell, 0.5 / world.clock.step) ** 2
        # reaches up as far as it's deep: waves may touch things above the surface
        self._region = rp.Aabb(
            tuple(self.low.tolist()), tuple((self.high + (0, size[1], 0)).tolist())
        )
        # a point per cell, the outer ones moved out to the edge
        x, z = (
            self.low[a] + (np.arange(n) + 0.5) * self.cell
            for a, n in zip((0, 2), shape)
        )
        x[[0, -1]], z[[0, -1]] = (
            (self.low[0], self.high[0]),
            (self.low[2], self.high[2]),
        )
        x, z = (axis.ravel() for axis in np.meshgrid(x, z, indexing="ij"))
        self._grid = np.stack([x, np.full(x.size, self.high[1]), z], 1)
        index = np.arange(x.size).reshape(shape)
        a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
        quads = [np.stack(t, -1).reshape(-1, 3) for t in ((a, b, c), (a, c, d))]
        self._triangles = np.concatenate(quads)
        self._mesh = Mesh.from_triangles(self._grid, self._triangles)
        self._mesh_is_flat = True
        self._dynamic = rp.QueryFilter.only_dynamic().exclude_sensors()
        world.before_step.append(self._step)

    def release(self) -> None:
        """Take the water out of the world."""
        self.world.before_step.remove(self._step)
        self._dry_off(set(self._weights))

    @property
    def calm(self) -> bool:
        return not (self.heights.any() or self.before.any() or self._speed.any())

    def mesh(self) -> Mesh:
        """The surface, as it should look now. Call it every frame and draw the result:
        it's always the same Mesh, and still water isn't uploaded again."""
        still = self.calm
        if still and self._mesh_is_flat:
            return self._mesh
        self._mesh_is_flat = still
        heights = self.before + (self.heights - self.before) * self.world.alpha
        self._grid[:, 1] = self.high[1] + heights.ravel()
        self._mesh.update(smooth_vertices(self._grid, self._triangles))
        return self._mesh

    def height_at(self, x, z):
        """The surface's y at a point, or at arrays of them."""
        cells, shares = self._corners(np.asarray(x), np.asarray(z))
        return self.high[1] + (self.heights.ravel()[cells] * shares).sum(0)

    def _corners(self, x, z) -> tuple[np.ndarray, np.ndarray]:
        """The 4 grid cells around each point, and how much each counts."""
        nx, nz = self.heights.shape
        u = np.clip((x - self.low[0]) / self.cell - 0.5, 0, nx - 1)
        v = np.clip((z - self.low[2]) / self.cell - 0.5, 0, nz - 1)
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        i1, j1 = np.minimum(i + 1, nx - 1), np.minimum(j + 1, nz - 1)
        cells = np.stack([i * nz + j, i1 * nz + j, i * nz + j1, i1 * nz + j1])
        shares = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
        return cells, shares

    # ------------------------------------------------------------------------ #
    # stepping
    # ------------------------------------------------------------------------ #

    def _step(self, dt: float) -> None:
        handles = self._nearby()
        bodies = [self.world.body(h) for h in handles]
        self._dry_off(set(self._weights) - set(handles))
        same = self.calm and list(self._soaked) == handles
        if not (same and all(body.is_sleeping for body in bodies)):
            self.before = self.heights
            if bodies:
                self._push(handles, bodies, dt)
            else:
                self._raise(np.zeros_like(self._speed))
                self._pieces, self._soaked = {}, {}
            self._ripple(dt)
        if self.splash is not None:
            self.splash.update(dt)

    def _nearby(self) -> list:
        """The dynamic bodies that may touch the water, in a repeatable order."""
        world, found = self.world, []
        world.queries.intersect_aabb_conservative(
            self._region,
            lambda c: found.append(world.collider(c).parent),
            self._dynamic,
        )
        # a body can have several colliders; cloth has a stand-in body that can't float
        solid = [h for h in set(found) if not world.body(h).is_soft_frame]
        return sorted(solid, key=lambda h: (h.index, h.generation))

    def _push(self, handles: list, bodies: list, dt: float) -> None:
        """Waves from every body, then buoyancy and drag on them, all at once."""
        pieces = [self._cut(h) for h in handles]
        self._pieces = dict(zip(handles, pieces))  # forgets the ones that left
        n, counts = len(bodies), [len(p.volumes) for p in pieces]
        who = np.repeat(np.arange(n), counts)
        volumes = np.concatenate([p.volumes for p in pieces])
        whole = np.bincount(who, volumes, n)

        turn = np.array([b.rotation.to_matrix() for b in bodies]).reshape(n, 3, 3)
        state = np.array([
            (*b.translation, *b.center_of_mass, *b.linvel, *b.angvel, b.mass)
            for b in bodies
        ])  # fmt: skip
        at, centre, moving, spin = (state[:, i : i + 3] for i in (0, 3, 6, 9))
        mass = state[:, 12]

        points = np.concatenate([p.points @ t.T for p, t in zip(pieces, turn)])
        points += at[who]
        x, y, z = points.T
        inside = (x > self.low[0]) & (x < self.high[0]) & (y > self.low[1])
        inside &= (z > self.low[2]) & (z < self.high[2])
        # how far the surface rises while a piece, turned as it is, goes from dry to wet
        tall = np.concatenate([p.spans @ np.abs(t[1]) for p, t in zip(pieces, turn)])
        tall = np.maximum(tall, 1e-6)  # a perfectly flat mesh, lying flat

        # The waves come first: lift from a surface one step old would push a little too
        # late each time, and rock big rafts harder and harder. And the volume pushed
        # aside is measured against still water, or a body's own bump would count as
        # sinking deeper, and feed itself.
        sunk = volumes * np.clip((self.high[1] - y) / tall + 0.5, 0, 1) * inside
        self._raise(self._by_column(x, z, sunk))

        # Lift is taken from where each piece will be when the step ends. From where it is
        # now, small and light things would bob higher and higher.
        arm = points - centre[who]
        speed = moving[who] + np.cross(spin[who], arm)
        above = y + speed[:, 1] * dt - self.height_at(x, z)
        wet = volumes * np.clip(0.5 - above / tall, 0, 1) * inside

        # Lift goes straight against gravity, so it's applied as a share of the body's
        # gravity: the solver then cancels the two exactly, and still water is still.
        water = self.density * np.bincount(who, wet, n)  # kg pushed aside
        # a light thing drags water along as it rises, so it can't beat 2 g; without this
        # a beach ball would leave at 100 m/s
        held = np.minimum(1, 1.5 * mass / (mass + water / 2))
        gravity = np.array([*self.world.rapier.gravity])
        lift = -gravity * (self.density * dt * wet * held[who])[:, None]

        slip = speed - self.flow
        pace = np.sqrt((slip * slip).sum(1))
        rate = self.thickness + self.drag * pace / np.cbrt(whole)[who]
        share = mass[who] * volumes / whole[who]
        # exactly the part of the slip that's gone after dt, so no drag is ever unstable
        lost = 1 - np.exp(-rate * dt * self.density * wet / share)
        slow = -slip * (share * lost)[:, None]

        def total(values):
            return np.stack([np.bincount(who, v, n) for v in values.T], 1).tolist()

        impulse, twist = total(slow), total(np.cross(arm, slow + lift))
        lightness = (water * held / mass).tolist()
        soaked = (np.bincount(who, wet, n) / whole).tolist()
        for i, (handle, body) in enumerate(zip(handles, bodies)):
            was = self._soaked.get(handle, 0.0)
            if body.is_sleeping:
                if abs(soaked[i] - was) < 0.02:
                    soaked[i] = was
                    continue
                body.wake_up()  # a wave came by, or the water drained
            weight = self._weights.setdefault(handle, body.gravity_scale)
            body.gravity_scale = weight * (1 - lightness[i])
            if not soaked[i]:
                continue
            body.apply_impulse(impulse[i], False)
            body.apply_torque_impulse(twist[i], False)
            if np.dot(moving[i], moving[i]) > DRIFT**2:
                body.wake_up()  # restarts its countdown to sleep
            if soaked[i] > was:
                depth = (soaked[i] - was) * np.cbrt(whole[i])
                self._splash(centre[i], -moving[i][1], depth)
        self._soaked = dict(zip(handles, soaked))

    def _dry_off(self, handles: set) -> None:
        for handle in handles:
            weight = self._weights.pop(handle)
            if handle in self.world.rapier.rigid_bodies:
                self.world.body(handle).gravity_scale = weight

    def _splash(self, at, speed: float, depth: float) -> None:
        """`depth` is how many metres more of the body went under this step."""
        if self.splash is not None and speed > self.splash_speed:
            self.splash.position = (at[0], self.high[1], at[2])
            self.splash.burst(round(40 * depth * speed))

    # ------------------------------------------------------------------------ #
    # waves
    # ------------------------------------------------------------------------ #

    def _by_column(self, x, z, volumes) -> np.ndarray:
        """Spread volumes over the grid cells they stand on: smoothly, or every piece that
        crossed into the next cell would jolt the surface."""
        cells, shares = self._corners(x, z)
        out = np.bincount(cells.ravel(), (shares * volumes).ravel(), self.heights.size)
        out = out.reshape(self.heights.shape)
        for _ in range(BLUR):
            for axis in (0, 1):
                pad = [(1, 1) if a == axis else (0, 0) for a in (0, 1)]
                wide = np.moveaxis(np.pad(out, pad, mode="edge"), axis, 0)
                out = np.moveaxis((wide[:-2] + 2 * wide[1:-1] + wide[2:]) / 4, 0, axis)
        return out

    def _raise(self, pushed: np.ndarray) -> None:
        """Water makes room for bodies by rising where they went in."""
        self.heights = self.heights + (pushed - self._pushed) / self.cell**2
        self._pushed = pushed

    def _ripple(self, dt: float) -> None:
        h = self.heights
        if not (h.any() or self._speed.any()):
            return
        edged = np.pad(h, 1, mode="edge")  # waves bounce off the sides
        around = edged[:-2, 1:-1] + edged[2:, 1:-1] + edged[1:-1, :-2] + edged[1:-1, 2:]
        fade = np.exp(-dt / self.ripple_time)
        self._speed = (self._speed + (around - 4 * h) * (self._pull * dt)) * fade
        h = (h + self._speed * dt) * fade
        if max(np.abs(h).max(), np.abs(self._speed).max() * dt) < CALM:
            h, self._speed = np.zeros_like(h), np.zeros_like(h)
        self.heights = h

    # ------------------------------------------------------------------------ #
    # shapes
    # ------------------------------------------------------------------------ #

    def _cut(self, handle) -> _Pieces:
        known = self._pieces.get(handle)
        if known is None:
            colliders = map(self.world.collider, self.world.body(handle).colliders)
            parts = [_cut(c) for c in colliders if not c.is_sensor]
            known = _Pieces(*(np.concatenate(values) for values in zip(*parts)))
        return known


def _cut(collider: rp.Collider) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One collider's points, spans and volumes, in its body's space."""
    alone = rp.PhysicsWorld()
    alone.add_collider(rp.Collider.new(collider.shape))
    alone.update_query_pipeline()
    box = collider.shape.compute_aabb(rp.Isometry3())
    low, high = np.array([*box.mins]), np.array([*box.maxs])
    grid = (np.stack(np.indices((GRID,) * 3), -1).reshape(-1, 3) + 0.5) / GRID
    grid = low + grid * (high - low)

    def inside(point) -> bool:
        hits: list = []
        alone.query_pipeline.intersect_point(point, hits.append)
        return bool(hits)

    points = np.array([p for p in grid.tolist() if inside(p)])
    if not len(points):  # thinner than the grid
        points = ((low + high) / 2)[None]
    pose = collider.position_wrt_parent
    turn = pose.rotation.to_matrix().reshape(3, 3)
    count = len(points)
    return (
        points @ turn.T + np.array([*pose.translation]),
        np.tile(np.abs(turn) @ ((high - low) / GRID), (count, 1)),
        np.full(count, max(collider.volume, 1e-9) / count),  # a hollow mesh has none
    )
