"""Cloth from any triangle mesh: Rapier's soft bodies, plus wind and air drag."""

import numpy as np
import rapier3d as rp

from soragl.graphics.scene3d import Mesh, smooth_vertices
from soragl.physics3d.world import World

STILL = (
    0.05  # m/s: slower than this, still air is ignored, so the cloth can fall asleep
)


class Cloth:
    """A sheet that hangs, drapes and flutters, and pushes on what it touches.

    `points` (n, 3) in world space and `triangles` (m, 3) are its shape at rest. It's
    solved together with the rigid bodies, at the world's fixed step. About 0.5 to 1 ms a
    step for 256 points while it moves, and nothing once it sleeps; cloth in wind never does.

    Change `wind` (m/s) whenever you like. Gusts look better than a steady blow.
    """

    def __init__(
        self,
        world: World,
        points,
        triangles,
        mass: float = 1.0,  # kg for the whole sheet
        thickness: float = 0.02,  # metres between it and what it lies on
        stretch: float = 60.0,  # Hz: how fast it springs back; higher gives less
        bend: float = 5.0,  # Hz; None hangs limp
        pins=(),  # points that stay where they are
        tethers: bool = False,
        self_collide: bool = False,
        tear: float
        | None = None,  # rips where it's stretched by this share; 0.5 is 50%
        substeps: int = 0,  # extra solver substeps, on top of the world's 4
        iterations: int = 0,  # extra solver iterations in each
        wind=(0.0, 0.0, 0.0),
        air: float = 1.2,  # kg/m3; 0 for none
        surface: rp.ColliderBuilder | None = None,
    ):
        """`tethers` ties every point to its nearest pin, no further away than at the
        start, so it can't sag. Use it for cloth that starts flat and hangs, above all with
        something attached: without it, 4 kg on a 1 kg sheet nearly doubles its length.
        It also lets the cloth bunch up, as only pulls are resisted then.

        `surface` is a collider to copy the friction and collision layers from; its shape
        doesn't matter.
        """
        self.world = world
        self.wind, self.air = wind, air
        points = np.asarray(points, float).reshape(-1, 3)
        triangles = np.asarray(triangles, int).reshape(-1, 3)
        pins = sorted({int(pin) for pin in pins})
        if tethers and not pins:
            raise ValueError("tethers need pins to tie the cloth to")
        corners = points[triangles]
        sides = corners[:, 1:] - corners[:, :1]
        area = np.linalg.norm(np.cross(sides[:, 0], sides[:, 1]), axis=1).sum() / 2
        self._grammage = mass / area  # kg/m2
        material = rp.SoftBodyMaterial(
            edge_softness=rp.SpringCoefficients(stretch, 1.0),
            bend_softness=rp.SpringCoefficients(bend or 1.0, 1.0),
        )
        build = (
            rp.SoftBody.trimesh(points, triangles)
            .shape_matching(False)  # on, it's a stiff shell
            .mass(mass)
            .particle_radius(thickness)
            .self_contacts(self_collide)
            .additional_solver_iterations(substeps)
            .additional_pgs_iterations(iterations)
            .pinned_particles(pins)
        )
        if tear is not None:
            material.tear_strain = tear
        if not bend:
            build = build.dihedrals(np.zeros((0, 4), int))
        if surface is not None:
            build = build.surface_collider(surface)
        if tethers:
            build = build.add_edges(_tethers(points, build.current_edges, pins))
            build = build.tension_only()
        self._handles = [world.rapier.add_soft_body(build.material(material))]
        world.mark_changed()
        self._before: np.ndarray | None = None
        self._layout: tuple = ()
        self._triangles = triangles
        self._held: np.ndarray | None = None
        self._mesh = Mesh.from_triangles(points, triangles, two_sided=True)
        self._drawn_asleep = False
        world.before_step.append(self._step)

    def release(self) -> None:
        """Take the cloth out of the world."""
        self.world.before_step.remove(self._step)
        for handle in self._handles:
            self.world.rapier.remove_soft_body(handle)
        self._handles = []

    @property
    def pieces(self) -> list[rp.SoftBody]:
        """Rapier's soft bodies: one, or more once it has torn apart."""
        soft = self.world.rapier.soft_bodies
        for handle in self._handles:  # grows as it goes: pieces tear further
            new = (h for h in soft[handle].pieces if h not in self._handles)
            self._handles.extend(new)
        return [soft[handle] for handle in self._handles]

    @property
    def points(self) -> np.ndarray:
        """(n, 3): where it is now. Keeps the order it was made in, until it tears."""
        return np.concatenate([piece.particle_positions for piece in self.pieces])

    @property
    def triangles(self) -> np.ndarray:
        """(m, 3): the points each triangle joins. Changes only when it tears."""
        pieces = self.pieces
        layout = tuple(piece.topology_version for piece in pieces)
        if layout != self._layout:
            counts = [piece.num_particles for piece in pieces]
            starts = np.cumsum([0, *counts[:-1]])
            self._triangles = np.concatenate(
                [np.asarray(p.boundary, int) + s for p, s in zip(pieces, starts)]
            )
            self._layout = layout
            self._held = None
        return self._triangles

    @property
    def held(self) -> np.ndarray:
        """(n,) bool: the points that are pinned or attached, which wind can't move."""
        if self._held is None:
            pieces = self.pieces
            self._held = np.array([p.is_pinned for s in pieces for p in s.particles()])
            start = 0
            for piece in pieces:
                for tie in piece.particle_attachments:
                    self._held[start + tie.particle] = True
                start += piece.num_particles
        return self._held

    @property
    def asleep(self) -> bool:
        return all(piece.is_sleeping for piece in self.pieces)

    def attach(self, points, body: rp.RigidBodyHandle) -> None:
        """Fix these points to a body, where they are on it now. A moving body takes the
        cloth along; a dynamic one also feels it pull. Do this before the cloth tears."""
        cloth = self.pieces[0]
        for point in points:
            cloth.attach_particle(int(point), body, self.world.rapier.rigid_bodies)
        self._held = None
        cloth.wake_up()

    def detach(self, points) -> None:
        """Let go of points that were attached or pinned."""
        cloth = self.pieces[0]
        for point in points:
            cloth.detach_particle(int(point))
            cloth.set_particle_pinned(int(point), False)
        self._held = None
        cloth.wake_up()

    def mesh(self) -> Mesh:
        """The cloth as it should look now, both sides. Call it every frame and draw the
        result: it's always the same Mesh, and cloth at rest isn't uploaded again."""
        asleep = self.asleep
        if asleep and self._drawn_asleep:
            return self._mesh
        self._drawn_asleep = asleep
        points = self.points
        if self._before is not None and len(self._before) == len(points):
            points = self._before + (points - self._before) * self.world.alpha
        self._mesh.update(smooth_vertices(points, self.triangles, two_sided=True))
        return self._mesh

    # ------------------------------------------------------------------------ #
    # stepping
    # ------------------------------------------------------------------------ #

    def _step(self, dt: float) -> None:
        points = self.points
        self._before = points
        windy = np.any(self.wind)
        if not self.air or (self.asleep and not windy):
            return
        pieces = self.pieces
        speeds = np.concatenate([piece.particle_velocities for piece in pieces])
        if not windy and np.abs(speeds).max() < STILL:
            return
        speeds += self._blow(points, speeds, dt)
        start = 0
        for piece in pieces:
            end = start + piece.num_particles
            if windy:
                piece.wake_up()
            piece.particle_velocities = speeds[start:end]
            start = end

    def _blow(self, points: np.ndarray, speeds: np.ndarray, dt: float) -> np.ndarray:
        """How much the air changes each point's velocity. It only pushes face on."""
        triangles = self.triangles
        a, b, c = (points[triangles[:, i]] for i in range(3))
        normals = np.cross(b - a, c - a)
        areas = np.linalg.norm(normals, axis=1)  # twice over, but only ratios matter
        normals /= np.maximum(areas, 1e-12)[:, None]
        past = np.asarray(self.wind, float) - speeds[triangles].mean(1)
        head_on = (past * normals).sum(1)
        # the part of that speed the triangle picks up in dt, so no gust can overshoot
        rate = self.air * np.abs(head_on) / (2 * self._grammage)
        gain = normals * (head_on * (1 - np.exp(-rate * dt)) * areas)[:, None]
        corner, n = triangles.ravel(), len(points)
        whole = np.maximum(np.bincount(corner, np.repeat(areas, 3), n), 1e-12)
        change = [np.bincount(corner, np.repeat(g, 3), n) / whole for g in gain.T]
        return np.stack(change, 1) * ~self.held[:, None]


def _tethers(points: np.ndarray, edges, pins: list[int]) -> np.ndarray:
    """An edge from every free point to its nearest pin, unless they're joined already."""
    joined = {frozenset(edge) for edge in np.asarray(edges).tolist()}
    away = np.linalg.norm(points[:, None] - points[pins][None], axis=2)
    nearest = np.array(pins)[away.argmin(1)].tolist()
    held = set(pins)
    ties = [
        (pin, point)
        for point, pin in enumerate(nearest)
        if point not in held and frozenset((pin, point)) not in joined
    ]
    return np.array(ties, int).reshape(-1, 2)
