"""The physics world: Rapier on a fixed timestep, with callbacks, queries and rolling."""

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import rapier3d as rp
from pyglm import glm

from soragl.sim import FixedStepClock

STICK_SPEED = 0.05  # m/s: surfaces sliding slower than this are held by static friction

# (phase, other collider); phase is "enter", "stay" or "exit"
ContactCallback = Callable[[str, rp.ColliderHandle], None]


@dataclass(frozen=True)
class Hit:
    """What a ray or a swept shape ran into."""

    collider: rp.ColliderHandle
    body: rp.RigidBodyHandle | None
    distance: float
    point: glm.vec3
    normal: glm.vec3


class World:
    """`advance(frame_time)` runs whole fixed steps, so the simulation doesn't depend on
    the frame rate; `matrix(body)` blends the last two steps, so motion still looks smooth.

    Each step: `before_step` callbacks (forces go here, not in the frame loop), rolling
    resistance, Rapier (collision, 4 solver substeps, CCD), then contact callbacks.

    `rapier` is the `rapier3d.PhysicsWorld` underneath, for joints and everything else.
    """

    def __init__(
        self,
        gravity=(0.0, -9.81, 0.0),
        step: float = 1 / 60,
        longest_frame: float = 0.1,  # seconds, as EngineConfig.max_delta_time: up to here
        # no time is lost, however slow the frames; beyond it, the rest is dropped
        threads: int = 1,  # waking a thread pool costs more than a game-sized step
    ):
        self.rapier = rp.PhysicsWorld(gravity=gravity)
        self.rapier.integration_parameters.dt = step
        self.rapier.set_num_threads(threads)
        # weak: Python can't see references held by Rust, so a world that Rapier pointed
        # back to would never be freed
        me = weakref.proxy(self)
        self.rapier.event_handler = self.rapier.physics_hooks = me
        # one more step than fits, as the frame before may have left most of one over
        self.clock = FixedStepClock(step, math.ceil(longest_frame / step - 1e-6) + 1)
        self.before_step: list[Callable[[float], None]] = []
        self._before: dict = {}  # poses one step ago, of the bodies that were awake
        self._rolling: dict = {}
        self._grip: dict = {}
        self._watched: dict = {}
        self._touching: dict = {}  # a dict, not a set: callbacks keep a repeatable order
        self._events: list = []
        self._stale = False

    # ------------------------------------------------------------------------ #
    # bodies
    # ------------------------------------------------------------------------ #

    def add(self, body, *colliders, rolling: float = 0.0) -> rp.RigidBodyHandle:
        """Add a body with its colliders.

        `rolling` is its rolling resistance in metres: the torque that slows its spin is
        this times the contact force. 1 to 10% of the radius is realistic; at 0 a ball on
        flat ground never stops.

        Give fast things `.ccd_enabled(True)`, or they pass through thin moving ones.
        """
        handle = self.rapier.add_body(body, list(colliders))
        added = self.body(handle)
        if added.ccd_enabled:
            # see a step ahead: past ~300 m/s Rapier stops a bullet at the wall, but then
            # pushes it out on the far side
            reach = added.linvel.norm() * self.clock.step
            added.soft_ccd_prediction = max(added.soft_ccd_prediction, reach)
        if rolling:
            self._rolling[handle] = rolling
        self.mark_changed()
        return handle

    def mark_changed(self) -> None:
        """Say that something was added or moved through `rapier`, so that queries made
        before the next step see it."""
        self._stale = True

    def remove(self, handle: rp.RigidBodyHandle) -> None:
        for collider in self.body(handle).colliders:
            self._watched.pop(collider, None)
            self._grip.pop(collider, None)
        self._rolling.pop(handle, None)
        self._before.pop(handle, None)
        self.rapier.remove_body(handle)

    def body(self, handle: rp.RigidBodyHandle) -> rp.RigidBody:
        """The live body: read or set its velocity, push it, wake it."""
        return self.rapier.rigid_bodies[handle]

    def collider(self, handle: rp.ColliderHandle) -> rp.Collider:
        return self.rapier.colliders[handle]

    @property
    def alpha(self) -> float:
        """How far the picture is from the step before (0) to the last one (1)."""
        return min(1.0, self.clock.alpha)

    def matrix(self, handle: rp.RigidBodyHandle) -> glm.mat4:
        """Where to draw the body: between its last two steps."""
        pose = self.body(handle).position
        before = self._before.get(handle)
        if before is not None:
            pose = before.lerp_slerp(pose, self.alpha)
        turn = pose.rotation
        matrix = glm.mat4_cast(glm.quat(turn.w, turn.i, turn.j, turn.k))
        matrix[3] = glm.vec4(*pose.translation, 1)
        return matrix

    def set_grip(self, collider: rp.ColliderHandle, ratio: float) -> None:
        """Make static friction `ratio` times the collider's (dynamic) friction.

        shortcut: a Python call per touching pair per step (~10 us); fine for the few
        things that need it, not for hundreds.
        """
        self._grip[collider] = ratio
        self.collider(collider).active_hooks = rp.ActiveHooks.MODIFY_SOLVER_CONTACTS

    # ------------------------------------------------------------------------ #
    # stepping
    # ------------------------------------------------------------------------ #

    def advance(self, frame_time: float) -> int:
        """Run the steps owed after `frame_time` seconds (`state.delta_time`)."""
        return self.clock.advance(frame_time, lambda dt: self.step())

    def step(self) -> None:
        """One fixed step. `advance` calls it; so do tests and lockstep games."""
        dt = self.clock.step
        for callback in list(self.before_step):
            callback(dt)
        self._resist_rolling()
        bodies = self.rapier.rigid_bodies
        self._before = {h: bodies[h].position for h in self.rapier.active_bodies()}
        self.rapier.step()
        self._stale = False
        self._report_contacts()

    def _resist_rolling(self) -> None:
        contacts = self.rapier.narrow_phase.contact_pairs_with
        for handle, arm in self._rolling.items():
            body = self.body(handle)
            spin = body.angvel
            speed = spin.norm()
            if body.is_sleeping or speed < 1e-6:
                continue
            # the last step's contact impulse stands in for this one's
            push = sum(
                pair.total_impulse_magnitude()
                for collider in body.colliders
                for pair in contacts(collider)
            )
            if not push:
                continue  # in the air
            axis = spin / speed
            mass = body.mass_properties
            frame = body.rotation * mass.principal_inertia_local_frame
            local = frame.inverse().transform_vector(axis)
            inertia = sum(i * a * a for i, a in zip(mass.principal_inertia, local))
            # never more than would stop the spin, or it would rock back and forth
            body.apply_torque_impulse(axis * -min(arm * push, inertia * speed), False)

    # ------------------------------------------------------------------------ #
    # contacts
    # ------------------------------------------------------------------------ #

    def watch(self, collider: rp.ColliderHandle, callback: ContactCallback) -> None:
        """Call `callback(phase, other)` after each step in which the collider touches
        another: "enter" on the first, "stay" on the following ones, "exit" once apart.
        Works for solid colliders and for sensors (`.sensor(True)`), which let things
        through."""
        self._watched[collider] = callback
        self.collider(collider).active_events = rp.ActiveEvents.COLLISION_EVENTS

    def handle_collision_event(self, bodies, colliders, event, contact_pair) -> None:
        """Rapier calls this mid-step, so only take notes."""
        pair = sorted((event.collider1, event.collider2), key=_order)
        self._events.append((tuple(pair), event.started))

    def _report_contacts(self) -> None:
        events, self._events = self._events, []
        entered = set()
        for pair, started in sorted(events, key=lambda e: [_order(c) for c in e[0]]):
            if started:
                self._touching[pair] = None
                entered.add(pair)
            else:
                self._touching.pop(pair, None)
            self._tell(pair, "enter" if started else "exit")
        for pair in list(self._touching):
            if pair not in entered:
                self._tell(pair, "stay")

    def _tell(self, pair, phase: str) -> None:
        for me, other in (pair, pair[::-1]):
            if me in self._watched:
                self._watched[me](phase, other)

    def modify_solver_contacts(self, context) -> None:
        """Rapier calls this mid-step for `set_grip` colliders, before it solves."""
        points = context.solver_contacts
        if not points:
            return
        slip = self._velocity(context.rigid_body1, points[0].point)
        slip -= self._velocity(context.rigid_body2, points[0].point)
        slip -= context.normal * slip.dot(context.normal)
        if slip.norm() < STICK_SPEED:
            grip = self._grip.get
            context.friction *= max(
                grip(context.collider1, 1.0), grip(context.collider2, 1.0)
            )

    def _velocity(self, handle, point) -> rp.Vec3:
        if handle is None:
            return rp.Vec3.zeros()
        return self.body(handle).velocity_at_point(point)

    # ------------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------------ #

    @property
    def queries(self) -> rp.QueryPipeline:
        """Rapier's scene queries, up to date with bodies added since the last step."""
        if self._stale:
            self.rapier.update_query_pipeline()
            self._stale = False
        return self.rapier.query_pipeline

    def raycast(
        self, origin, direction, distance: float = 1000.0, filter=None
    ) -> Hit | None:
        """The first thing along a ray. `filter` is a `rapier3d.QueryFilter`."""
        ray = rp.Ray(origin, rp.Vec3.from_tuple(direction).normalize())
        found = self.queries.cast_ray_and_get_normal(ray, distance, True, filter)
        if found is None:
            return None
        collider, hit = found
        return self._hit(collider, hit.toi, ray.point_at(hit.toi), hit.normal)

    def sweep(self, shape: rp.SharedShape, start, motion, filter=None) -> Hit | None:
        """The first thing `shape` runs into when moved from `start` by `motion`."""
        found = self.queries.cast_shape(
            _pose(start), motion, shape, rp.ShapeCastOptions(1.0), filter
        )
        if found is None:
            return None
        collider, hit = found
        distance = hit.time_of_impact * rp.Vec3.from_tuple(motion).norm()
        return self._hit(collider, distance, hit.witness1, hit.normal1)

    def overlap(self, shape: rp.SharedShape, at, filter=None) -> list:
        """The colliders touching `shape` placed at `at` (a point or an Isometry3)."""
        found: list = []
        self.queries.intersect_shape(
            _pose(at), shape, lambda c: found.append(c) or True, filter
        )
        return sorted(found, key=_order)

    def _hit(self, collider, distance, point, normal) -> Hit:
        body = self.collider(collider).parent
        return Hit(collider, body, distance, glm.vec3(*point), glm.vec3(*normal))


def _order(handle) -> tuple[int, int]:
    return handle.index, handle.generation


def _pose(at) -> rp.Isometry3:
    return at if isinstance(at, rp.Isometry3) else rp.Isometry3(at)
