"""3D physics on Havok, stepped at a fixed rate.

    from soragl import havok

    world = havok.World()
    world.add(havok.box(100, 1, 100), at=(0, -0.5, 0), kind="static")
    ball = world.add(havok.ball(0.5), at=(0, 5, 0), bounce=0.5)
    world.advance(state.delta_time)  # once per frame
    mesh_instance.model = world.matrix(ball)

This is Havok's free web build, run by `wasmtime`: see `soragl.havok.library`, which also
reaches what `World` leaves out (joints, motors, shape casts). It has no cloth, water or
walking character; `soragl.physics3d` does, and its steps take about half as long. Bodies
of one can't touch the other's.

Imports nothing from the engine loop, so it runs in tests and servers without a window.
"""

import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pyglm import glm

from soragl.havok.library import HavokError, Library, load
from soragl.sim import FixedStepClock

__all__ = [
    "Body",
    "HavokError",
    "Hit",
    "World",
    "ball",
    "box",
    "capsule",
    "cylinder",
    "hull",
    "load",
    "mesh",
]

FASTEST = 1000.0, 100.0  # m/s and rad/s: Havok slows down whatever goes faster
MATRIX = 64  # bytes of a body's transform in Havok's memory
NO_TURN = (0.0, 0.0, 0.0, 1.0)
EVERYTHING = -1  # all 32 layers
TRIGGER_ENTERED = 8  # and 16 for left: the one enum Havok leaves these out of

Shape = Callable[[Library], int]  # makes the shape, and returns its id
# (phase, other body); phase is "enter", "stay" or "exit"
ContactCallback = Callable[[str, "Body"], None]


# ---------------------------------------------------------------------------- shapes


def ball(radius: float) -> Shape:
    return lambda havok: havok.HP_Shape_CreateSphere((0, 0, 0), radius)


def box(width: float, height: float, depth: float) -> Shape:
    """Full sizes, not half ones as in Rapier."""
    size = (width, height, depth)
    return lambda havok: havok.HP_Shape_CreateBox((0, 0, 0), NO_TURN, size)


def capsule(height: float, radius: float) -> Shape:
    """Upright, `height` from tip to tip."""
    end = height / 2 - radius
    return lambda havok: havok.HP_Shape_CreateCapsule((0, -end, 0), (0, end, 0), radius)


def cylinder(height: float, radius: float) -> Shape:
    """Upright."""
    end = height / 2
    return lambda havok: havok.HP_Shape_CreateCylinder(
        (0, -end, 0), (0, end, 0), radius
    )


def hull(points) -> Shape:
    """The tightest convex shape around `points`, (n, 3)."""
    points = _table(points, "<f4")

    def make(havok):
        at = havok.upload(points.tobytes())
        try:
            return havok.HP_Shape_CreateConvexHull(at, len(points))
        finally:
            havok.free(at)

    return make


def mesh(points, triangles) -> Shape:
    """Any surface, for ground and walls: `points` (n, 3), `triangles` (m, 3) indices into
    them. It has no inside, so it only suits static and kinematic bodies."""
    points, triangles = _table(points, "<f4"), _table(triangles, "<i4")
    if len(triangles) and not 0 <= triangles.min() <= triangles.max() < len(points):
        raise ValueError("a triangle uses a point that isn't there")

    def make(havok):
        at = havok.upload(points.tobytes())
        corners = havok.upload(triangles.tobytes())
        try:
            return havok.HP_Shape_CreateMesh(at, len(points), corners, len(triangles))
        finally:
            havok.free(at)
            havok.free(corners)

    return make


def _table(rows, kind) -> np.ndarray:
    """Havok reads as much memory as it's told to, so the size has to be right."""
    rows = np.asarray(rows, kind)
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
        raise ValueError(f"expected rows of 3 finite numbers, not shape {rows.shape}")
    return rows


# ---------------------------------------------------------------------------- bodies


class Body:
    """One thing in a `World`. `id` is Havok's, for calls through `world.havok`."""

    def __init__(self, havok: Library, body: int, offset: int):
        self.havok = havok
        self.id = body
        self._offset = offset  # of its transform, in the world's buffer

    @property
    def position(self) -> glm.vec3:
        return glm.vec3(*self.havok.HP_Body_GetPosition(self.id))

    @position.setter
    def position(self, value) -> None:
        """Put it somewhere else at once. To push things on the way, use `move_to`."""
        self.havok.HP_Body_SetPosition(self.id, value)

    @property
    def rotation(self) -> glm.quat:
        x, y, z, w = self.havok.HP_Body_GetOrientation(self.id)
        return glm.quat(w, x, y, z)

    @rotation.setter
    def rotation(self, value: glm.quat) -> None:
        self.havok.HP_Body_SetOrientation(self.id, _xyzw(value))

    @property
    def velocity(self) -> glm.vec3:
        """m/s"""
        return glm.vec3(*self.havok.HP_Body_GetLinearVelocity(self.id))

    @velocity.setter
    def velocity(self, value) -> None:
        self.havok.HP_Body_SetLinearVelocity(self.id, value)

    @property
    def spin(self) -> glm.vec3:
        """rad/s, about the world's axes"""
        return glm.vec3(*self.havok.HP_Body_GetAngularVelocity(self.id))

    @spin.setter
    def spin(self, value) -> None:
        self.havok.HP_Body_SetAngularVelocity(self.id, value)

    @property
    def mass(self) -> float:
        return self.havok.HP_Body_GetMassProperties(self.id)[1]

    @property
    def asleep(self) -> bool:
        state = self.havok.HP_Body_GetActivationState(self.id)
        return state == self.havok.ActivationState.INACTIVE

    def push(self, impulse, at=None) -> None:
        """A kick in kg m/s, at a point of the world or through the middle. For a steady
        force, push by force * dt from `World.before_step`."""
        self.havok.HP_Body_ApplyImpulse(
            self.id, self.position if at is None else at, impulse
        )

    def move_to(self, position, rotation: glm.quat | None = None) -> None:
        """Have a kinematic body get there in one step, carrying and pushing what it
        meets. Call it from `World.before_step`."""
        turn = _xyzw(self.rotation if rotation is None else rotation)
        self.havok.HP_Body_SetTargetQTransform(self.id, (position, turn))


@dataclass(frozen=True)
class Hit:
    """What a ray ran into."""

    body: Body
    distance: float
    point: glm.vec3
    normal: glm.vec3


# ---------------------------------------------------------------------------- the world


class World:
    """`advance(frame_time)` runs whole fixed steps, so the simulation doesn't depend on
    the frame rate; `matrix(body)` blends the last two steps, so motion still looks smooth.

    Each step: `before_step` callbacks (forces go here, not in the frame loop), Havok,
    then contact callbacks. `havok` and `id` are for calling Havok directly.
    """

    def __init__(
        self,
        gravity=(0.0, -9.81, 0.0),
        step: float = 1 / 60,
        longest_frame: float = 0.1,  # seconds, as EngineConfig.max_delta_time: up to here
        # no time is lost, however slow the frames; beyond it, the rest is dropped
    ):
        self.havok = load()
        self.id = self.havok.HP_World_Create()
        self.havok.HP_World_SetGravity(self.id, gravity)
        self.havok.HP_World_SetIdealStepTime(self.id, step)
        self.havok.HP_World_SetSpeedLimit(self.id, *FASTEST)
        self._ray = self.havok.HP_QueryCollector_Create(1)
        # one more step than fits, as the frame before may have left most of one over
        self.clock = FixedStepClock(step, math.ceil(longest_frame / step - 1e-6) + 1)
        self.before_step: list[Callable[[float], None]] = []
        self._bodies: dict[int, Body] = {}
        # every body's transform, one step ago and after the last one. Read in one go: a
        # call into WebAssembly costs about 20 us, too much for each body in each frame
        self._before = self._now = b""
        self._new: set[Body] = set()  # added since, so not in there
        self._watched: dict[Body, ContactCallback] = {}
        # a dict, not a set: callbacks keep a repeatable order
        self._touching: dict[tuple[Body, Body], None] = {}
        # Python doesn't see Havok's memory, so nothing else would free it
        weakref.finalize(self, _free, self.havok, self.id, self._ray, self._bodies)

    # ------------------------------------------------------------------------ #
    # bodies
    # ------------------------------------------------------------------------ #

    def add(
        self,
        shape: Shape,
        at=(0.0, 0.0, 0.0),
        rotation: glm.quat | None = None,
        kind: str = "dynamic",  # or "static", or "kinematic": moved by you, not by pushes
        density: float = 1000.0,  # kg/m3: water
        friction: float = 0.5,
        bounce: float = 0.0,  # 0 to 1
        sensor: bool = False,  # lets things through, and only reports them to `watch`
        layers: int = EVERYTHING,  # bits: the collision layers it's in
        hits: int = EVERYTHING,  # bits: the layers it collides with (both must agree)
    ) -> Body:
        """Add a body made of one shape."""
        havok = self.havok
        motion = havok.MotionType[kind.upper()]
        made = shape(havok)
        body = 0
        try:
            # the larger bounce of two things wins, so a ball bounces on any floor
            mix = havok.MaterialCombine
            material = (friction, friction, bounce, mix.GEOMETRIC_MEAN, mix.MAXIMUM)
            havok.HP_Shape_SetMaterial(made, material)
            havok.HP_Shape_SetFilterInfo(made, (layers, hits))
            havok.HP_Shape_SetDensity(made, density)
            havok.HP_Shape_SetTrigger(made, sensor)
            body = havok.HP_Body_Create()
            havok.HP_Body_SetShape(body, made)
            havok.HP_Body_SetMotionType(body, motion)
            if motion == havok.MotionType.DYNAMIC:
                havok.HP_Body_SetMassProperties(
                    body, havok.HP_Shape_BuildMassProperties(made)
                )
            turn = NO_TURN if rotation is None else _xyzw(rotation)
            havok.HP_Body_SetQTransform(body, (at, turn))
            havok.HP_World_AddBody(self.id, body, False)
        except BaseException:
            if body:
                havok.HP_Body_Release(body)
            raise
        finally:
            havok.HP_Shape_Release(made)  # the body keeps it
        added = Body(havok, body, havok.HP_Body_GetWorldTransformOffset(body))
        self._bodies[body] = added
        self._new.add(added)
        return added

    def remove(self, body: Body) -> None:
        """Take it out for good. Whatever watched it touch something hears "exit"."""
        if self._bodies.pop(body.id, None) is not body:
            raise ValueError("this body isn't in this world")
        self.havok.HP_World_RemoveBody(self.id, body.id)
        self.havok.HP_Body_Release(body.id)
        body.id = 0  # Havok would still take the old one, and read freed memory
        self._new.discard(body)
        ended = [pair for pair in self._touching if body in pair]
        for pair in ended:
            del self._touching[pair]
        for pair in ended:
            self._tell(pair, "exit")
        self._watched.pop(body, None)

    def __len__(self) -> int:
        return len(self._bodies)

    def __bool__(self) -> bool:
        return True

    @property
    def alpha(self) -> float:
        """How far the picture is from the step before (0) to the last one (1)."""
        return min(1.0, self.clock.alpha)

    def matrix(self, body: Body) -> glm.mat4:
        """Where to draw the body: between its last two steps."""
        if not body.id:
            raise HavokError("this body was removed")
        span = slice(body._offset, body._offset + MATRIX)
        if body in self._new:
            return _matrix(self._transforms()[span])
        before, now = _matrix(self._before[span]), _matrix(self._now[span])
        if before == now:
            return now
        turn = glm.slerp(glm.quat_cast(before), glm.quat_cast(now), self.alpha)
        matrix = glm.mat4_cast(turn)
        matrix[3] = glm.mix(before[3], now[3], self.alpha)
        return matrix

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
        self._before = self._transforms()
        self._new.clear()
        self.havok.HP_World_Step(self.id, dt)
        self._now = self._transforms()
        self._report_contacts()

    def _transforms(self) -> bytes:
        """Every body's transform, to look up by `Body._offset`."""
        end = max((b._offset + MATRIX for b in self._bodies.values()), default=0)
        at = self.havok.HP_World_GetBodyBuffer(self.id)
        return bytes(self.havok.read(at, end))

    # ------------------------------------------------------------------------ #
    # contacts
    # ------------------------------------------------------------------------ #

    def watch(self, body: Body, callback: ContactCallback) -> None:
        """Call `callback(phase, other)` after each step in which the body touches
        another: "enter" on the first, "stay" on the following ones, "exit" once apart.
        Works for solid bodies and for sensors."""
        events = self.havok.EventType
        self.havok.HP_Body_SetEventMask(
            body.id, events.COLLISION_STARTED | events.COLLISION_FINISHED
        )
        self._watched[body] = callback

    def _report_contacts(self) -> None:
        if not self._watched:
            return
        havok, events = self.havok, self.havok.EventType
        started, ended = [], []
        for event, one, two, *_ in self._events(
            havok.HP_World_GetCollisionEvents,
            havok.HP_World_GetNextCollisionEvent,
            havok.HP_Event_AsCollision,
        ):
            pair = one[0], two[0]
            (started if event == events.COLLISION_STARTED else ended).append(pair)
        for event, one, _, two, _ in self._events(
            havok.HP_World_GetTriggerEvents,
            havok.HP_World_GetNextTriggerEvent,
            havok.HP_Event_AsTrigger,
        ):
            (started if event == TRIGGER_ENTERED else ended).append((one, two))
        news = []
        for ids, phase in [(i, "exit") for i in ended] + [
            (i, "enter") for i in started
        ]:
            pair = tuple(self._bodies.get(i) for i in sorted(ids))
            if None in pair or (pair in self._touching) == (phase == "enter"):
                continue  # removed since, or nothing new
            if phase == "enter":
                self._touching[pair] = None
            else:
                del self._touching[pair]
            news.append((pair, phase))
        entered = {pair for pair, phase in news if phase == "enter"}
        news += [(pair, "stay") for pair in self._touching if pair not in entered]
        for pair, phase in news:
            # an earlier callback may have removed one of them: `remove` said "exit"
            if pair[0].id and pair[1].id:
                self._tell(pair, phase)

    def _events(self, first, following, read):
        try:
            event = first(self.id)
        except HavokError:  # how Havok says there are none
            return
        while event:
            yield read(event)
            event = following(self.id, event)

    def _tell(self, pair, phase: str) -> None:
        for me, other in (pair, pair[::-1]):
            if me in self._watched:
                self._watched[me](phase, other)

    # ------------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------------ #

    def raycast(
        self,
        origin,
        direction,
        distance: float = 1000.0,
        hits: int = EVERYTHING,  # bits: the layers it sees
        ignore: Body | None = None,
    ) -> Hit | None:
        """The first solid thing along a ray."""
        origin = glm.vec3(*origin)
        along = glm.normalize(glm.vec3(*direction)) * distance
        layers = (EVERYTHING, hits)
        query = (origin, origin + along, layers, False, ignore.id if ignore else 0)
        havok = self.havok
        havok.HP_World_CastRayWithCollector(self.id, self._ray, query)
        if not havok.HP_QueryCollector_GetNumHits(self._ray):
            return None
        part, contact = havok.HP_QueryCollector_GetCastRayResult(self._ray, 0)
        body, _shape, _path, point, normal, _triangle = contact
        return Hit(
            self._bodies[body], part * distance, glm.vec3(*point), glm.vec3(*normal)
        )


def _free(havok: Library, world: int, ray: int, bodies: dict[int, Body]) -> None:
    for body in bodies.values():
        havok.HP_World_RemoveBody(world, body.id)
        havok.HP_Body_Release(body.id)
        body.id = 0
    havok.HP_QueryCollector_Release(ray)
    havok.HP_World_Release(world)


def _xyzw(turn: glm.quat) -> tuple[float, float, float, float]:
    return turn.x, turn.y, turn.z, turn.w


def _matrix(data) -> glm.mat4:
    matrix = glm.mat4.from_bytes(bytes(data))
    matrix[0].w = matrix[1].w = matrix[2].w = 0  # Havok leaves its own things here
    matrix[3].w = 1
    return matrix
