"""Havok against textbook answers. No window, no OpenGL."""

import gc
import hashlib
import math

import numpy as np
import pytest
from pyglm import glm

from soragl import havok

G = 9.81


def ground(world, **material):
    return world.add(havok.box(200, 1, 200), (0, -0.5, 0), kind="static", **material)


def run(world, seconds, each=None):
    for _ in range(round(seconds / world.clock.step)):
        if each:
            each()
        world.step()


def poses(world):
    """Every bit of where everything is."""
    get = world.havok.HP_Body_GetQTransform
    return repr([get(body) for body in world._bodies])


# ---------------------------------------------------------------------------- time


def tumble(fps):
    world = havok.World()
    ground(world)
    for i in range(12):
        turn = glm.angleAxis(0.3 * i, glm.normalize(glm.vec3(1, 0, 0.5)))
        world.add(havok.box(0.6, 0.4, 0.8), (0.1 * (i % 3), 1 + i, 0), turn)
    for _ in range(3 * fps):
        world.advance(1 / fps)
    return world


def test_the_frame_rate_does_not_change_the_simulation():
    slow, fast = tumble(30), tumble(144)
    assert slow.clock.ticks == fast.clock.ticks == 180
    assert poses(slow) == poses(fast)  # to the last bit


def test_every_computer_gets_the_same_answer():
    """WebAssembly rounds alike everywhere, so lockstep games can rely on it. A new
    HavokPhysics.wasm may change the number; a new kind of computer may not."""
    digest = hashlib.sha256(poses(tumble(60)).encode()).hexdigest()[:16]
    assert digest == "e3a54645cff5e82b"


def test_drawing_blends_the_last_two_steps():
    world = havok.World(gravity=(0, 0, 0))
    ball = world.add(havok.ball(0.5), (1, 2, 3))
    assert world.matrix(ball)[3] == glm.vec4(1, 2, 3, 1)  # before any step
    ball.velocity = 6, 0, 0
    ball.spin = 0, 3, 0
    world.advance(1.5 / 60)  # one step, and half of the next one owed
    matrix = world.matrix(ball)
    assert matrix[3].x == pytest.approx(1 + 0.05, abs=1e-4)
    assert math.atan2(-matrix[0].z, matrix[0].x) == pytest.approx(0.025, abs=1e-3)
    late = world.add(havok.ball(0.5), (9, 9, 9))  # takes no older pose for its own
    assert world.matrix(late)[3] == glm.vec4(9, 9, 9, 1)


# ---------------------------------------------------------------------------- bodies


def test_mass_follows_from_the_shape():
    world = havok.World()
    volumes = {
        havok.ball(0.5): math.pi / 6,
        havok.box(1, 2, 3): 6,
        havok.cylinder(2, 0.5): math.pi / 2,
        havok.capsule(2, 0.5): math.pi / 4 + math.pi / 6,
        havok.hull([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]): 1,
    }
    for shape, volume in volumes.items():
        assert world.add(shape, density=700).mass == pytest.approx(700 * volume, 0.02)


def test_falling_and_pushing():
    world = havok.World()
    ball = world.add(havok.ball(0.5), (0, 100, 0))
    run(world, 1)
    assert ball.velocity.y == pytest.approx(-G, rel=0.01)
    assert ball.position.y == pytest.approx(100 - G / 2, abs=0.1)
    ball.velocity = 0, 0, 0
    ball.push((ball.mass * 3, 0, 0))
    assert ball.velocity.x == pytest.approx(3, rel=0.01)  # Havok rounds masses
    ball.push((0, 0, ball.mass), at=ball.position + glm.vec3(0.5, 0, 0))
    assert ball.spin.y < -1  # off centre, so it turns


@pytest.mark.parametrize(
    "shape",
    [
        havok.ball(0.5),
        havok.box(1, 1, 1),
        havok.capsule(1, 0.3),
        havok.cylinder(1, 0.5),
        havok.hull(np.random.default_rng(3).uniform(-0.5, 0.5, (30, 3))),
    ],
)
@pytest.mark.parametrize("floor", ["box", "mesh"])
def test_every_shape_rests_on_every_floor(shape, floor):
    world = havok.World()
    if floor == "box":
        ground(world)
    else:
        corners = [(-50, 0, -50), (50, 0, -50), (50, 0, 50), (-50, 0, 50)]
        world.add(havok.mesh(corners, [(0, 2, 1), (0, 3, 2)]), kind="static")
    body = world.add(shape, (0, 1.5, 0))
    run(world, 6)
    assert 0.15 < body.position.y < 0.6
    assert glm.length(body.velocity) < 0.05


def test_a_stack_stands_and_falls_asleep():
    world = havok.World()
    ground(world)
    boxes = [world.add(havok.box(1, 1, 1), (0, 0.5 + i, 0)) for i in range(8)]
    run(world, 5)
    for i, box in enumerate(boxes):
        assert tuple(box.position) == pytest.approx((0, 0.5 + i, 0), abs=0.05)
        assert box.asleep
    boxes[0].push((boxes[0].mass * 5, 0, 0))
    world.step()
    assert not boxes[0].asleep


@pytest.mark.parametrize("bounce", [0.0, 0.5, 0.8])
def test_bounce_height_follows_bounce(bounce):
    world = havok.World()
    ground(world)
    ball = world.add(havok.ball(0.25), (0, 2.25, 0), bounce=bounce)
    heights = []
    run(world, 0.7)
    run(world, 1, lambda: heights.append(ball.position.y - 0.25))
    assert max(heights) == pytest.approx(2 * bounce**2, abs=0.15)


@pytest.mark.parametrize("slope, slides", [(20, False), (35, True)])
def test_friction_holds_up_to_its_angle(slope, slides):  # atan(0.5) is 27 degrees
    world = havok.World()
    turn = glm.angleAxis(glm.radians(slope), glm.vec3(0, 0, 1))
    world.add(havok.box(100, 1, 100), rotation=turn, kind="static")
    box = world.add(havok.box(1, 0.4, 1), turn * glm.vec3(0, 0.71, 0), turn)
    start = box.position
    run(world, 2)
    assert (glm.distance(start, box.position) > 1) == slides


@pytest.mark.parametrize("speed", [50, 190, 340, 900])
def test_a_bullet_does_not_pass_through_a_thin_wall(speed):
    world = havok.World(gravity=(0, 0, 0))
    world.add(havok.box(0.05, 10, 10), kind="static")
    bullet = world.add(havok.ball(0.03), (-20, 0, 0), density=8000)
    bullet.velocity = speed, 0, 0
    world.step()
    assert bullet.velocity.x == pytest.approx(speed, rel=0.01)  # it's let go that fast
    run(world, 1)
    assert bullet.position.x < 0


def test_a_kinematic_body_carries_what_stands_on_it():
    world = havok.World()
    lift = world.add(havok.box(4, 0.2, 4), kind="kinematic")
    crate = world.add(havok.box(1, 1, 1), (0, 0.6, 0))
    world.before_step.append(
        lambda dt: lift.move_to(lift.position + glm.vec3(1, 1, 0) * dt)
    )
    run(world, 2)
    assert tuple(lift.position) == pytest.approx((2, 2, 0), abs=0.05)
    assert tuple(crate.position) == pytest.approx((2, 2.6, 0), abs=0.1)


# ---------------------------------------------------------------------------- contacts


def test_layers_decide_what_collides():
    world = havok.World()
    ground(world, layers=0b01)
    lands = world.add(havok.ball(0.5), (0, 2, 0), layers=0b10, hits=0b01)
    falls = world.add(havok.ball(0.5), (5, 2, 0), layers=0b10, hits=0b10)
    run(world, 2)
    assert lands.position.y == pytest.approx(0.5, abs=0.05)
    assert falls.position.y < -5


def test_a_sensor_reports_enter_stay_and_exit():
    world = havok.World()
    door = world.add(havok.box(2, 2, 2), kind="static", sensor=True)
    heard = []
    world.watch(door, lambda phase, other: heard.append((phase, other)))
    ball = world.add(havok.ball(0.2), (0, 3, 0))
    run(world, 2)
    assert ball.position.y < -5  # it let it through
    phases = [phase for phase, other in heard if other is ball]
    assert phases == ["enter", *["stay"] * (len(phases) - 2), "exit"]
    assert len(phases) == len(heard) > 10


def test_contact_lasts_while_asleep_and_ends_when_the_other_is_removed():
    world = havok.World()
    floor = ground(world)
    box = world.add(havok.box(1, 1, 1), (0, 0.6, 0))
    heard = []
    world.watch(floor, lambda phase, other: heard.append(phase))
    run(world, 4)
    assert box.asleep
    assert heard[0] == "enter" and set(heard[1:]) == {"stay"}
    assert len(heard) > 200
    world.remove(box)
    assert heard[-1] == "exit"
    run(world, 0.1)
    assert heard[-1] == "exit" and len(world) == 1


def test_a_callback_may_remove_what_it_touched():
    world = havok.World()
    ground(world)
    crates = [world.add(havok.box(1, 1, 1), (2 * i, 0.6, 0)) for i in range(5)]
    for crate in crates:
        world.watch(crate, lambda phase, other, me=crate: me.id and world.remove(me))
    run(world, 1)
    assert len(world) == 1


def test_rays_hit_the_nearest_thing_added_this_very_frame():
    world = havok.World()
    floor = ground(world, layers=0b01)
    ball = world.add(havok.ball(0.5), (0, 3, 0), layers=0b10)
    world.add(havok.box(1, 1, 1), (0, 6, 0), kind="static", sensor=True)
    hit = world.raycast((0, 10, 0), (0, -2, 0))
    assert hit.body is ball
    assert hit.distance == pytest.approx(6.5, abs=0.01)
    assert tuple(hit.point) == pytest.approx((0, 3.5, 0), abs=0.01)
    assert tuple(hit.normal) == pytest.approx((0, 1, 0), abs=0.01)
    assert world.raycast((0, 10, 0), (0, -1, 0), ignore=ball).body is floor
    assert world.raycast((0, 10, 0), (0, -1, 0), hits=0b01).body is floor
    assert world.raycast((0, 10, 0), (0, -1, 0), distance=6) is None
    assert world.raycast((0, 10, 0), (0, 1, 0)) is None


# ---------------------------------------------------------------------------- the library


def test_joints_through_the_library():
    """A pendulum: what `World` has no method for, Havok's own functions do."""
    world = havok.World()
    hk = world.havok
    hook = world.add(havok.ball(0.1), (0, 5, 0), kind="static")
    weight = world.add(havok.ball(0.1), (2, 5, 0))
    rope = hk.HP_Constraint_Create()
    hk.HP_Constraint_SetParentBody(rope, hook.id)
    hk.HP_Constraint_SetChildBody(rope, weight.id)
    hk.HP_Constraint_SetAnchorInParent(rope, (0, 0, 0), (1, 0, 0), (0, 1, 0))
    hk.HP_Constraint_SetAnchorInChild(rope, (-2, 0, 0), (1, 0, 0), (0, 1, 0))
    for axis in (0, 1, 2):
        locked = hk.ConstraintAxisLimitMode.LOCKED
        hk.HP_Constraint_SetAxisMode(rope, hk.ConstraintAxis(axis), locked)
    hk.HP_Constraint_SetEnabled(rope, True)
    lowest = []
    run(world, 2, lambda: lowest.append(weight.position.y))
    assert glm.distance(weight.position, hook.position) == pytest.approx(2, abs=0.03)
    assert min(lowest) == pytest.approx(3, abs=0.05)
    hk.HP_Constraint_Release(rope)


def test_nothing_is_left_behind():
    gc.collect()
    count = havok.load().HP_GetStatistics
    before = count()
    world = havok.World()
    world.before_step.append(lambda dt: None)
    bodies = [world.add(havok.ball(0.5), (i, 0, 0)) for i in range(20)]
    world.watch(bodies[0], print)
    world.remove(bodies[3])
    with pytest.raises(ValueError):
        world.add(havok.mesh([(0, 0, 0)], [(0, 0, 9)]))
    with pytest.raises(havok.HavokError):
        world.add(havok.ball(0.5), density=-1)
    assert count() != before
    del world
    gc.collect()
    assert count() == before


def test_a_removed_body_is_refused():
    """Havok itself would read the freed memory."""
    world, other = havok.World(), havok.World()
    ball = world.add(havok.ball(1))
    with pytest.raises(ValueError):
        other.remove(ball)
    world.remove(ball)
    for use in (
        lambda: ball.position,
        lambda: ball.push((1, 0, 0)),
        lambda: world.matrix(ball),
    ):
        with pytest.raises(havok.HavokError):
            use()
    with pytest.raises(ValueError):
        world.remove(ball)


def test_bad_arguments_are_refused():
    hk = havok.load()
    with pytest.raises(TypeError, match="takes 2 arguments"):
        hk.HP_World_Step(1)
    with pytest.raises(ValueError, match="expected 3 values"):
        hk.HP_Shape_CreateSphere((0, 0), 1)
    with pytest.raises(ValueError, match="finite"):
        havok.hull([(0, 0, math.nan)])
    with pytest.raises(KeyError):
        havok.World().add(havok.ball(1), kind="floating")


def test_it_asks_for_more_memory_when_it_needs_it():
    world = havok.World()
    ground(world)
    size = world.havok._memory.data_len(world.havok._store)
    grid = np.arange(400 * 400).reshape(400, 400)
    x, z = np.meshgrid(np.arange(400.0), np.arange(400.0))
    points = np.stack([x, np.sin(x / 9), z], -1).reshape(-1, 3)
    a, b, c, d = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
    faces = np.concatenate(
        [np.stack(f, -1).reshape(-1, 3) for f in ((a, b, c), (a, c, d))]
    )
    world.add(havok.mesh(points, faces), kind="static")
    assert world.havok._memory.data_len(world.havok._store) > size
    ball = world.add(havok.ball(0.5), (200, 4, 200))
    run(world, 0.5)
    assert ball.position.y > -2
