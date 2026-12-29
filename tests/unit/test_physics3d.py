"""3D physics against textbook answers. No window, no OpenGL."""

import gc
import math
import weakref

import numpy as np
import pytest
from pyglm import glm

rp = pytest.importorskip("rapier3d")

from soragl.physics3d import Character, World  # noqa: E402

G = 9.81
EVENTS = ("enter", "stay", "exit")


def ground(world, **material):
    shape = rp.Collider.cuboid(100, 0.5, 100).translation((0, -0.5, 0))
    for name, value in material.items():
        shape = getattr(shape, name)(value)
    return world.add(rp.RigidBody.fixed(), shape)


def dynamic(*at):
    return rp.RigidBody.dynamic().translation(at)


def run(world, seconds, each=None):
    for _ in range(round(seconds / world.clock.step)):
        if each:
            each()
        world.step()


# ---------------------------------------------------------------------------- time


def tumble(fps):
    world = World()
    ground(world)
    for i in range(12):
        body = dynamic(0.1 * (i % 3), 1 + i, 0).rotation((0.3 * i, 0, 0.2))
        world.add(body, rp.Collider.cuboid(0.3, 0.2, 0.4))
    for _ in range(2 * fps):
        world.advance(1 / fps)
    return world


def test_the_frame_rate_does_not_change_the_simulation():
    slow, fast = tumble(30), tumble(144)
    assert slow.clock.ticks == fast.clock.ticks == 120
    assert slow.rapier.snapshot() == fast.rapier.snapshot()  # to the last bit


@pytest.mark.parametrize("step", [1 / 60, 1 / 120, 1 / 50])
def test_no_delta_time_is_lost_up_to_the_longest_frame(step):
    world = World(step=step)
    rng = np.random.default_rng(0)
    frames = [
        *rng.uniform(0.001, 0.1, 300),
        *[0.1] * 100,
    ]  # the engine caps frames at 0.1
    for frame in frames:
        world.advance(frame)
        assert 0 <= world.clock.alpha < 1
    assert world.clock.time == pytest.approx(sum(frames), abs=step)


def test_a_stall_is_dropped_instead_of_caught_up():
    world = World()
    assert world.advance(10.0) == 7
    assert world.advance(0.0) == 0


def test_drawing_blends_the_last_two_steps():
    world = World(gravity=(0, 0, 0))
    body = world.add(
        dynamic(0, 0, 0).linvel((6, 0, 0)).angvel((0, 6, 0)), rp.Collider.ball(0.5)
    )
    world.step()
    world.advance(1.5 / 60)  # one step, and half of the next
    drawn = world.matrix(body)
    assert drawn[3].x == pytest.approx(0.15, abs=1e-4)  # half of the second 0.1 m
    assert math.atan2(drawn[2].x, drawn[2].z) == pytest.approx(0.15, abs=1e-3)
    world.advance(0.25 / 60)  # no new step, but the picture still moves on
    assert world.matrix(body)[3].x == pytest.approx(0.175, abs=1e-4)


def test_a_world_is_freed_when_dropped():
    """Games build one per level; Rapier must not keep it alive."""

    def play():
        world = World()
        floor = ground(world)
        world.watch(world.body(floor).colliders[0], lambda phase, other: None)
        character = Character(world, (0, 0, 0))
        world.before_step.append(lambda dt: character.move((0, 0, 0), dt))
        run(world, 0.1)
        return weakref.ref(world)

    gone = play()
    gc.collect()
    assert gone() is None


# where a ball that rolls off a ramp into a crate is, and the crate, every half second
GOLDEN = [
    [(-5.0, 2.7635), (2.0, 0.3999)],
    [(-4.0429, 2.3735), (2.0, 0.3999)],
    [(-2.596, 1.7609), (2.0, 0.3999)],
    [(-0.5723, 0.9043), (2.0, 0.3999)],
    [(1.289, 0.396), (2.0804, 0.3992)],
    [(1.3073, 0.2999), (2.1008, 0.3999)],
]


def test_a_known_scene_still_plays_out_the_same():
    """Catches what no single law does: a Rapier upgrade or a changed default that shifts
    how games feel. Update GOLDEN only when that's what you meant to do, and say why."""
    world = World()
    ground(world)
    ramp = rp.Collider.cuboid(3, 0.1, 2).translation((-3, 1.5, 0))
    world.add(rp.RigidBody.fixed(), ramp.rotation((0, 0, -0.4)))
    ball = rp.Collider.ball(0.3).restitution(0.6)
    things = [
        world.add(dynamic(-5, 4, 0), ball, rolling=0.01),
        world.add(dynamic(2, 0.4, 0), rp.Collider.cuboid(0.4, 0.4, 0.4)),
    ]
    for i, wanted in enumerate(GOLDEN):
        run(world, 0.5)
        for handle, at in zip(things, wanted, strict=True):
            # 5 mm: other processors differ by about 0.1 mm
            now = world.body(handle).translation
            assert (now.x, now.y) == pytest.approx(at, abs=0.005), f"{(i + 1) / 2} s"


# ---------------------------------------------------------------------------- bodies


def test_mass_and_inertia_follow_from_the_shape():
    world = World()
    ball = world.body(world.add(dynamic(0, 0, 0), rp.Collider.ball(0.5).mass(2)))
    assert ball.mass == pytest.approx(2)
    assert ball.inv_mass == pytest.approx(0.5)
    assert list(ball.mass_properties.principal_inertia) == pytest.approx([0.2] * 3)


def test_forces_torques_and_impulses():
    world = World(gravity=(0, 0, 0))
    handle = world.add(dynamic(0, 0, 0), rp.Collider.cuboid(1, 0.5, 0.25).mass(3))
    body = world.body(handle)
    body.add_force((6, 0, 0))  # stays on until reset_forces
    run(world, 1)
    assert body.linvel.x == pytest.approx(2, rel=1e-3)
    body.reset_forces()
    body.apply_impulse((-6, 0, 0))
    assert body.linvel.x == pytest.approx(0, abs=1e-3)
    body.apply_torque_impulse((0, 0, 1))
    inertia = 3 / 3 * (1**2 + 0.5**2)
    assert body.angvel.z == pytest.approx(1 / inertia, rel=1e-3)


def test_inertia_turns_with_the_body():
    """A quarter turn about z swaps which way round is hard to spin."""
    spins = []
    for turn in (0, math.pi / 2):
        world = World(gravity=(0, 0, 0))
        body = dynamic(0, 0, 0).rotation((0, 0, turn))
        rod = world.body(world.add(body, rp.Collider.cuboid(2, 0.1, 0.1).mass(1)))
        rod.apply_torque_impulse((0.01, 0, 0))
        spins.append(rod.angvel.x)
    along, across = 1 / 3 * (0.1**2 + 0.1**2), 1 / 3 * (2**2 + 0.1**2)
    assert spins == pytest.approx([0.01 / along, 0.01 / across], rel=1e-3)


def test_a_spinning_box_flips_over_and_gains_no_energy():
    """The Dzhanibekov effect: only there if gyroscopic forces are solved, and stably."""
    world = World(gravity=(0, 0, 0))
    spin = dynamic(0, 0, 0).angvel((0.01, 8, 0)).gyroscopic_forces(True)
    body = world.body(world.add(spin, rp.Collider.cuboid(1, 0.5, 0.1)))
    energy = body.kinetic_energy()
    ups = []

    def note():
        ups.append(body.rotation.transform_vector((0, 1, 0)).y)

    run(world, 20, note)
    assert min(ups) < -0.9 and max(ups) > 0.9
    assert body.kinetic_energy() <= energy * 1.01


def test_a_stack_stands_sleeps_and_only_wakes_when_touched():
    world = World()
    ground(world)
    stacks = [
        [
            world.add(dynamic(x, 0.5 + i, 0), rp.Collider.cuboid(0.5, 0.5, 0.5))
            for i in range(10)
        ]
        for x in (0, 20)
    ]
    run(world, 5)
    for stack in stacks:
        for i, handle in enumerate(stack):
            at = world.body(handle).translation
            # the solver lets boxes sink a few millimetres into each other
            assert at.y == pytest.approx(0.5 + i, abs=0.03)
            assert abs(at.x - world.body(stack[0]).translation.x) < 0.02
            assert world.body(handle).is_sleeping
    world.body(stacks[0][9]).apply_impulse((3, 0, 0))
    run(world, 0.1)
    assert not world.body(stacks[0][9]).is_sleeping
    assert all(world.body(h).is_sleeping for h in stacks[1])  # a separate island


# ---------------------------------------------------------------------------- rolling


ROUND = {
    "ball": (lambda: rp.Collider.ball(0.5), 2 / 5),
    "cylinder": (lambda: rp.Collider.cylinder(0.3, 0.5), 1 / 2),
}


def roller(world, shape, at=(0, 0.5, 0), speed=0.0, rolling=0.0):
    body = dynamic(*at).linvel((speed, 0, 0)).angvel((0, 0, -speed / 0.5))
    if shape == "cylinder":
        body = body.rotation((math.pi / 2, 0, 0))  # on its side, rolling along x
    return world.add(body, ROUND[shape][0]().friction(1), rolling=rolling)


@pytest.mark.parametrize("shape", ROUND)
def test_rolling_resistance_stops_it_where_the_formula_says(shape):
    world = World()
    ground(world, friction=1)
    handle = roller(world, shape, speed=3, rolling=0.05 * 0.5)
    free = roller(world, shape, at=(0, 0.5, 5), speed=3)
    run(world, 15)
    body = world.body(handle)
    slowing = 0.05 * G / (1 + ROUND[shape][1])
    assert body.translation.x == pytest.approx(3**2 / (2 * slowing), rel=0.03)
    assert body.is_sleeping
    assert world.body(free).linvel.x == pytest.approx(3, rel=0.05)  # never stops


@pytest.mark.parametrize("shape", ROUND)
def test_rolling_down_a_ramp_speeds_up_like_the_textbook(shape):
    angle = math.radians(20)
    world = World(
        gravity=(G * math.sin(angle), -G * math.cos(angle), 0)
    )  # a tilted room
    ground(world, friction=1)
    handle = roller(world, shape)
    run(world, 2)
    wanted = G * math.sin(angle) / (1 + ROUND[shape][1])
    assert world.body(handle).linvel.x == pytest.approx(wanted * 2, rel=0.02)
    assert world.body(handle).angvel.z == pytest.approx(-wanted * 2 / 0.5, rel=0.02)


def test_rolling_resistance_does_nothing_in_the_air():
    world = World(gravity=(0, 0, 0))
    body = world.add(
        dynamic(0, 5, 0).angvel((0, 0, 4)), rp.Collider.ball(0.5), rolling=0.1
    )
    run(world, 1)
    assert world.body(body).angvel.z == pytest.approx(4, rel=1e-3)


# ---------------------------------------------------------------------------- contact


@pytest.mark.parametrize(("push", "speed"), [(4.5, 0), (7.0, 0), (8.5, 8.5 - 0.5 * G)])
def test_static_friction_holds_more_than_dynamic(push, speed):
    world = World()
    ground(world, friction=0.5)
    handle = world.add(
        dynamic(0, 0.5, 0), rp.Collider.cuboid(0.5, 0.5, 0.5).friction(0.5).mass(1)
    )
    body = world.body(handle)
    world.set_grip(body.colliders[0], 1.6)  # holds up to 0.8 g, slides at 0.5 g
    run(world, 0.5)
    body.add_force((push, 0, 0))
    run(world, 1)
    assert body.linvel.x == pytest.approx(speed, abs=0.25)


@pytest.mark.parametrize("bounce", [0, 0.5, 0.8])
def test_bounce_height_follows_restitution(bounce):
    world = World()
    ground(world, restitution=bounce)
    ball = rp.Collider.ball(0.25).restitution(bounce)
    body = world.body(world.add(dynamic(0, 2.25, 0), ball))
    heights = []
    run(world, 0.7)  # it lands at 0.64 s
    run(world, 1.2, lambda: heights.append(body.translation.y - 0.25))
    assert max(heights) == pytest.approx(2 * bounce**2, abs=0.12)


HULL = np.array(
    [(x, y, z) for x in (-0.4, 0.4) for y in (-0.3, 0.3) for z in (-0.5, 0.5)]
)
SHAPES = {
    "sphere": (lambda: rp.Collider.ball(0.4), 0.4),
    "box": (lambda: rp.Collider.cuboid(0.4, 0.3, 0.5), 0.3),
    "capsule": (lambda: rp.Collider.capsule_x(0.4, 0.25), 0.25),
    "cylinder": (lambda: rp.Collider.cylinder(0.3, 0.4), 0.3),
    "hull": (lambda: rp.Collider.convex_hull(HULL), 0.3),
    "compound": (
        lambda: rp.Collider.compound([
            (((x, 0, 0), (0, 0, 0, 1)), rp.SharedShape.cuboid(0.2, 0.3, 0.5))
            for x in (-0.6, 0.6)
        ]),
        0.3,
    ),
}  # fmt: skip
CORNERS = np.array([(-9, 0, -9), (9, 0, -9), (9, 0, 9), (-9, 0, 9)], float)
FLOORS = {
    "box": lambda: rp.Collider.cuboid(9, 0.5, 9).translation((0, -0.5, 0)),
    "mesh": lambda: rp.Collider.trimesh(CORNERS, [(0, 2, 1), (0, 3, 2)]),
    "heightfield": lambda: rp.Collider.heightfield(np.zeros((9, 9)), (18, 1, 18)),
}


@pytest.mark.parametrize("floor", FLOORS)
@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_rests_on_every_floor(shape, floor):
    world = World()
    world.add(rp.RigidBody.fixed(), FLOORS[floor]())
    make, height = SHAPES[shape]
    body = world.body(world.add(dynamic(0.3, height + 1, 0.2), make()))
    run(world, 4)
    assert body.translation.y == pytest.approx(height, abs=0.02)
    assert body.linvel.norm() < 0.05


@pytest.mark.parametrize("speed", [50, 200, 400, 800])
@pytest.mark.parametrize("density", [None, 100, 8000])
def test_a_bullet_does_not_pass_through_a_thin_wall(speed, density):
    """800 m/s is 13 m a step; the wall is 2 cm thick, and fixed or free to move."""
    world = World(gravity=(0, 0, 0))
    kind = rp.RigidBody.dynamic if density else rp.RigidBody.fixed
    plate = rp.Collider.cuboid(0.01, 3, 3).density(density or 1)
    wall = world.add(kind().translation((3.1, 0, 0)), plate)
    shot = dynamic(0, 0, 0).linvel((speed, 0, speed * 0.3)).ccd_enabled(True)
    bullet = world.add(shot, rp.Collider.ball(0.05))
    gaps = []

    def note():
        at = [world.body(h).translation.x for h in (bullet, wall)]
        gaps.append(at[1] - at[0])

    run(world, 0.5, note)
    assert 0 < min(gaps) < 0.1  # it got there, and stayed on its own side


def test_layers_decide_what_collides():
    world = World()
    ground(world)
    one, two = rp.Group.GROUP_1, rp.Group.GROUP_2
    shelf = rp.Collider.cuboid(1, 0.1, 1).translation((0, 2, 0))
    world.add(
        rp.RigidBody.fixed(), shelf.collision_groups(rp.InteractionGroups(one, one))
    )
    heights = []
    for x, layer in ((-0.5, one), (0.5, two)):
        ball = rp.Collider.ball(0.2)
        # everything is on layer 0's floor; only layer 1 meets the shelf
        ball = ball.collision_groups(rp.InteractionGroups(layer, ~two))
        heights.append(world.body(world.add(dynamic(x, 3, 0), ball)))
    run(world, 2)
    assert [b.translation.y for b in heights] == pytest.approx([2.3, 0.2], abs=0.02)


def test_a_sensor_reports_enter_stay_and_exit():
    world = World()
    zone = world.add(rp.RigidBody.fixed(), rp.Collider.cuboid(1, 0.5, 1).sensor(True))
    ball = world.add(dynamic(0, 2, 0), rp.Collider.ball(0.1))
    seen = []
    ball_collider = world.body(ball).colliders[0]
    world.watch(
        world.body(zone).colliders[0], lambda phase, other: seen.append((phase, other))
    )
    run(world, 2)
    assert {other for _, other in seen} == {ball_collider}
    phases = [phase for phase, _ in seen]
    assert phases[0] == "enter" and phases[-1] == "exit"
    assert set(phases[1:-1]) == {"stay"}
    assert world.body(ball).translation.y < -5  # it fell straight through


def test_solid_contact_ends_when_the_other_body_is_removed():
    world = World()
    floor = ground(world)
    box = world.add(dynamic(0, 0.6, 0), rp.Collider.cuboid(0.5, 0.5, 0.5))
    seen = []
    world.watch(world.body(floor).colliders[0], lambda phase, _: seen.append(phase))
    run(world, 0.5)
    assert seen[0] == "enter" and seen[-1] == "stay"
    world.remove(box)
    run(world, 0.1)
    assert seen[-1] == "exit" and seen.count("exit") == 1


def test_a_callback_may_remove_what_it_touched():
    world = World()
    floor = ground(world)
    balls = [world.add(dynamic(x, 1, 0), rp.Collider.ball(0.2)) for x in range(5)]

    def pop(phase, other):
        if phase == "enter":
            world.remove(world.collider(other).parent)

    world.watch(world.body(floor).colliders[0], pop)
    run(world, 2)
    assert not any(ball in world.rapier.rigid_bodies for ball in balls)


# ---------------------------------------------------------------------------- queries


def test_queries_find_things_added_this_very_frame():
    world = World()
    floor = ground(world)
    run(world, 0.1)
    box = world.add(
        rp.RigidBody.fixed().translation((0, 2, 0)), rp.Collider.cuboid(1, 1, 1)
    )
    hit = world.raycast((0, 10, 0), (0, -3, 0))  # any length of direction will do
    assert (hit.body, hit.distance) == (box, pytest.approx(7))
    assert glm.distance(hit.point, glm.vec3(0, 3, 0)) < 1e-4
    assert glm.distance(hit.normal, glm.vec3(0, 1, 0)) < 1e-4
    assert world.raycast((0, 10, 0), (0, -1, 0), distance=6) is None
    below = rp.QueryFilter(exclude_rigid_body=box)
    assert world.raycast((0, 10, 0), (0, -1, 0), filter=below).body == floor

    ball = rp.SharedShape.ball(0.5)
    hit = world.sweep(ball, (-5, 2, 0), (10, 0, 0))
    assert (hit.body, hit.distance) == (box, pytest.approx(3.5, abs=1e-3))
    assert world.sweep(ball, (-5, 5, 0), (10, 0, 0)) is None

    assert world.overlap(ball, (1.4, 2, 0)) == world.body(box).colliders
    assert world.overlap(ball, (1.6, 2, 0)) == []


# ---------------------------------------------------------------------------- characters


def walker(*obstacles, at=(0, 0, 0), **options):
    """A character on the ground, and a function that walks it for some seconds."""
    world = World()
    ground(world)
    for obstacle in obstacles:
        world.add(rp.RigidBody.fixed(), obstacle)
    character = Character(world, at, **options)
    wish = glm.vec3()
    fall = [0.0]

    def move(dt):
        fall[0] = 0.0 if character.grounded else fall[0] - G * dt
        character.move(wish + glm.vec3(0, fall[0], 0), dt)

    world.before_step.append(move)

    def walk(velocity, seconds):
        wish.xyz = velocity
        run(world, seconds)
        return character.feet

    return world, character, walk


def test_a_character_falls_lands_and_walks():
    _, character, walk = walker(at=(0, 1, 0))
    walk((0, 0, 0), 0.1)
    assert not character.grounded
    walk((0, 0, 0), 1)
    assert character.grounded and character.feet.y == pytest.approx(0, abs=0.03)
    assert walk((3, 0, 0), 1).x == pytest.approx(3, abs=0.05)
    assert character.velocity.x == pytest.approx(3, abs=0.01)


@pytest.mark.parametrize("x", [0, 1e-6, -2.5e-6, 1e-5, 1e-4, 0.3])
def test_a_character_stands_anywhere_on_a_huge_floor(x):
    """Rapier's shape casts can miss a 200 m box right over its centre."""
    _, character, walk = walker(at=(x, 0, x))
    for _ in range(60):
        walk((0, 0, 0), 1 / 60)
        assert character.grounded


def test_a_character_slides_along_a_wall():
    wall = rp.Collider.cuboid(0.5, 2, 20).translation((2, 2, 0))
    _, character, walk = walker(wall)
    feet = walk((3, 0, 3), 2)
    assert feet.x == pytest.approx(1.5 - 0.3, abs=0.05)
    assert feet.z == pytest.approx(6, abs=0.3)
    assert character.velocity.x == pytest.approx(0, abs=0.05)


def climb(rise, speed, angle, x):
    """Walk at three wide stairs; how many it climbed."""
    stairs = [
        rp.Collider.cuboid(half, rise * i / 2, 30).translation((at, rise * i / 2, 0))
        for i, half, at in ((1, 0.5, 2), (2, 0.5, 3), (3, 20, 23.5))
    ]
    _, character, walk = walker(*stairs, at=(x, 0, 0), step_height=0.4)
    walk((0, 0, 0), 0.1)
    ahead = speed * math.cos(angle)
    walk((ahead, 0, speed * math.sin(angle)), 7 / ahead)
    assert character.grounded
    return character.feet.y / rise


def test_a_character_climbs_steps_up_to_its_step_height_and_no_higher():
    """Random stairs, speeds and angles: Rapier's own autostep fails 1 in 10 of these."""
    rng = np.random.default_rng(3)
    for _ in range(150):
        rise = rng.uniform(0.05, 0.6)
        if abs(rise - 0.4) < 0.005:
            continue
        case = rise, rng.uniform(0.8, 8), rng.uniform(-0.9, 0.9), rng.uniform(-0.5, 0.5)
        wanted = 3 if rise < 0.4 else 0
        assert climb(*case) == pytest.approx(wanted, abs=0.06), case


def test_a_character_walks_down_stairs_without_leaving_the_ground():
    stairs = [
        rp.Collider.cuboid(0.5, 0.15 * i, 2).translation((-i, 0.15 * i, 0))
        for i in range(1, 5)
    ]
    _, character, walk = walker(*stairs, at=(-4, 1.2, 0))
    walk((0, 0, 0), 0.1)
    for _ in range(120):
        walk((2, 0, 0), 1 / 60)
        assert character.grounded
    assert character.feet.y == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("speed", [1, 3, 7])
@pytest.mark.parametrize("degrees", [10, 30, 44, 46, 70])
def test_a_character_climbs_only_slopes_up_to_its_limit(degrees, speed):
    top = 20 * math.tan(math.radians(degrees))
    corners = [(x, y, z) for x, y in ((2, 0), (22, top), (22, 0)) for z in (-2, 2)]
    ramp = rp.Collider.convex_hull(np.array(corners))
    _, character, walk = walker(ramp, max_slope=45)
    walk((0, 0, 0), 0.1)
    for direction in (speed, -speed):
        for _ in range(round(5 / speed * 60)):
            walk((direction, 0, 0), 1 / 60)
            assert character.grounded
        if direction > 0:
            assert (character.feet.y > 0.4) is (degrees < 45)
    assert character.feet.y == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("motion", [(2, 0, 0), (0, 1, 0), (0, -1, 0)])
def test_a_character_rides_a_moving_platform(motion):
    world = World()
    lift = world.add(
        rp.RigidBody.kinematic_velocity_based().translation((0, 4.9, 0)),
        rp.Collider.cuboid(2, 0.1, 2),
    )
    character = Character(world, (0.5, 5, 0))
    world.before_step.append(
        lambda dt: character.move((0, 0 if character.grounded else -2, 0), dt)
    )
    run(world, 0.2)
    world.body(lift).linvel = motion
    run(world, 2)
    assert character.grounded
    off = character.feet - glm.vec3(*world.body(lift).translation)
    assert glm.distance(off, glm.vec3(0.5, 0.1, 0)) < 0.1
    assert glm.length(character.velocity) < 0.05  # it isn't walking


def test_a_character_shoves_a_box_and_blocks_a_ball():
    world, character, walk = walker()
    box = world.add(dynamic(1.5, 0.5, 0), rp.Collider.cuboid(0.5, 0.5, 0.5).density(50))
    walk((2, 0, 0), 2)
    assert world.body(box).translation.x > 2
    ball = world.add(
        dynamic(*(character.feet + glm.vec3(0, 1, 3))).linvel((0, 0, -10)),
        rp.Collider.ball(0.2),
    )
    walk((0, 0, 0), 0.5)
    assert world.body(ball).translation.z > character.feet.z
