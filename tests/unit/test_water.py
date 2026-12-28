"""Water against Archimedes. No window, no OpenGL."""

import numpy as np
import pytest

rp = pytest.importorskip("rapier3d")

from soragl.graphics.scene3d import ParticleEmitter  # noqa: E402
from soragl.physics3d import Water, World  # noqa: E402

G = 9.81


def pool(half=5, depth=4, **options):
    """A pool with a floor and walls; its surface is at y = 0."""
    world = World()
    floor = rp.Collider.cuboid(half, 0.5, half).translation((0, -depth - 0.5, 0))
    walls = [
        rp.Collider.cuboid(0.5 if x else half, 9, 0.5 if z else half).translation(
            (x * (half + 0.5), 0, z * (half + 0.5))
        )
        for x, z in ((1, 0), (-1, 0), (0, 1), (0, -1))
    ]
    world.add(rp.RigidBody.fixed(), floor, *walls)
    return world, Water(world, (-half, -depth, -half), (half, 0, half), **options)


def drop(world, shape, density, at=(0, 1, 0), **body):
    build = rp.RigidBody.dynamic().translation(at)
    for name, value in body.items():
        build = getattr(build, name)(value)
    return world.body(world.add(build, shape.density(density)))


def run(world, seconds, each=None):
    for _ in range(round(seconds * 60)):
        world.step()
        if each:
            each()


@pytest.mark.parametrize("density", [50, 100, 300, 800, 950])
def test_a_box_floats_as_deep_as_it_is_heavy(density):
    world, water = pool()
    box = drop(world, rp.Collider.cuboid(0.5, 0.5, 0.5), density)
    run(world, 30)
    assert box.translation.y == pytest.approx(0.5 - density / 1000, abs=0.03)
    assert box.is_sleeping and water.calm  # and then it costs nothing


@pytest.mark.parametrize(
    "shape",
    [
        lambda: rp.Collider.ball(0.06),
        lambda: rp.Collider.ball(0.8),
        lambda: rp.Collider.cuboid(2, 0.1, 2),
        lambda: rp.Collider.cuboid(1.5, 0.05, 0.5),
        lambda: rp.Collider.capsule_x(0.5, 0.3),
        lambda: rp.Collider.cylinder(0.1, 0.8),
    ],
    ids=["marble", "ball", "raft", "plank", "capsule", "disc"],
)
def test_every_shape_comes_to_rest_half_under(shape):
    """Coupled the wrong way round, a body and its own waves rock each other forever."""
    world, _ = pool(10)
    body = drop(world, shape(), 500, at=(0, 0.6, 0), rotation=(0.2, 0, 0.3))
    run(world, 40)
    assert body.is_sleeping
    assert body.translation.y == pytest.approx(0, abs=0.03)


def test_a_crowd_of_random_things_settles():
    world, water = pool(8)
    rng = np.random.default_rng(1)
    bodies = []
    for i in range(12):
        a, b, c = rng.uniform(0.1, 0.7, 3)
        shape = (rp.Collider.cuboid(a, b, c), rp.Collider.cylinder(a, b))[i % 2]
        at = (i % 4 * 4 - 6, rng.uniform(0.5, 3), i // 4 * 4 - 4)
        turn = tuple(rng.uniform(-1, 1, 3))
        bodies.append(drop(world, shape, rng.uniform(20, 900), at, rotation=turn))
    highest = []
    run(world, 45, lambda: highest.append(np.abs(water.heights).max()))
    assert max(highest) < 1
    assert all(body.is_sleeping for body in bodies)


def test_heavy_things_sink_to_the_bottom_no_faster_than_drag_allows():
    world, _ = pool(depth=20)
    stone = drop(world, rp.Collider.ball(0.3), 2500, at=(0, -1, 0))
    speeds = []
    run(world, 10, lambda: speeds.append(-stone.linvel.y))
    assert 1 < max(speeds) < 4
    assert stone.translation.y == pytest.approx(-20 + 0.3, abs=0.02)


def test_a_balloon_rises_no_faster_than_water_lets_it():
    world, _ = pool()
    ball = drop(world, rp.Collider.ball(0.3), 1, at=(0, -3, 0))
    world.step()
    assert 0 < ball.linvel.y <= 2 * G / 60 * 1.01


def test_water_slows_spin():
    world, _ = pool()
    wet = drop(
        world, rp.Collider.cuboid(0.5, 0.5, 0.5), 1000, (0, -2, 0), angvel=(0, 5, 0)
    )
    dry = drop(
        world, rp.Collider.cuboid(0.5, 0.5, 0.5), 1000, (0, 90, 0), angvel=(0, 5, 0)
    )
    run(world, 2)
    assert wet.angvel.y < 1.5
    assert dry.angvel.y == pytest.approx(5, rel=0.01)


def test_goo_is_thicker_than_water():
    sunk = []
    for thickness in (0.5, 30):
        world, _ = pool(thickness=thickness)
        stone = drop(world, rp.Collider.ball(0.3), 2000, at=(0, -0.5, 0))
        run(world, 1)
        sunk.append(-0.5 - stone.translation.y)
    assert sunk[1] < sunk[0] / 4


def test_a_current_carries_things_along():
    world, _ = pool(20, flow=(1.5, 0, 0))
    log = drop(world, rp.Collider.capsule_x(0.5, 0.2), 600, at=(-10, 0, 0))
    run(world, 8)
    assert log.linvel.x == pytest.approx(1.5, abs=0.1)


def test_waves_from_one_thing_rock_another():
    """The whole loop: body to water to body, across a gap."""
    world, water = pool(10)
    boat = drop(world, rp.Collider.cuboid(0.5, 0.2, 0.5), 400, at=(6, 0.05, 0))
    run(world, 15)
    assert boat.is_sleeping
    drop(world, rp.Collider.ball(1), 900, at=(-4, 4, 0))
    bob = []
    run(world, 5, lambda: bob.append(boat.translation.y))
    assert max(bob) - min(bob) > 0.03


def test_the_water_level_rises_where_a_body_goes_in():
    world, water = pool()
    drop(world, rp.Collider.ball(0.8), 5000, at=(0, 0.3, 0), linvel=(0, -3, 0))
    run(world, 0.1)
    assert water.height_at(0, 0) > 0.05
    assert abs(water.height_at(4.5, 4.5)) < 0.01


def test_leaving_the_water_gives_gravity_back():
    world, water = pool()
    ball = drop(world, rp.Collider.ball(0.3), 100, at=(0, -1, 0), gravity_scale=0.5)
    world.step()
    assert ball.gravity_scale < 0
    ball.translation = (30, 50, 0)
    run(world, 0.1)
    assert ball.gravity_scale == 0.5
    ball.translation = (0, -1, 0)
    world.step()
    water.release()
    assert ball.gravity_scale == 0.5


def test_a_wet_body_can_be_removed():
    world, water = pool()
    ball = world.add(rp.RigidBody.dynamic(), rp.Collider.ball(0.5).density(500))
    run(world, 0.5)
    world.remove(ball)
    run(world, 20)
    assert water.calm


def test_splashes_keep_to_their_budget():
    emitter = ParticleEmitter(max_particles=100, lifetime=(1, 1))
    world, _ = pool(splash=emitter)
    most = []

    def note():
        most.append(emitter.count)

    drop(world, rp.Collider.ball(0.3), 500, at=(0, 0.1, 0))  # slips in
    run(world, 1, note)
    assert max(most) == 0
    for x in range(-4, 5):
        drop(world, rp.Collider.ball(0.4), 900, at=(x, 6, 0))
    run(world, 4, note)
    assert max(most) == 100
    assert emitter.count == 0  # and they're gone again


def test_a_bigger_lake_costs_no_more():
    world = World()
    pond = Water(world, (0, -1, 0), (10, 0, 5), cells=32)
    lake = Water(world, (0, -1, 0), (1000, 0, 500), cells=32)
    assert pond.heights.shape == lake.heights.shape == (32, 16)


def test_the_same_drop_makes_the_same_waves():
    def splash():
        world, water = pool()
        for i in range(4):
            drop(world, rp.Collider.cuboid(0.4, 0.3, 0.5), 400, at=(i - 2, 2 + i, 0))
        run(world, 3)
        return world.rapier.snapshot(), water.heights

    (one, waves), (two, again) = splash(), splash()
    assert one == two
    assert np.array_equal(waves, again)


def test_the_surface_mesh_follows_the_waves():
    world, water = pool()
    mesh = water.mesh()
    world.step()
    assert (
        water.mesh() is mesh and mesh.version == 0
    )  # still water isn't uploaded again
    assert (mesh.vertices[:, 1] == 0).all() and (mesh.vertices[:, 6] == 1).all()
    x, z = mesh.vertices[:, 0], mesh.vertices[:, 2]
    assert (x.min(), x.max(), z.min(), z.max()) == (-5, 5, -5, 5)
    drop(world, rp.Collider.ball(0.8), 900, at=(0, 2, 0))
    run(world, 1)
    assert water.mesh() is mesh and mesh.version == 1
    assert np.ptp(mesh.vertices[:, 1]) > 0.02
    run(world, 40)
    water.mesh()
    settled = mesh.version
    assert (mesh.vertices[:, 1] == 0).all()  # flat again, and that was the last upload
    water.mesh()
    assert mesh.version == settled


def test_bad_boxes_are_refused():
    with pytest.raises(ValueError, match="low < high"):
        Water(World(), (0, 0, 0), (5, -1, 5))
