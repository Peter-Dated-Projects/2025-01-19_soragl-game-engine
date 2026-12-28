"""Cloth on real shapes. No window, no OpenGL."""

import math

import numpy as np
import pytest

rp = pytest.importorskip("rapier3d")

from soragl.physics3d import Cloth, Water, World  # noqa: E402

G = 9.81
N = 16
TOP = range(N)  # the first row of a hanging sheet


def sheet(size=2.0, at=(0, 0, 0), hanging=False, n=N):
    """An n by n grid of points and its triangles, lying flat or hanging from its top."""
    side = np.linspace(-size / 2, size / 2, n)
    a, b = np.meshgrid(side, side)
    a, b, zero = a.ravel(), b.ravel(), np.zeros(n * n)
    points = np.stack([a, -b, zero] if hanging else [a, zero, b], 1) + at
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    halves = [np.stack(t, -1).reshape(-1, 3) for t in ((a, c, b), (a, d, c))]
    return points, np.concatenate(halves)


def run(world, seconds, each=None):
    for _ in range(round(seconds * 60)):
        world.step()
        if each:
            each()


def stretch(cloth, rest):
    """How much longer its longest edge is than at the start."""
    edges = cloth.pieces[0].edges
    length, was = (
        np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
        for p in (cloth.points, rest)
    )
    return (length / was).max()


SOLIDS = {
    "sphere": (
        lambda: rp.Collider.ball(0.5),
        lambda p: np.linalg.norm(p, axis=1) - 0.5,
    ),
    "box": (
        lambda: rp.Collider.cuboid(0.5, 0.5, 0.5),
        lambda p: np.abs(p).max(axis=1) - 0.5,
    ),
    "capsule": (
        lambda: rp.Collider.capsule_x(0.5, 0.3),
        lambda p: (
            np.linalg.norm(p - np.clip(p, (-0.5, 0, 0), (0.5, 0, 0)), axis=1) - 0.3
        ),
    ),
    "convex": (  # an octahedron
        lambda: rp.Collider.convex_hull(np.concatenate([np.eye(3), -np.eye(3)]) * 0.7),
        lambda p: (np.abs(p).sum(axis=1) - 0.7) / math.sqrt(3),
    ),
}


@pytest.mark.parametrize("shape", SOLIDS)
def test_cloth_drapes_over_a_shape_without_going_in(shape):
    make, distance = SOLIDS[shape]
    world = World()
    world.add(rp.RigidBody.fixed(), make())
    points, triangles = sheet(at=(0, 0.9, 0))
    cloth = Cloth(world, points, triangles)
    closest = []
    run(world, 5, lambda: closest.append(distance(cloth.points).min()))
    assert min(closest) > 0
    # the edges hang down past the middle instead of sticking out like a board
    assert cloth.points[:, 1].min() < 0
    assert stretch(cloth, points) < 1.35  # at worst, the edge on the octahedron's tip


def test_a_pinned_sheet_stays_on_a_ball_that_moves_under_it():
    world = World(gravity=(0, -G, 0))
    ball = world.add(rp.RigidBody.kinematic_position_based(), rp.Collider.ball(0.5))
    points, triangles = sheet(size=3, at=(0, 0.6, 0), n=20)
    corners = (0, 19, 380, 399)
    cloth = Cloth(world, points, triangles, pins=corners)
    time, closest = [0.0], []

    def push(dt):
        time[0] += dt
        across, up = 0.5 * math.sin(2 * time[0]), 0.2 * math.sin(3 * time[0])
        world.body(ball).set_next_kinematic_translation((across, up, 0))

    def note():
        middle = np.array([*world.body(ball).translation])
        closest.append(np.linalg.norm(cloth.points - middle, axis=1).min())

    world.before_step.append(push)
    run(world, 8, note)
    assert min(closest) > 0.49  # thickness is what gives, at worst
    assert np.allclose(cloth.points[list(corners)], points[list(corners)], atol=1e-5)
    assert stretch(cloth, points) < 1.4
    assert np.isfinite(cloth.points).all()


@pytest.mark.parametrize("mass", [0.2, 20])
def test_tethers_keep_a_hanging_sheet_from_sagging(mass):
    lengths = []
    for tethers in (False, True):
        world = World()
        cloth = Cloth(world, *sheet(hanging=True), mass=mass, pins=TOP, tethers=tethers)
        run(world, 5)
        lengths.append(1 - cloth.points[:, 1].min())
    assert cloth.asleep
    assert 2.01 < lengths[0] < 2.2
    assert lengths[1] == pytest.approx(2, abs=0.005)


def test_stiffness_settings_do_what_they_say():
    def hang(**options):
        world = World()
        cloth = Cloth(world, *sheet(hanging=True), pins=TOP, **options)
        run(world, 4)
        return 1 - cloth.points[:, 1].min()

    assert hang(stretch=120) < hang(stretch=60) < hang(stretch=20)
    assert hang(stretch=20, iterations=6) < hang(stretch=20)

    def droop(bend):
        """How far a sheet sinks past the edge of a table."""
        world = World()
        world.add(rp.RigidBody.fixed(), rp.Collider.cuboid(0.3, 0.5, 2))
        cloth = Cloth(world, *sheet(size=1.4, at=(0, 0.55, 0)), bend=bend)
        run(world, 0.6)
        return cloth.points[:, 1].min()

    assert droop(None) < droop(40)


def test_falling_flat_it_reaches_the_speed_drag_allows():
    world = World()
    cloth = Cloth(world, *sheet(at=(0, 90, 0)), mass=0.5)
    run(world, 4)
    speed = cloth.pieces[0].particle_velocities[:, 1].mean()
    assert speed == pytest.approx(-math.sqrt(2 * 0.5 / 4 * G / 1.2), rel=0.06)
    world = World()
    cloth = Cloth(world, *sheet(at=(0, 90, 0)), mass=0.5, air=0)
    run(world, 1)
    assert cloth.pieces[0].particle_velocities[:, 1].mean() == pytest.approx(
        -G, rel=0.01
    )


def test_wind_lifts_a_flag_and_leaves_its_pins_alone():
    points, triangles = sheet(hanging=True)
    leans = []
    for wind in (0, 3, 12, 60):
        world = World()
        cloth = Cloth(world, points, triangles, mass=1, pins=TOP, wind=(0, 0, wind))
        run(world, 5)
        assert np.allclose(cloth.points[:N], points[:N], atol=1e-5)
        assert np.isfinite(cloth.points).all()
        leans.append(cloth.points[-N:, 2].mean())
    assert abs(leans[0]) < 0.01
    assert leans[0] < leans[1] < leans[2] < leans[3]


def test_wind_wakes_sleeping_cloth():
    world = World()
    cloth = Cloth(world, *sheet(hanging=True), pins=TOP, tethers=True)
    run(world, 5)
    assert cloth.asleep
    cloth.wind = (0, 0, 6)
    run(world, 1)
    assert cloth.points[-N:, 2].mean() > 0.2


def test_a_body_carries_the_cloth_attached_to_it():
    world = World()
    pole = world.add(rp.RigidBody.kinematic_velocity_based(), rp.Collider.ball(0.05))
    points, triangles = sheet(size=1, at=(0, 0, 0.3), hanging=True)
    cloth = Cloth(world, points, triangles)
    cloth.attach(TOP, pole)
    world.body(pole).linvel = (1.5, 0, 0)
    run(world, 3)
    assert np.allclose(cloth.points[:N], points[:N] + (4.5, 0, 0), atol=0.03)
    cloth.detach(TOP)
    run(world, 1)
    assert cloth.points[:, 1].max() < -1


def test_cloth_pulls_on_what_hangs_from_it():
    world = World()
    crate = rp.RigidBody.dynamic().translation((0, -1.2, 0))
    crate = world.add(crate, rp.Collider.cuboid(0.2, 0.2, 0.2).density(60))
    points, triangles = sheet(hanging=True)
    cloth = Cloth(world, points, triangles, pins=TOP, tethers=True)
    cloth.attach(range(N * N - 10, N * N - 6), crate)
    lowest = []
    run(world, 5, lambda: lowest.append(world.body(crate).translation.y))
    assert min(lowest) > -1.4
    assert stretch(cloth, points) < 1.1
    cloth.release()
    run(world, 1)
    assert world.body(crate).translation.y < -4


def test_a_thrown_ball_is_caught():
    world = World()
    cloth = Cloth(world, *sheet(hanging=True), pins=TOP)
    ball = rp.RigidBody.dynamic().translation((0, 0, 3)).linvel((0, 1.5, -12))
    ball = world.add(ball, rp.Collider.ball(0.15).density(20))
    run(world, 1)
    assert world.body(ball).translation.z > -1
    assert np.isfinite(cloth.points).all()


def test_it_only_tears_when_asked_to():
    def hit(tear):
        world = World()
        cloth = Cloth(world, *sheet(hanging=True), pins=TOP, tear=tear)
        ball = rp.RigidBody.dynamic().translation((0, -0.3, 2)).linvel((0, 0, -30))
        world.add(ball.ccd_enabled(True), rp.Collider.ball(0.3).density(300))
        run(world, 2)
        return cloth

    whole, torn = hit(None), hit(0.3)
    assert len(whole.pieces) == 1 and len(whole.points) == N * N
    # a rip gives points twins, one for each side, and may cut pieces off
    assert len(torn.points) > N * N or len(torn.pieces) > 1
    assert torn.triangles.max() == len(torn.points) - 1
    assert len(torn.held) == len(torn.points)
    assert len(torn.mesh().vertices) == 6 * len(torn.triangles)
    assert np.isfinite(torn.points).all()
    torn.release()
    assert len(torn.world.rapier.soft_bodies) == 0


def test_self_collision_keeps_folded_layers_apart():
    def fold(self_collide):
        """A flap folded right over, falling onto its other half."""
        points, triangles = sheet(size=2)
        over = points[:, 0] > 0.05
        points[over] = points[over] * (-1, 1, 1) + (0, 0.3, 0)
        world = World()
        floor = rp.Collider.cuboid(9, 0.5, 9).translation((0, -0.52, 0))
        world.add(rp.RigidBody.fixed(), floor)
        cloth = Cloth(
            world, points, triangles, thickness=0.03, self_collide=self_collide
        )
        run(world, 4)
        return np.median(cloth.points[over, 1])

    assert fold(True) > fold(False) + 0.03


def test_layers_let_cloth_ignore_things():
    world = World()
    mine = rp.InteractionGroups(rp.Group.GROUP_2, ~rp.Group.GROUP_1)
    floor = rp.Collider.cuboid(9, 0.5, 9).translation((0, -0.5, 0))
    world.add(
        rp.RigidBody.fixed(),
        floor.collision_groups(rp.InteractionGroups(rp.Group.GROUP_1, rp.Group.ALL)),
    )
    ghost = Cloth(
        world,
        *sheet(at=(0, 0.5, 0)),
        surface=rp.Collider.ball(1).collision_groups(mine),
    )
    solid = Cloth(world, *sheet(at=(4, 0.5, 0)))
    run(world, 2)
    assert ghost.points[:, 1].max() < -0.5
    assert solid.points[:, 1].min() > 0


def test_cloth_sinks_in_water_without_confusing_it():
    world = World()
    water = Water(world, (-5, -3, -5), (5, 0, 5))
    cloth = Cloth(world, *sheet(at=(0, 0.2, 0)))
    run(world, 2)
    assert cloth.points[:, 1].max() < 0
    assert water.calm


def test_the_same_cloth_falls_the_same_way():
    def fall():
        world = World()
        world.add(rp.RigidBody.fixed(), rp.Collider.ball(0.5))
        cloth = Cloth(world, *sheet(at=(0.1, 0.8, 0)), wind=(1, 0, 2))
        run(world, 2)
        return cloth.points

    assert np.array_equal(fall(), fall())


def test_the_mesh_follows_blends_and_rests():
    world = World(gravity=(0, 0, 0))
    points, triangles = sheet()
    cloth = Cloth(world, points, triangles, air=0)
    mesh = cloth.mesh()
    assert len(mesh.vertices) == 6 * len(triangles)  # both sides
    cloth.pieces[0].particle_velocities = np.full((N * N, 3), (0, 6.0, 0))
    world.step()
    world.advance(1.5 / 60)  # another step, and half of the next
    assert cloth.mesh() is mesh
    assert mesh.vertices[:, 1].mean() == pytest.approx(0.15, abs=1e-3)
    cloth.pieces[0].particle_velocities = np.zeros((N * N, 3))
    run(world, 5)
    assert cloth.asleep
    cloth.mesh()
    drawn = mesh.version
    cloth.mesh()
    assert mesh.version == drawn  # at rest, it isn't uploaded again


def test_tethers_without_pins_are_refused():
    with pytest.raises(ValueError, match="pins"):
        Cloth(World(), *sheet(), tethers=True)
