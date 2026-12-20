import math

import pytest
from pyglm import glm

from soragl.graphics.camera import Camera3D
from soragl.graphics.renderer3d import Renderer
from soragl.graphics.scene3d import Sprite3D
from soragl.graphics.shot import Key, Shake, Shot


def reel_camera(locked=True):
    return Camera3D(
        0, orthogonal=True, width=90, height=160, orientation_lock=locked, far=500
    )


def ndc(camera, point):
    clip = camera.projection * camera.view * glm.vec4(*point, 1)
    return clip.x / clip.w, clip.y / clip.w


def shoot(*keys, t=0.0, locked=True):
    camera = reel_camera(locked)
    Shot(list(keys)).apply(camera, t)
    return camera


def test_roll_turns_the_camera_counter_clockwise_like_three_js():
    for locked in (True, False):
        camera = shoot(
            Key(0, (0, 0, 0), yaw=0, pitch=0, height=8, roll=90), locked=locked
        )
        assert ndc(camera, (0, 2, 0)) == pytest.approx((2 / 4 * 160 / 90, 0), abs=1e-5)
    level = shoot(Key(0, (0, 0, 0), yaw=0, pitch=0, height=8))
    assert ndc(level, (0, 2, 0)) == pytest.approx((0, 0.5), abs=1e-5)


def test_perspective_frames_height_at_the_target_and_dolly_zooms():
    shot = Shot(
        [
            Key(0, (0, 0, 0), yaw=0, pitch=0, height=8, fov=30),
            Key(1, (0, 0, 0), yaw=0, pitch=0, height=8, fov=70, ease="linear"),
        ]
    )
    camera = reel_camera()
    distances = []
    for t in (0, 0.5, 1):
        shot.apply(camera, t)
        assert not camera.orthogonal
        assert ndc(camera, (0, 4, 0)) == pytest.approx((0, 1), abs=1e-5)
        distances.append(glm.length(camera.position))
    assert distances[0] == pytest.approx(4 / math.tan(math.radians(15)))
    assert distances[0] > distances[1] > distances[2]  # the background widens


def test_projection_switches_only_on_a_cut():
    with pytest.raises(ValueError):
        Shot([Key(0, (0, 0, 0)), Key(1, (0, 0, 0), fov=40)])
    shot = Shot([Key(0, (0, 0, 0)), Key(1, (0, 0, 0), fov=40, ease="cut")])
    camera = reel_camera()
    shot.apply(camera, 0.99)
    assert camera.orthogonal
    shot.apply(camera, 1)
    assert not camera.orthogonal and camera.fov == 40
    with pytest.raises(ValueError):
        Key(0, (0, 0, 0), fov=180)


def test_eye_places_a_perspective_camera_and_pans_like_a_tripod():
    eye = (3, 4, 10)
    shot = Shot([Key(0, lambda t: (t, 0, 0), eye=eye, fov=40)])
    camera = reel_camera()
    for t in (0, 2):
        shot.apply(camera, t)
        assert tuple(camera.position) == pytest.approx(eye, abs=1e-4)
        assert ndc(camera, (t, 0, 0)) == pytest.approx((0, 0), abs=1e-5)

    flat = shoot(Key(0, (0, 0, 0), eye=(0, 5, 5), height=6))
    assert camera.orthogonal is False and flat.orthogonal
    assert tuple(glm.normalize(flat.forward)) == pytest.approx(
        (0, -(0.5**0.5), -(0.5**0.5)), abs=1e-6
    )


def test_eye_keys_turn_the_short_way_round():
    shot = Shot(
        [
            Key(
                0,
                (0, 0, 0),
                eye=(math.sin(math.radians(170)), 0, math.cos(math.radians(170))),
            ),
            Key(
                1,
                (0, 0, 0),
                eye=(math.sin(math.radians(-170)), 0, math.cos(math.radians(-170))),
                ease="linear",
            ),
        ]
    )
    assert shot.pose(0.5)[1] % 360 == pytest.approx(180)


def test_screen_puts_the_target_where_asked():
    for fov in (None, 50):
        camera = shoot(
            Key(0, (1, 2, 3), yaw=20, pitch=30, height=8, fov=fov, screen=(0.5, -0.33))
        )
        assert ndc(camera, (1, 2, 3)) == pytest.approx((0.5, -0.33), abs=1e-5)


def test_roll_shake_kicks_and_dies_away():
    shot = Shot([Key(0, (0, 0, 0))], shakes=[Shake(1, 0.23, 0, 15, roll=5)])
    kicks = [shot.shake_roll(1 + n / 30) for n in range(3)]
    assert abs(kicks[0]) > 1 and kicks[0] * kicks[1] < 0 and kicks[1] * kicks[2] < 0
    assert shot.shake_roll(1.3) == 0


def test_screen_sprites_stay_upright_in_a_rolled_picture():
    camera = shoot(Key(0, (0, 0, 0), yaw=0, pitch=0, roll=30))
    sprite = Sprite3D(None, (0, 0, 0), (1, 1), billboard="screen")
    right, up = Renderer._sprite_axes(sprite, camera.forward, camera.up)
    assert tuple(glm.normalize(up)) == pytest.approx(tuple(camera.up), abs=1e-6)
    full = Renderer._sprite_axes(
        Sprite3D(None, (0, 0, 0), billboard="full"), camera.forward
    )
    assert tuple(full[1]) == pytest.approx((0, 1, 0), abs=1e-6)  # stays with the world
