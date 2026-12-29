import pytest
from pyglm import glm

from soragl.graphics.animation import (
    EASINGS,
    AnimationClip,
    Mixer,
    Node,
    Track,
    ease,
    euler,
)
from soragl.graphics.scene3d import Material, Mesh, MeshInstance, Scene, Sprite3D
from soragl.graphics.shot import Key, Shot


def close(a, b, tol=1e-6):
    return all(abs(x - y) < tol for x, y in zip(a, b, strict=True))


def test_every_easing_starts_and_lands_on_its_keys():
    for name in EASINGS:
        f = ease(name)
        assert (f(0), f(1)) == (0, 1), name
        assert abs(f(0.5) - 0.5) < 0.5 or name.endswith(("back", "elastic")), name
    assert ease("in_out_cubic")(0.25) == pytest.approx(1 - ease("in_out_cubic")(0.75))
    golden = {
        "smooth": (0.25, 0.15625),
        "smoother": (0.25, 0.103515625),
        "in_cubic": (0.5, 0.125),
        "out_quad": (0.5, 0.75),
        "in_out_quad": (0.25, 0.125),
        "in_sine": (0.5, 1 - 2**-0.5),
        "out_expo": (0.5, 1 - 2**-5),
        "in_back": (0.5, -0.0876975),
        "out_bounce": (0.5, 0.765625),
    }
    for name, (x, y) in golden.items():
        assert ease(name)(x) == pytest.approx(y), name
    with pytest.raises(KeyError):
        ease("in_out_wobble")


def test_track_interpolates_numbers_vectors_and_holds_outside():
    track = Track([1, 3], [(0, 0, 0), (4, 2, 0)])
    assert track.sample(0) == (0, 0, 0)
    assert track.sample(2) == (2, 1, 0)
    assert track.sample(9) == (4, 2, 0)
    assert Track([0, 2], [0, 10], easing="smooth").sample(0.5) == pytest.approx(1.5625)


def test_repeated_time_jumps_and_discrete_values_switch():
    jump = Track([0, 1, 1, 2], [0, 1, 5, 6])
    assert (jump.sample(0.5), jump.sample(1), jump.sample(1.5)) == (0.5, 5, 5.5)
    pose = Track([0, 0.5], ["rest", "open"])
    assert (pose.sample(0.49), pose.sample(0.5)) == ("rest", "open")


def test_smooth_tracks_pass_through_every_key_and_rest_at_the_ends():
    track = Track([0, 1, 3], [0, 4, 2], interpolation="smooth")
    assert [track.sample(t) for t in (0, 1, 3)] == [0, 4, 2]
    assert track.sample(0.01) - track.sample(0) < 0.01  # flat start
    assert track.sample(1.0) > track.sample(0.99)  # still climbing into the middle key


def test_rotations_slerp_the_short_way():
    track = Track([0, 1], [euler(y=0), euler(y=90)])
    assert track.kind == "quat"
    forward = track.sample(0.5) * glm.vec3(0, 0, 1)
    assert close(forward, (glm.sin(glm.radians(45)), 0, glm.cos(glm.radians(45))))


def test_bad_tracks_fail_early():
    with pytest.raises(ValueError):
        Track([0, 1], [0])
    with pytest.raises(ValueError):
        Track([1, 0], [0, 1])
    with pytest.raises(ValueError):
        Track([0, 1], [0, (1, 2)])
    with pytest.raises(ValueError):
        Track([0, 1, 2], [0, 1, 2], easing=["smooth"])
    with pytest.raises(KeyError):
        Key(0, (0, 0, 0), ease="smoth")


def test_loops_hold_after_their_repetitions():
    clip = AnimationClip(
        "bob", {"hero.position": Track([0, 1], [(0, 0, 0), (0, 1, 0)])}
    )
    mixer = Mixer()
    once = mixer.play(clip, at=2)
    assert once.time(1) == 0 and once.time(2.5) == 0.5 and once.time(9) == 1
    repeat = mixer.play(clip, at=0, loop="repeat", repetitions=2)
    assert repeat.time(1.25) == 0.25 and repeat.time(5) == 1
    pingpong = mixer.play(clip, at=0, loop="pingpong", speed=2)
    assert pingpong.time(0.25) == 0.5 and pingpong.time(0.75) == 0.5
    assert mixer.play(clip, loop="pingpong", repetitions=2).time(5) == 0
    bob = Mixer()
    bob.play(clip, at=1, loop="repeat")
    assert [bob.sample(t)["hero.position"][1] for t in (1.25, 2.5, 3.75)] == [
        0.25,
        0.5,
        0.75,
    ]


def test_crossfade_blends_then_hands_over():
    walk = AnimationClip("walk", {"hero.position": Track([0], [(0, 0, 0)])})
    run = AnimationClip("run", {"hero.position": Track([0], [(4, 0, 0)])})
    mixer = Mixer()
    first = mixer.play(walk)
    mixer.crossfade(first, run, at=1, duration=1)
    assert [mixer.sample(t)["hero.position"][0] for t in (0.5, 1.5, 2)] == [0, 2, 4]


def test_partial_weight_blends_toward_the_rest_pose():
    root = Node("root").add(Node("hero", position=(2, 0, 0)))
    wave = AnimationClip("wave", {"hero.position": Track([0], [(6, 0, 0)])})
    mixer = Mixer(root)
    mixer.play(wave, weight=0.25)
    assert mixer.sample(0)["hero.position"] == (3, 0, 0)
    assert mixer.sample(-1) == {}
    with pytest.raises(KeyError):
        mixer.play(AnimationClip("typo", {"heor.position": Track([0], [(0, 0, 0)])}))


def test_children_follow_their_parent_and_sampling_never_mutates():
    box = MeshInstance(Mesh.box(), Material())
    hand = Node("hand", position=(1, 0, 0), mesh=box)
    tag = Node("tag", sprite=Sprite3D(None, (0, 1, 0), (2, 2)), scale=(0.5, 0.5, 0.5))
    arm = Node("arm", position=(0, 2, 0)).add(hand, tag)
    root = Node("root").add(arm)

    scene = root.draw({"arm.rotation": euler(z=90), "tag.color": (1, 0, 0, 1)})
    elbow_to_hand = scene.meshes[0].model * glm.vec4(0, 0, 0, 1)
    assert close(elbow_to_hand, (0, 3, 0, 1))  # rotated 90 degrees about z
    sprite = scene.sprites[0]
    assert close(sprite.position, (-0.5, 2, 0)) and close(sprite.size, (1, 1))
    assert sprite.color == (1, 0, 0, 1)
    assert arm.rotation == glm.quat() and tag.color is None

    assert root.draw({"arm.visible": False}).meshes == []
    shared = Scene(meshes=[box])
    assert len(root.draw(scene=shared).meshes) == 2 and shared.meshes == [box]
    with pytest.raises(KeyError):
        root.draw({"arm.rotaton": euler()})


def test_shot_keys_take_any_easing_and_keep_the_old_ones():
    keys = [Key(0, (0, 0, 0)), Key(1, (10, 0, 0), ease="in_cubic")]
    assert Shot(keys).pose(0.5)[0].x == pytest.approx(1.25)
    old = Shot([Key(0, (0, 0, 0)), Key(1, (10, 0, 0))])
    assert old.pose(0.25)[0].x == pytest.approx(10 * 0.25 * 0.25 * 2.5)
