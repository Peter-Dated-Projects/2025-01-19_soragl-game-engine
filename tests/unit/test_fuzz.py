"""Broken input, made from good input with a seeded generator, so a failure repeats.

Files may only be refused with a ValueError that names the line. Bytes from another machine
may only drop the machine that sent them: they must never raise in the game's loop.
When one of these finds a bug, keep its input as a plain test of its own.
"""

import json
import random
import re
import struct

import numpy as np
import pytest

from soragl.io import model
from soragl.net import authority, lockstep, session
from soragl.net.transport import LoopbackNetwork

OBJ = """mtllib good.mtl
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
vt 0 0
vt 1 1
vn 0 0 1
usemtl red
f 1/1/1 2/2/1 3/1/1 4/2/1
usemtl blue
f 1//1 2//1 3//1
f 1 2 3
f -1 -2 -3
"""
MTL = "newmtl red\nKd 1 0 0\nmap_Kd red.png\nnewmtl blue\nKd 0 0 1\n"
JUNK = ["", "/", "//", "-1", "0", "99", "1e400", "nan", "x", "#", "\n", "é", "1/", "/1"]


def broken_text(good: str, rng: random.Random) -> str:
    """`good` with a few words dropped, doubled, swapped or replaced by junk."""
    words = re.split(r"(\s)", good)
    for _ in range(rng.randint(1, 3)):
        i = rng.randrange(len(words))
        words[i] = rng.choice(["", words[i] * 2, rng.choice(words), rng.choice(JUNK)])
    return "".join(words)


def broken_bytes(good: bytes, rng: random.Random) -> bytes:
    """`good` cut short, or with a few bytes changed. Its first byte (the kind) stays."""
    data = bytearray(good)
    for _ in range(rng.randint(1, 4)):
        if len(data) > 1 and rng.random() < 0.3:
            del data[rng.randrange(1, len(data)) :]
        elif len(data) > 1:
            data[rng.randrange(1, len(data))] = rng.randrange(256)
    return bytes(data)


# ---------------------------------------------------------------------------- files


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # numpy, on nan and infinity
def test_a_broken_model_is_read_or_refused_by_line(tmp_path):
    refused = 0
    for seed in range(1500):
        rng = random.Random(seed)
        (tmp_path / "good.mtl").write_text(broken_text(MTL, rng), encoding="utf-8")
        text = broken_text(OBJ, rng)
        try:
            data = model.parse_obj(text, base_dir=tmp_path)
        except ValueError as error:
            assert "line " in str(error), (seed, text)
            refused += 1
            continue
        except Exception as error:
            raise AssertionError(f"seed {seed}: {error!r} from {text!r}") from error
        assert data.vertices.shape[1:] == (model.FLOATS_PER_VERTEX,), (seed, text)
        assert data.vertices.dtype == np.float32
        assert sum(group.count for group in data.groups) == data.vertex_count
        assert all(len(m.diffuse_color) == 3 for m in data.materials.values())
    assert 200 < refused < 1300  # else the breaking is too gentle, or too rough


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("v 1 2\nf 1 1 1", 1),  # used to make a vertex too short for the renderer
        ("v 0 0 0\nvn 1\nf 1//1 1//1 1//1", 2),
        ("v 0 0 0\nvt 0 0\nf /1 1 1", 3),
        ("v 0 0 0\nf 1 1 one", 2),
    ],
)
def test_a_mistake_in_a_model_names_its_line(text, line):
    with pytest.raises(ValueError, match=f"line {line}:"):
        model.parse_obj(text)


@pytest.mark.parametrize("text", ["Kd 1 1 1\nnewmtl", "newmtl red\nKd 1 1"])
def test_a_mistake_in_a_material_file_names_its_line(text, tmp_path):
    (tmp_path / "bad.mtl").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="bad.mtl line 2:"):
        model.parse_obj("mtllib bad.mtl", base_dir=tmp_path)


# ---------------------------------------------------------------------------- network

HELLO = {"protocol": session.PROTOCOL, "game": "g", "version": "1", "sync": ""}
# deep enough that Python's json gives up, small enough to be let through
NESTED = b"[" * 60_000


def message(kind: int, obj) -> bytes:
    return bytes([kind]) + json.dumps(obj).encode()


class Still:
    """A game with nothing in it."""

    def net_input(self):
        return b"input"

    def net_step(self, dt, inputs):
        pass

    def net_snapshot(self):
        return b"snapshot"

    def net_restore(self, data):
        pass


def test_a_stranger_cannot_crash_the_host():
    lan = LoopbackNetwork()
    host = session.HostSession(lan.host(), "g", "1", max_players=10_000)
    honest = session.ClientSession(lan.connect(), "g", "1", name="honest")
    host.poll()
    honest.poll()
    host.poll()
    starts = [NESTED, b"[]", b"null", b"\xff", b'{"name":1e999}']
    for i in range(400):
        rng = random.Random(i)
        stranger = lan.connect()
        body = starts[i] if i < len(starts) else json.dumps(HELLO).encode()
        stranger.send(0, bytes([session.HELLO]) + body)
        for kind in rng.choices(range(12), k=3):
            stranger.send(0, broken_bytes(bytes([kind]) + body, rng))
        host.poll()
    assert honest.poll()[0].kind == "joined"
    assert host.players[honest.player] == {"name": "honest"}  # still in the game


WELCOME = {"player": 1, "players": {"0": {"name": "Host"}}, "info": {}}


@pytest.mark.parametrize(
    "data",
    [
        bytes([session.ROSTER]) + NESTED,
        message(session.ROSTER, {"players": []}),
        message(session.WELCOME, WELCOME | {"players": []}),
        bytes([session.WELCOME]) + b'{"player": 1e999, "players": {}}',
    ],
    ids=["nested", "roster", "welcome", "infinite"],
)
def test_a_broken_host_is_left_not_crashed_on(data):
    lan = LoopbackNetwork()
    host = lan.host()
    client = session.ClientSession(lan.connect(), "g", "1")
    client.poll()
    host.send(host.poll()[0].peer, data)
    assert [event.kind for event in client.poll()] == ["closed"]
    assert client.closed


def tick(number: int) -> bytes:
    return struct.pack("!I", number)


@pytest.mark.parametrize(
    ("make", "good"),
    [
        (lockstep.Lockstep, bytes([lockstep.INPUT]) + tick(3) + b"input"),
        (lockstep.Lockstep, bytes([lockstep.CHECK]) + tick(0) + tick(7)),
        (
            authority.Authority,
            bytes([authority.INPUTS, 1]) + struct.pack("!IH", 1, 5) + b"input",
        ),
    ],
    ids=["lockstep-input", "lockstep-check", "authority-inputs"],
)
def test_a_player_sending_junk_never_stops_the_host(make, good):
    lan = LoopbackNetwork()
    host = make(session.HostSession(lan.host(), "g", "1", max_players=10_000), Still())
    for seed in range(200):
        rng = random.Random(seed)
        cheat = session.ClientSession(lan.connect(), "g", "1")
        for end in (host, cheat, host):  # connect, hello
            end.update(0) if end is host else end.poll()
        cheat.poll()
        assert cheat.joined
        cheat.send(0, b"" if seed == 0 else broken_bytes(good, rng))
        host.update(host.dt)
        cheat.close()
        host.update(host.dt)
    before = host.tick
    host.update(host.dt)
    assert host.tick > before  # alone again, and still running
    assert list(host.session.players) == [0]
