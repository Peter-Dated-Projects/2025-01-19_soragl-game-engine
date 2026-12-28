import random

import pytest

from soragl.io import model

CUBE_FACE = """
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3 4
"""


def test_quad_is_split_into_two_triangles_with_flat_normals():
    data = model.parse_obj(CUBE_FACE)

    assert data.vertex_count == 6
    assert data.vertices.shape == (6, 8)
    assert (data.vertices[:, 5:] == [0, 0, 1]).all()


def test_uvs_and_normals_are_read_from_slash_references():
    data = model.parse_obj(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 0 1\n"
        "vn 0 0 -1\n"
        "f 1/1/1 2/2/1 3/3/1\n"
    )

    assert data.vertices[1].tolist() == [1, 0, 0, 1, 0, 0, 0, -1]


def test_negative_indices_count_back_from_the_latest_vertex():
    data = model.parse_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n")

    assert data.vertices[:, :3].tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


def test_usemtl_splits_the_model_into_groups_and_mtl_supplies_the_texture(tmp_path):
    (tmp_path / "cat.mtl").write_text(
        "newmtl fur\nKd 0.5 0.25 0.1\nmap_Kd fur.png\n", encoding="utf-8"
    )
    obj = tmp_path / "cat.obj"
    obj.write_text(
        "mtllib cat.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n"
        "usemtl fur\nf 1 2 3\nusemtl bare\nf 1 2 3\n",
        encoding="utf-8",
    )

    data = model.load_obj(obj)

    assert [(g.material, g.start, g.count) for g in data.groups] == [
        ("fur", 0, 3),
        ("bare", 3, 3),
    ]
    assert data.materials["fur"].diffuse_color == (0.5, 0.25, 0.1)
    assert data.materials["fur"].diffuse_map == tmp_path / "fur.png"


def test_bounds_cover_every_vertex():
    low, high = model.parse_obj(CUBE_FACE).bounds()

    assert low.tolist() == [0, 0, 0]
    assert high.tolist() == [1, 1, 0]


def test_face_with_an_out_of_range_index_names_the_line():
    with pytest.raises(ValueError, match="line 2"):
        model.parse_obj("v 0 0 0\nf 1 2 3\n")


# --- the fast way through a plain file, against the line-by-line one ---


def random_obj(seed: int) -> str:
    """A plain file: triangles to hexagons, materials, blocks in pieces, stray comments."""
    rng = random.Random(seed)
    uvs = rng.random() < 0.5
    number = lambda: rng.choice(["%.6f", "%g", "%e", "%d"]) % rng.uniform(-50, 50)  # noqa: E731
    lines, counts = ["# made up", "mtllib none.mtl"], {"v": 0, "vt": 0, "vn": 0}
    for _ in range(rng.randint(1, 5)):
        for keyword, width in (("v", 3), ("vt", 2), ("vn", 3)):
            for _ in range(rng.randint(3, 9)):
                numbers = " ".join(number() for _ in range(width))
                lines.append(f"{rng.choice(['', '  '])}{keyword}  {numbers} ")
                counts[keyword] += 1
        lines += rng.choice([[], [""], ["o thing"], ["s off", "# note"]])
        for _ in range(rng.randint(0, 2)):
            lines.append(f"usemtl {rng.choice('abc')} # why")
        for _ in range(rng.randint(1, 6)):
            corners = []
            for _ in range(rng.randint(3, 6)):
                v, vt, vn = (rng.randint(1, counts[k]) for k in ("v", "vt", "vn"))
                corners.append(f"{v}/{vt if uvs else ''}/{vn}")
            lines.append("f " + " ".join(corners))
    return rng.choice(["\n", "\r\n"]).join(lines) + rng.choice(["", "\n"])


@pytest.mark.parametrize("seed", range(40))
def test_a_plain_file_reads_the_same_both_ways(seed):
    text = random_obj(seed)
    fast, slow = model._parse_plain(text, None), model._parse_any(text, None)

    assert fast.vertices.dtype == slow.vertices.dtype
    assert fast.vertices.tobytes() == slow.vertices.tobytes()
    assert fast.groups == slow.groups


CORNERS = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n"


@pytest.mark.parametrize(
    "text",
    [
        "",
        CORNERS + "f 1 2 3",
        CORNERS + "f 1/1 2/1 3/1",
        CORNERS + "f 1//1 2//1 3",
        CORNERS + "f 1//1 2/1/1 3//1",
        CORNERS + "f -3//-1 -2//-1 -1//-1",
        CORNERS + "f 1//1 2//1 3//1 # a note",
        CORNERS.replace("1 0 0", "1 0 0 0.5 0.5 0.5") + "f 1//1 2//1 3//1",
    ],
)
def test_anything_else_goes_line_by_line(text):
    assert model._parse_plain(text, None) is None
    assert model.parse_obj(text).vertex_count == (3 if text else 0)


@pytest.mark.parametrize(
    "text",
    [
        CORNERS + "f 1//1 2//1",
        CORNERS + "f 1//1 2//1 4//1",
        CORNERS + "f 1//1 2//1 3//2",
        CORNERS + "f 0//1 2//1 3//1",
        "v 0 0 x\nv 1 0 0\nv 0 1 0\nvn 0 0 1\nf 1//1 2//1 3//1",
    ],
)
def test_a_mistake_in_a_plain_file_names_the_line(text):
    line = 1 if "x" in text else 6
    with pytest.raises(ValueError, match=f"line {line}"):
        model.parse_obj(text)
