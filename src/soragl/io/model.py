"""Wavefront .obj / .mtl parsing into GPU-ready vertex data."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

VERTEX_FORMAT = "3f 2f 3f"
"""moderngl buffer format of `ModelData.vertices`: position, uv, normal."""

FLOATS_PER_VERTEX = 8

# neighbouring lines that start with the same word
_RUNS = re.compile(r"^[ \t]*+(\S++)(?:.*+\n[ \t]*+\1(?=\s))*+.*+", re.MULTILINE)


@dataclass(frozen=True)
class Material:
    name: str
    diffuse_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    diffuse_map: Path | None = None


@dataclass(frozen=True)
class MeshGroup:
    """A run of vertices drawn with a single material."""

    material: str | None
    start: int
    count: int


@dataclass
class ModelData:
    vertices: np.ndarray
    groups: list[MeshGroup] = field(default_factory=list)
    materials: dict[str, Material] = field(default_factory=dict)

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    @property
    def nbytes(self) -> int:
        return self.vertices.nbytes

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The axis-aligned bounding box as (min corner, max corner)."""
        positions = self.vertices[:, :3]
        return positions.min(axis=0), positions.max(axis=0)


# ======================================================================== #
# obj
# ======================================================================== #


def load_obj(path: Path) -> ModelData:
    path = Path(path)
    return parse_obj(path.read_text(encoding="utf-8"), base_dir=path.parent)


def parse_obj(text: str, base_dir: Path | None = None) -> ModelData:
    """Parse .obj text into unindexed triangles.

    Polygons are fan-triangulated (so they must be convex). Missing normals
    become flat face normals and missing uvs become (0, 0).
    """
    return _parse_plain(text, base_dir) or _parse_any(text, base_dir)


def _parse_plain(text: str, base_dir: Path | None) -> ModelData | None:
    """Parse the .obj text most exporters write, about 10 times as fast as `_parse_any`:
    all corners `v//vn` or all `v/vt/vn`, with positive indices. None if it's any other
    kind, or has a mistake in it."""
    blocks: dict[str, list[str]] = {"v": [], "vt": [], "vn": [], "f": []}
    libraries: list[str] = []
    switches: list[tuple[str | None, int]] = [(None, 0)]  # material, faces before it
    face_count = 0
    for run in _RUNS.finditer(text):
        keyword, block = run[1], run[0]
        if keyword in blocks:
            blocks[keyword].append(block)
            if keyword == "f":
                face_count += block.count("\n") + 1
        elif keyword in ("usemtl", "mtllib"):
            for line in block.split("\n"):
                args = line.split("#", 1)[0].split()[1:]
                if keyword == "mtllib":
                    libraries += args
                else:
                    switches.append((args[0] if args else None, face_count))

    faces = "\n".join(blocks["f"])
    slashes, doubles = faces.count("/"), faces.count("//")
    if not slashes or doubles not in (0, slashes / 2):
        return None
    keywords = ("v", "vn") if doubles else ("v", "vt", "vn")
    corners = _table(
        faces.replace("/", " "), "f", len(keywords), slashes // 2, np.int64
    )
    if corners is None or corners.min() < 1:
        return None

    # split each face into a fan of triangles round its first corner
    raw = np.frombuffer(faces.encode(), np.uint8)
    ends = np.append(np.flatnonzero(raw == ord("\n")), len(raw))
    slashes_before = np.searchsorted(np.flatnonzero(raw == ord("/")), ends)
    sides, odd = np.divmod(np.diff(slashes_before, prepend=0), 2)
    if odd.any() or sides.min() < 3:
        return None
    fans = sides - 2
    fan_ends = np.cumsum(fans)
    first = np.repeat(np.cumsum(sides) - sides, fans)
    second = first + 1 + np.arange(len(first)) - np.repeat(fan_ends - fans, fans)
    order = np.stack([first, second, second + 1], axis=1).reshape(-1)

    vertices = np.zeros((len(order), FLOATS_PER_VERTEX), dtype=np.float32)
    columns = {"v": slice(0, 3), "vt": slice(3, 5), "vn": slice(5, 8)}
    for keyword, index in zip(keywords, corners.T, strict=True):
        lines = "\n".join(blocks[keyword])
        column = columns[keyword]
        width = column.stop - column.start
        values = _table(lines, keyword, width, lines.count("\n") + 1, np.float64)
        if values is None or index.max() > len(values):
            return None
        vertices[:, column] = values.astype(np.float32)[index[order] - 1]

    row = 3 * np.append(0, fan_ends)
    starts = [int(row[faces_before]) for _, faces_before in switches]
    groups = [
        MeshGroup(material, start, end - start)
        for (material, _), start, end in zip(
            switches, starts, [*starts[1:], len(order)], strict=True
        )
        if end > start
    ]
    materials: dict[str, Material] = {}
    for name in libraries if base_dir is not None else ():
        materials.update(_load_mtl(base_dir / name))
    return ModelData(vertices=vertices, groups=groups, materials=materials)


def _table(lines: str, keyword: str, width: int, rows: int, dtype) -> np.ndarray | None:
    """The numbers after each `keyword`, or None if there aren't exactly rows x width."""
    try:
        numbers = np.fromstring(lines.replace(keyword, " "), dtype, sep=" ")
    except (ValueError, DeprecationWarning):  # numpy's answer to anything but numbers
        return None
    return numbers.reshape(rows, width) if len(numbers) == rows * width else None


def _parse_any(text: str, base_dir: Path | None) -> ModelData:
    """Parse any .obj text line by line, naming the line of a mistake."""
    positions: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    normals: list[tuple[float, float, float]] = []
    rows: list[list[float]] = []
    materials: dict[str, Material] = {}
    groups: list[MeshGroup] = []
    current_material: str | None = None
    group_start = 0

    def close_group():
        nonlocal group_start
        if len(rows) > group_start:
            groups.append(
                MeshGroup(current_material, group_start, len(rows) - group_start)
            )
        group_start = len(rows)

    for line_number, raw in enumerate(text.splitlines(), start=1):
        parts = raw.split("#", 1)[0].split()
        if not parts:
            continue
        keyword, args = parts[0], parts[1:]

        if keyword == "v":
            positions.append(_floats(args, 3, line_number))
        elif keyword == "vt":
            uvs.append(_floats(args, 2, line_number))
        elif keyword == "vn":
            normals.append(_floats(args, 3, line_number))
        elif keyword == "f":
            corners = [
                _resolve_corner(arg, positions, uvs, normals, line_number)
                for arg in args
            ]
            if len(corners) < 3:
                raise ValueError(f"line {line_number}: face needs at least 3 vertices")
            for i in range(1, len(corners) - 1):
                rows.extend(_triangle(corners[0], corners[i], corners[i + 1]))
        elif keyword == "usemtl":
            close_group()
            current_material = args[0] if args else None
        elif keyword == "mtllib" and base_dir is not None:
            for name in args:
                materials.update(_load_mtl(base_dir / name))

    close_group()
    vertices = (
        np.array(rows, dtype=np.float32)
        if rows
        else np.empty((0, FLOATS_PER_VERTEX), dtype=np.float32)
    )
    return ModelData(vertices=vertices, groups=groups, materials=materials)


def _floats(tokens: list[str], count: int, line_number: int) -> tuple[float, ...]:
    """The first `count` tokens as numbers; any after them are ignored."""
    try:
        numbers = tuple(float(token) for token in tokens[:count])
    except ValueError:
        numbers = ()
    if len(numbers) < count:
        raise ValueError(f"line {line_number}: expected {count} numbers, got {tokens}")
    return numbers


def _resolve_corner(token, positions, uvs, normals, line_number):
    """Turn `v`, `v/vt`, `v//vn` or `v/vt/vn` into concrete (position, uv, normal)."""
    fields = token.split("/")

    def pick(values, field_index):
        if field_index >= len(fields) or not fields[field_index]:
            return None
        try:
            index = int(fields[field_index])
        except ValueError:
            raise ValueError(f"line {line_number}: bad corner {token!r}") from None
        index = index - 1 if index > 0 else len(values) + index
        if not 0 <= index < len(values):
            raise ValueError(
                f"line {line_number}: index {fields[field_index]} out of range"
            )
        return values[index]

    if not fields[0]:
        raise ValueError(f"line {line_number}: bad corner {token!r}")
    return pick(positions, 0), pick(uvs, 1), pick(normals, 2)


def _triangle(a, b, c):
    if a[2] and b[2] and c[2]:  # no flat normal to work out, the slow part
        for position, uv, normal in (a, b, c):
            yield [*position, *(uv or (0.0, 0.0)), *normal]
        return
    p0, p1, p2 = (np.array(corner[0], dtype=np.float32) for corner in (a, b, c))
    face_normal = np.cross(p1 - p0, p2 - p0)
    length = np.linalg.norm(face_normal)
    flat = face_normal / length if length else np.array([0, 0, 1], dtype=np.float32)

    for position, uv, normal in (a, b, c):
        yield [*position, *(uv or (0.0, 0.0)), *(normal if normal else flat)]


def _load_mtl(path: Path) -> dict[str, Material]:
    if not path.is_file():
        logger.warning("material library %s not found", path)
        return {}

    materials: dict[str, Material] = {}
    name = None
    color = (1.0, 1.0, 1.0)
    diffuse_map = None

    def save():
        if name is not None:
            materials[name] = Material(name, color, diffuse_map)

    lines = path.read_text(encoding="utf-8").splitlines()
    for line_number, raw in enumerate(lines, start=1):
        parts = raw.split("#", 1)[0].split()
        if not parts:
            continue
        if parts[0] in ("newmtl", "map_Kd") and len(parts) < 2:
            raise ValueError(f"{path.name} line {line_number}: {parts[0]} needs a name")
        if parts[0] == "newmtl":
            save()
            name, color, diffuse_map = parts[1], (1.0, 1.0, 1.0), None
        elif parts[0] == "Kd":
            try:
                color = _floats(parts[1:], 3, line_number)
            except ValueError as error:
                raise ValueError(f"{path.name} {error}") from None
        elif parts[0] == "map_Kd":
            diffuse_map = path.parent / parts[-1]
    save()
    return materials
