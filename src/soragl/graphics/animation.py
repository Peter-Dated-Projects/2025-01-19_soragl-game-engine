"""Keyframe animation for recorded scenes, modelled on three.js's animation system.

    three.js                         here
    KeyframeTrack                    Track(times, values, interpolation, easing)
    AnimationClip                    AnimationClip(name, {"arm.rotation": Track, ...})
    AnimationMixer, AnimationAction  Mixer(root).play(clip, at=...) -> Action
    Object3D                         Node(name, position, rotation, scale, mesh, sprite)
    PropertyBinding "arm.rotation"   the same paths: root.draw(mixer.sample(t))

Unlike three.js nothing keeps a clock. `Track.sample(t)` and `Mixer.sample(t)` are pure
functions of time, so a frame renders the same alone, scrubbed or replayed. Nodes are
never changed by sampling either: `draw()` applies the sampled values to a copy of the
pose. `EASINGS` also shape `shot.Key` moves. (`soragl.system.animation` is unrelated:
2D sprite frames for the ECS.)
"""

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

import numpy as np
from pyglm import glm

from soragl.graphics.scene3d import Color, MeshInstance, Scene, Sprite3D, Vec3

Easing = Callable[[float], float]


# ============================================================================= #
# easing
# ============================================================================= #


def _back(x: float) -> float:
    return 2.70158 * x**3 - 1.70158 * x**2


def _elastic(x: float) -> float:
    return -(2 ** (10 * x - 10)) * math.sin((10 * x - 10.75) * math.tau / 3)


def _bounce(x: float) -> float:
    x = 1 - x  # the standard formula bounces at the end ("out"); this is its mirror
    for edge, centre, floor in (
        (1, 0, 0),
        (2, 1.5, 0.75),
        (2.5, 2.25, 0.9375),
        (math.inf, 2.625, 0.984375),
    ):
        if x < edge / 2.75:
            return 1 - (7.5625 * (x - centre / 2.75) ** 2 + floor)


_IN: dict[str, Easing] = {
    "quad": lambda x: x * x,
    "cubic": lambda x: x**3,
    "quart": lambda x: x**4,
    "sine": lambda x: 1 - math.cos(x * math.pi / 2),
    "expo": lambda x: 2 ** (10 * x - 10),
    "back": _back,
    "elastic": _elastic,
    "bounce": _bounce,
}
EASINGS: dict[str, Easing] = {
    "linear": lambda x: x,
    "smooth": lambda x: x * x * (3 - 2 * x),  # smoothstep, what shot.Key always used
    "smoother": lambda x: x**3 * (x * (6 * x - 15) + 10),  # smootherstep: softer starts
}
for _name, _f in _IN.items():
    EASINGS[f"in_{_name}"] = _f
    EASINGS[f"out_{_name}"] = lambda x, f=_f: 1 - f(1 - x)
    EASINGS[f"in_out_{_name}"] = lambda x, f=_f: (
        f(2 * x) / 2 if x < 0.5 else 1 - f(2 - 2 * x) / 2
    )


def ease(curve: str | Easing) -> Easing:
    """An easing curve by name (see `EASINGS`) or as given. Pinned to 0 and 1 at the
    ends, so a move always starts and lands exactly on its keys."""
    f = curve if callable(curve) else EASINGS.get(curve)
    if f is None:
        raise KeyError(f"unknown easing {curve!r}; use one of {', '.join(EASINGS)}")
    return lambda x: 0.0 if x <= 0 else 1.0 if x >= 1 else f(x)


def euler(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> glm.quat:
    """A rotation from Euler angles in degrees, in three.js's default "XYZ" order."""
    rx, ry, rz = (
        glm.angleAxis(glm.radians(a), axis)
        for a, axis in (
            (x, glm.vec3(1, 0, 0)),
            (y, glm.vec3(0, 1, 0)),
            (z, glm.vec3(0, 0, 1)),
        )
    )
    return rx * ry * rz


# ============================================================================= #
# tracks and clips
# ============================================================================= #


def _kind(value) -> str:
    if isinstance(value, glm.quat):
        return "quat"
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return "number"
    if isinstance(
        value, Sequence | np.ndarray | glm.vec2 | glm.vec3 | glm.vec4
    ) and all(isinstance(v, (int, float, np.number)) for v in value):
        return "vector"
    return "discrete"  # bools, strings, textures, sprites: they switch, never blend


def _mix(kind: str, a, b, k: float):
    if kind == "quat":
        return glm.slerp(a, b, k)
    if kind == "discrete":
        return b if k >= 0.5 else a
    return a + (b - a) * k


class Track:
    """Values at times (seconds), like three.js's KeyframeTrack.

    Values are numbers, vectors (tuples, glm vectors), `glm.quat` rotations (always
    slerped), or anything else, which switches at each key (a texture, a pose name).
    `interpolation` is "linear", "smooth" (a curve through every key that eases out of
    the first and into the last) or "discrete" (hold each value until the next key).
    `easing` reshapes time inside each segment: one curve, or one per segment. Repeat a
    time to jump. Before the first key and after the last, the end values hold.
    """

    def __init__(
        self,
        times: Sequence[float],
        values: Sequence[Any],
        interpolation: Literal["linear", "smooth", "discrete"] = "linear",
        easing: str | Easing | Sequence[str | Easing] = "linear",
    ):
        if not times or len(times) != len(values):
            raise ValueError("a track needs as many values as times, and at least one")
        if any(b < a for a, b in zip(times, times[1:])):
            raise ValueError(f"track times must not decrease: {list(times)}")
        if interpolation not in ("linear", "smooth", "discrete"):
            raise ValueError(f"unknown interpolation {interpolation!r}")
        kinds = {_kind(v) for v in values}
        if len(kinds) != 1:
            raise ValueError(f"track values mix {sorted(kinds)}")
        self.kind = kinds.pop()
        self.interpolation = "discrete" if self.kind == "discrete" else interpolation
        if self.kind == "quat" and interpolation == "smooth":
            self.interpolation = "linear"  # three.js slerps rotations too
        self.times = [float(t) for t in times]
        if self.kind == "vector":
            self.values = [np.asarray(v, float) for v in values]
            if len({v.shape for v in self.values}) != 1:
                raise ValueError("track vectors must all have the same length")
        elif self.kind == "quat":
            self.values = [glm.normalize(glm.quat(v)) for v in values]
        else:
            self.values = list(values)
        segments = max(1, len(times) - 1)
        curves = (
            [easing] * segments
            if isinstance(easing, str) or callable(easing)
            else list(easing)
        )
        if len(curves) != segments:
            raise ValueError(f"{len(curves)} easings for {segments} segments")
        self.easings = [ease(c) for c in curves]

    @property
    def duration(self) -> float:
        return self.times[-1]

    def sample(self, t: float):
        times, values = self.times, self.values
        i = bisect_right(times, t)
        if i == 0 or i == len(times):
            return self._out(values[0 if i == 0 else -1])
        a = i - 1
        if self.interpolation == "discrete":
            return self._out(values[a])
        k = self.easings[a]((t - times[a]) / (times[i] - times[a]))
        if self.interpolation == "linear":
            return self._out(_mix(self.kind, values[a], values[i], k))
        # cubic Hermite: Catmull-Rom tangents from the neighbouring keys, flat at the ends
        h = times[i] - times[a]
        m0, m1 = self._tangent(a), self._tangent(i)
        k2, k3 = k * k, k * k * k
        value = (
            (2 * k3 - 3 * k2 + 1) * values[a]
            + (k3 - 2 * k2 + k) * h * m0
            + (-2 * k3 + 3 * k2) * values[i]
            + (k3 - k2) * h * m1
        )
        return self._out(value)

    def _tangent(self, i: int):
        if i == 0 or i == len(self.times) - 1:
            return 0 * self.values[i]
        span = self.times[i + 1] - self.times[i - 1]
        return (
            (self.values[i + 1] - self.values[i - 1]) / span
            if span
            else 0 * self.values[i]
        )

    def _out(self, value):
        if self.kind == "vector":
            return tuple(float(v) for v in value)
        return float(value) if self.kind == "number" else value


@dataclass
class AnimationClip:
    """Named tracks that play together, keyed by "node.property" path."""

    name: str
    tracks: dict[str, Track]
    duration: float | None = None  # None = the last key of any track

    def __post_init__(self):
        if self.duration is None:
            self.duration = max(
                (track.duration for track in self.tracks.values()), default=0.0
            )

    def sample(self, t: float) -> dict[str, Any]:
        return {path: track.sample(t) for path, track in self.tracks.items()}


# ============================================================================= #
# mixer
# ============================================================================= #


@dataclass
class Action:
    """One scheduled play of a clip on the timeline, like three.js's AnimationAction.

    The clip starts at timeline second `start`, `offset` seconds in, at `speed` times
    real time. "once" holds the last pose when it finishes; "repeat" and "pingpong"
    run `repetitions` times (None = forever) and then hold. `weight` fades in over
    `fade_in` seconds from `start`, and out over `fade_out` seconds before `end`.
    """

    clip: AnimationClip
    start: float = 0.0
    speed: float = 1.0
    offset: float = 0.0
    loop: Literal["once", "repeat", "pingpong"] = "once"
    repetitions: int | None = None
    weight: float = 1.0
    fade_in: float = 0.0
    end: float | None = None
    fade_out: float = 0.0

    def __post_init__(self):
        if self.speed <= 0:
            raise ValueError("speed must be positive")
        if self.loop not in ("once", "repeat", "pingpong"):
            raise ValueError(f"unknown loop {self.loop!r}")

    def time(self, t: float) -> float:
        """Clip time at timeline time `t`."""
        length = self.clip.duration
        elapsed = max(0.0, (t - self.start) * self.speed + self.offset)
        if length <= 0:
            return 0.0
        if self.loop == "once":
            return min(elapsed, length)
        if self.repetitions is not None and elapsed >= self.repetitions * length:
            return (
                0.0 if self.loop == "pingpong" and self.repetitions % 2 == 0 else length
            )
        lap, into = divmod(elapsed, length)
        return length - into if self.loop == "pingpong" and lap % 2 else into

    def influence(self, t: float) -> float:
        """Weight at timeline time `t`, after fades: 0 before `start` and from `end`."""
        if t < self.start or (self.end is not None and t >= self.end):
            return 0.0
        w = self.weight
        if self.fade_in > 0:
            w *= min(1.0, (t - self.start) / self.fade_in)
        if self.end is not None and self.fade_out > 0:
            w *= min(1.0, (self.end - t) / self.fade_out)
        return w


class Mixer:
    """Blends every action playing at a time into one value per path.

    With a `root`, a path whose actions weigh less than 1 in total blends toward the
    node's own (rest) value, as in three.js, and an unknown node name is an error.
    Without one, the actions' weights are normalised.
    """

    def __init__(self, root: "Node | None" = None):
        self.root = root
        self.actions: list[Action] = []

    def play(self, clip: AnimationClip, at: float = 0.0, **options) -> Action:
        """Schedule `clip` from timeline second `at`; options are `Action` fields."""
        action = Action(clip, at, **options)
        if self.root is not None:
            for path in clip.tracks:
                self.root.rest(path)
        self.actions.append(action)
        return action

    def crossfade(
        self,
        current: Action,
        clip: AnimationClip,
        at: float,
        duration: float,
        **options,
    ) -> Action:
        """Fade `current` out while `clip` fades in over `duration` seconds from `at`."""
        current.end, current.fade_out = at + duration, duration
        return self.play(clip, at, fade_in=duration, **options)

    def sample(self, t: float) -> dict[str, Any]:
        blended: dict[str, list] = {}
        for action in self.actions:
            w = action.influence(t)
            if w <= 0:
                continue
            clip_time = action.time(t)
            for path, track in action.clip.tracks.items():
                value = track.sample(clip_time)
                if track.kind == "vector":
                    value = np.asarray(value, float)
                entry = blended.get(path)
                if entry is None:
                    blended[path] = [track.kind, value, w]
                else:  # running weighted average, the way three.js's PropertyMixer adds
                    entry[2] += w
                    entry[1] = _mix(track.kind, entry[1], value, w / entry[2])
        out = {}
        for path, (kind, value, total) in blended.items():
            rest = self.root.rest(path) if self.root is not None and total < 1 else None
            if rest is not None:  # None: nothing to blend toward, e.g. an unset colour
                value = _mix(
                    kind,
                    np.asarray(rest, float) if kind == "vector" else rest,
                    value,
                    total,
                )
            out[path] = tuple(float(v) for v in value) if kind == "vector" else value
        return out


# ============================================================================= #
# scene graph
# ============================================================================= #


@dataclass(eq=False)
class Node:
    """A transform with children, like three.js's Object3D.

    A node draws its `mesh` with its world matrix (times the mesh's own `model`) and its
    `sprite` at its world position (the sprite's `position` is a local offset; its size
    follows the node's scale). `color`, when set, replaces the mesh or sprite colour.
    Hidden nodes hide their children. Paths address a property by node name:
    "arm.rotation", "hero.position", "door.visible".
    """

    name: str = ""
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: glm.quat = field(default_factory=glm.quat)  # see `euler`
    scale: Vec3 = (1.0, 1.0, 1.0)
    mesh: MeshInstance | None = None
    sprite: Sprite3D | None = None
    color: Color | None = None
    visible: bool = True
    children: list["Node"] = field(default_factory=list)

    def add(self, *children: "Node") -> "Node":
        self.children.extend(children)
        return self

    def find(self, name: str) -> "Node":
        """The first node called `name` here or below, depth first."""
        stack = [self]
        while stack:
            node = stack.pop()
            if node.name == name:
                return node
            stack.extend(reversed(node.children))
        raise KeyError(f"no node named {name!r} under {self.name or 'the root'!r}")

    def rest(self, path: str):
        """The value at `path` before any animation."""
        name, prop = _split(path)
        return getattr(self.find(name), prop)

    def draw(
        self,
        values: dict[str, Any] | None = None,
        scene: Scene | None = None,
        parent: glm.mat4 | None = None,
    ) -> Scene:
        """A copy of `scene` (default: an empty Scene) with this subtree added, posed
        with `values`. The given scene and its lists are left as they were, so a set's
        shared mesh list can be passed every frame."""
        scene = scene if scene is not None else Scene()
        by_node: dict[str, dict] = defaultdict(dict)
        for path, value in (values or {}).items():
            name, prop = _split(path)
            by_node[name][prop] = value
        out = replace(scene, meshes=list(scene.meshes), sprites=list(scene.sprites))
        self._draw(by_node, out, parent if parent is not None else glm.mat4(1.0))
        return out

    def _draw(self, by_node, scene: Scene, parent: glm.mat4) -> None:
        pose = replace(self, **by_node[self.name]) if self.name in by_node else self
        if not pose.visible:
            return
        world = (
            parent
            * glm.translate(glm.vec3(pose.position))
            * glm.mat4_cast(glm.quat(pose.rotation))
            * glm.scale(glm.vec3(pose.scale))
        )
        if pose.mesh is not None:
            material = (
                pose.mesh.material
                if pose.color is None
                else replace(pose.mesh.material, color=pose.color)
            )
            scene.meshes.append(
                MeshInstance(
                    pose.mesh.mesh,
                    material,
                    world * pose.mesh.model,
                    pose.mesh.cast_shadow,
                )
            )
        if pose.sprite is not None:
            s = pose.sprite
            anchor = world * glm.vec4(*s.position, 1)
            sx, sy = glm.length(glm.vec3(world[0])), glm.length(glm.vec3(world[1]))
            extra = {} if pose.color is None else {"color": pose.color}
            scene.sprites.append(
                replace(
                    s,
                    position=(anchor.x, anchor.y, anchor.z),
                    size=(s.size[0] * sx, s.size[1] * sy),
                    **extra,
                )
            )
        for child in pose.children:
            child._draw(by_node, scene, world)


_PROPS = {f.name for f in fields(Node)} - {"name", "children"}


def _split(path: str) -> tuple[str, str]:
    name, _, prop = path.rpartition(".")
    if prop not in _PROPS:
        raise KeyError(f"{path!r}: animate one of {sorted(_PROPS)} as 'node.property'")
    return name, prop
