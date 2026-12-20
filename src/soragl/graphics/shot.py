"""Cinematic camera moves for recorded scenes: keyframed orbit, track, zoom, roll,
perspective, framing, cuts and shake.

Everything is a pure function of time, so a shot renders the same every time.
"""

import math
from dataclasses import dataclass
from typing import Callable

from pyglm import glm

from soragl.graphics.animation import Easing, ease
from soragl.graphics.camera import Camera3D

Vec3 = tuple[float, float, float]
Point = Vec3 | Callable[[float], Vec3]


@dataclass
class Key:
    """Where the camera looks at time `t`.

    `target` is a point, or a function of time (to track a moving character).
    `yaw` and `pitch` are degrees around and above the target, `height` is the view
    height in world units at the target (smaller = zoomed in). `ease` shapes the move
    *into* this key: "cut" (jump when `t` is reached), or any easing curve from
    `soragl.graphics.animation.EASINGS` ("smooth", "linear", "smoother", ...) or callable.

    Like a three.js camera:
    - `roll` turns the camera about its view axis in degrees, counter-clockwise, so
      the picture tilts clockwise.
    - `fov` None is orthographic. A vertical field of view in degrees is perspective,
      with the camera placed so the target's depth still shows `height` units: keep
      `height` and change `fov` for a dolly zoom. A glide can't switch between the
      two; use a cut.
    - `eye` (a point or a function of time) looks from there at the target instead
      of using `yaw` and `pitch`, like `position` plus `lookAt()`. A perspective key
      puts the camera at the eye and takes its `height` from the distance; an
      orthographic one only takes the direction. A fixed eye and a moving target pan
      like a camera on a tripod.
    - `screen` is where the target sits in the picture, from (-1, -1) at the bottom
      left to (1, 1) at the top right: (0, -0.33) puts it in the lower third.
    """

    t: float
    target: Point
    yaw: float = 45.0
    pitch: float = 35.0
    height: float = 12.0
    ease: str | Easing = "smooth"
    roll: float = 0.0
    fov: float | None = None
    eye: Point | None = None
    screen: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        if self.ease != "cut":
            ease(self.ease)  # fail on a typo when the shot is built, not mid-render
        if self.fov is not None and not 0 < self.fov < 180:
            raise ValueError(f"Key at {self.t}: fov must be between 0 and 180 degrees")
        if len(self.screen) != 2:
            raise ValueError(f"Key at {self.t}: screen is an (x, y) pair")


@dataclass
class Shake:
    """Camera shake starting at `start`, fading out over `duration` seconds.

    `amplitude` is sideways and upward travel in world units, `roll` the turn in
    degrees. At 30 fps a `frequency` of 15 flips direction every frame: an impact kick.
    """

    start: float
    duration: float = 0.4
    amplitude: float = 0.3  # world units
    frequency: float = 25.0
    roll: float = 0.0  # degrees


class Shot:
    def __init__(
        self, keys: list[Key], shakes: list[Shake] | None = None, seed: int = 0
    ):
        if not keys:
            raise ValueError("A shot needs at least one key")
        self.keys = sorted(keys, key=lambda k: k.t)
        for a, b in zip(self.keys, self.keys[1:]):
            if (a.fov is None) != (b.fov is None) and b.ease != "cut":
                raise ValueError(
                    f"Key at {b.t} switches between orthographic and perspective: use ease='cut'"
                )
        self.shakes = shakes or []
        self._phase = [(seed * 7.13 + i * 1.7) % (2 * math.pi) for i in range(5)]

    def _bracket(self, t: float) -> tuple[Key, Key, float]:
        """The keys either side of `t`, and how far the move between them has eased."""
        keys = self.keys
        before = after = keys[0]
        for key in keys:
            if key.t <= t:
                before = after = key
            else:
                after = key
                break
        if after is before or after.ease == "cut":
            return before, after, 0.0
        return before, after, ease(after.ease)((t - before.t) / (after.t - before.t))

    def pose(self, t: float) -> tuple[glm.vec3, float, float, float]:
        """(target, yaw, pitch, height) at time `t`."""
        before, after, k = self._bracket(t)
        a, b = _orbit(before, t), _orbit(after, t)
        yaw_a, yaw_b = a[1], b[1]
        if before.eye is not None or after.eye is not None:
            yaw_b = yaw_a + (yaw_b - yaw_a + 180) % 360 - 180  # turn the short way
        return (
            glm.mix(a[0], b[0], k),
            yaw_a + (yaw_b - yaw_a) * k,
            a[2] + (b[2] - a[2]) * k,
            a[3] + (b[3] - a[3]) * k,
        )

    def framing(self, t: float) -> tuple[float, float | None, tuple[float, float]]:
        """(roll, fov, screen) at time `t`, without shake; fov None is orthographic."""
        before, after, k = self._bracket(t)
        fov = before.fov
        if fov is not None and after.fov is not None:
            fov += (after.fov - fov) * k
        return (
            before.roll + (after.roll - before.roll) * k,
            fov,
            tuple(a + (b - a) * k for a, b in zip(before.screen, after.screen)),
        )

    def _shaking(self, t: float):
        for s in self.shakes:
            age = t - s.start
            if 0 <= age < s.duration:
                yield s, (1 - age / s.duration) ** 2, 2 * math.pi * s.frequency * age

    def shake_offset(self, t: float) -> glm.vec3:
        """Shake along the picture's right (x) and up (y), in world units."""
        offset = glm.vec3(0)
        p = self._phase
        for s, fade, w in self._shaking(t):
            offset += (s.amplitude * fade) * glm.vec3(
                math.sin(w + p[0]) * 0.7 + math.sin(1.9 * w + p[1]) * 0.3,
                math.sin(1.3 * w + p[2]) * 0.7 + math.sin(2.3 * w + p[3]) * 0.3,
                0,
            )
        return offset

    def shake_roll(self, t: float) -> float:
        """Shake about the view axis, in degrees."""
        return sum(
            s.roll * fade * math.sin(w + self._phase[4])
            for s, fade, w in self._shaking(t)
        )

    def apply(self, camera: Camera3D, t: float, distance: float = 60.0) -> None:
        """Point `camera` for time `t`, switching it between orthographic and
        perspective as the keys ask. `distance` only places orthographic cameras."""
        target, yaw, pitch, height = self.pose(t)
        roll, fov, screen = self.framing(t)
        roll += self.shake_roll(t)
        y, p = math.radians(yaw), math.radians(pitch)
        forward = glm.vec3(
            -math.sin(y) * math.cos(p), -math.sin(p), -math.cos(y) * math.cos(p)
        )
        level = glm.vec3(0, 1, 0)
        if roll:
            level = glm.normalize(glm.angleAxis(math.radians(roll), -forward) * level)
        right = glm.normalize(glm.cross(forward, level))
        up = glm.cross(right, forward)
        if fov is None:
            camera.orthogonal = True
            camera.ortho_height = height
        else:
            camera.orthogonal = False
            camera.fov = fov
            distance = height / (2 * math.tan(math.radians(fov) / 2))
        projection = camera.projection
        aspect = projection[1][1] / projection[0][0]
        shake = self.shake_offset(t)
        target = (
            target
            + right * (shake.x - screen[0] * height / 2 * aspect)
            + up * (shake.y - screen[1] * height / 2)
        )
        # a locked camera rebuilds up from its lock; an unlocked one keeps the last
        # frame's, which would roll the picture whenever the shot turns
        if camera.orientation_lock:
            camera.orientation_lock_vec = level
        camera.forward = forward
        if not camera.orientation_lock:
            camera.up = level
        camera.position = target - forward * distance


def _point(value: Point, t: float) -> glm.vec3:
    return glm.vec3(value(t) if callable(value) else value)


def _orbit(key: Key, t: float) -> tuple[glm.vec3, float, float, float]:
    """A key's (target, yaw, pitch, height) at time `t`, resolving `eye`."""
    target = _point(key.target, t)
    if key.eye is None:
        return target, key.yaw, key.pitch, key.height
    away = _point(key.eye, t) - target
    d = glm.length(away)
    if d < 1e-9:
        raise ValueError(f"Key at {key.t}: the eye is on the target")
    yaw = math.degrees(math.atan2(away.x, away.z))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, away.y / d))))
    if key.fov is None:
        return target, yaw, pitch, key.height
    return target, yaw, pitch, 2 * d * math.tan(math.radians(key.fov) / 2)
