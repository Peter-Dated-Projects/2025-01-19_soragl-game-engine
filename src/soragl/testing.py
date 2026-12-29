"""For testing games built on SoraGL: play the real engine loop with nothing on screen."""

import os
import types
from contextlib import contextmanager
from unittest import mock

import moderngl
import pygame

from soragl import context, state

FLAGS = pygame.OPENGL | pygame.DOUBLEBUF | pygame.HIDDEN
CORE_3_3 = {
    pygame.GL_CONTEXT_MAJOR_VERSION: 3,
    pygame.GL_CONTEXT_MINOR_VERSION: 3,
    pygame.GL_CONTEXT_PROFILE_MASK: pygame.GL_CONTEXT_PROFILE_CORE,
}


def _check_opengl() -> None:
    """Try what `soragl.init()` is going to do, so a test can skip instead of failing."""
    if pygame.display.get_driver() in ("offscreen", "dummy"):
        raise pygame.error("no display")  # SDL makes do; moderngl can't
    for name, value in CORE_3_3.items():
        pygame.display.gl_set_attribute(name, value)
    pygame.display.set_mode((1, 1), FLAGS)
    try:
        moderngl.create_context(require=330)
    except Exception as error:  # each platform raises its own
        raise pygame.error(f"no OpenGL 3.3: {error}") from error
    pygame.quit()


@contextmanager
def hidden_window(fps: int = 60, frames: int | None = None):
    """Inside, `soragl.init()` opens a hidden window with a real OpenGL context, and every
    frame of `soragl.run()` takes 1/`fps` s of game time however long it really took, so a
    run repeats exactly. `frames` closes the game after that many.

    Raises `pygame.error` where there's no OpenGL (on Linux, run under `xvfb-run`).
    """
    ticks = 0

    def now() -> float:
        nonlocal ticks
        ticks += 1  # run() reads the clock once before the first frame
        if frames is not None and ticks > frames:
            state.running = False  # the loop finishes this frame, then ends
        return ticks / fps

    open_window = pygame.display.set_mode

    def set_mode(size=(0, 0), flags=0, depth=0, display=0, vsync=0):
        state.config.window_fps = 0  # don't wait between frames
        return open_window(size, flags | pygame.HIDDEN, depth, display)

    pygame.quit()
    # a background app doesn't take the focus from the one you're typing in
    with mock.patch.dict(os.environ, SDL_MAC_BACKGROUND_APP="1"):
        os.environ.pop("SDL_VIDEODRIVER", None)  # the dummy one has no OpenGL
        try:
            pygame.display.init()
            _check_opengl()
            with (
                mock.patch.object(pygame.display, "set_mode", set_mode),
                mock.patch.object(context, "time", types.SimpleNamespace(time=now)),
            ):
                yield
        finally:
            pygame.quit()
            state.reset()
