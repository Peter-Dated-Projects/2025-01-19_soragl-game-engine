"""The real loop: `soragl.init()`, some frames, `soragl.stop()`, in a hidden window."""

import runpy
from pathlib import Path

import pygame
import pytest

import soragl
from soragl import state
from soragl.config import EngineConfig
from soragl.system import log
from soragl.system.game_state import GameState

EXAMPLES = Path(__file__).parents[2] / "examples"


class Probe(GameState):
    """Notes what each frame looked like to a game."""

    def __init__(self, each=lambda frame: None):
        super().__init__("probe")
        self.each = each
        self.deltas, self.events, self.cleaned = [], [], False

    def update(self):
        self.deltas.append(state.delta_time)
        self.events.append([event.type for event in state.events])
        self.each(len(self.deltas))
        assert state.gl_context.error == "GL_NO_ERROR"

    def __on_clean__(self):
        self.cleaned = True
        super().__on_clean__()


def play(probe, **config):
    soragl.init(EngineConfig(window_width=320, window_height=180, **config))
    state.game_state_manager.add_game_state("probe", probe)
    state.game_state_manager.set_game_state("probe")
    soragl.run()


@pytest.mark.parametrize("mode", ["2d", "3d"])
def test_a_game_boots_plays_and_shuts_down(hidden_window, mode):
    probe = Probe()
    with hidden_window(fps=50, frames=5):
        play(probe, render_mode=mode)
        assert state.gl_context is None  # nothing is left for the next game
        assert not pygame.get_init()
    assert probe.deltas == pytest.approx([1 / 50] * 5)
    assert probe.cleaned


def test_a_game_can_be_played_again_in_the_same_process(hidden_window):
    for _ in range(2):
        probe = Probe(each=lambda frame: frame == 3 and soragl.stop())
        with hidden_window():
            play(probe)
        assert len(probe.deltas) == 3


def test_a_stalled_frame_is_capped(hidden_window):
    probe = Probe()
    with hidden_window(fps=2, frames=3):  # half a second a frame
        play(probe, max_delta_time=0.1)
    assert probe.deltas == [0.1] * 3


def test_events_reach_the_game_the_frame_after_and_only_once(hidden_window):
    def each(frame):
        if frame == 1:
            pygame.event.clear()
            pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=2))
        scrolls.append(state.input_handler.get_mouse_scroll())

    scrolls = []
    probe = Probe(each)
    with hidden_window(frames=3):
        play(probe)
    assert [events.count(pygame.MOUSEWHEEL) for events in probe.events] == [0, 1, 0]
    assert scrolls == [(0, 0), (0, 2), (0, 0)]


def test_closing_the_window_ends_the_game(hidden_window):
    probe = Probe(each=lambda _: pygame.event.post(pygame.event.Event(pygame.QUIT)))
    with hidden_window(frames=10):
        play(probe)
    assert len(probe.deltas) == 2


@pytest.mark.filterwarnings("ignore:Please use Window:DeprecationWarning")
def test_a_3d_game_fills_a_window_that_was_resized(hidden_window):
    def each(frame):
        state.gl_context.screen.use()  # as games do, after drawing elsewhere
        drawn.append((state.gl_context.viewport, soragl.context.window_size()))
        if frame == 1:
            pygame.Window.from_display_module().size = (480, 270)

    drawn = []
    with hidden_window(frames=3):
        play(Probe(each), render_mode="3d")
    assert drawn[0] == ((0, 0, 320, 180), (320, 180))
    assert drawn[-1] == ((0, 0, 480, 270), (480, 270))


def test_a_2d_game_reaches_the_window(hidden_window, monkeypatch):
    def flip():
        shown.append(tuple(state.gl_context.screen.read((160, 90, 1, 1))))
        _ = state.gl_context.error  # a Mac flags that read, though it works

    shown = []
    monkeypatch.setattr(pygame.display, "flip", flip)
    probe = Probe(each=lambda _: state.framebuffer_surface.fill((255, 200, 80)))
    with hidden_window(frames=1):
        play(probe, render_mode="2d")
    assert shown == [(255, 200, 80)]


@pytest.mark.parametrize("name", ["archer_demo", "spatial_audio"])
def test_the_examples_still_run(hidden_window, name, monkeypatch, capsys):
    monkeypatch.chdir(EXAMPLES)  # one of them changes directory; this puts it back
    monkeypatch.setattr(log, "configure", lambda level=0: None)  # it'd outlive the test
    monkeypatch.syspath_prepend(str(EXAMPLES / name))
    with hidden_window(frames=30):
        runpy.run_path(str(EXAMPLES / name / "main.py"), run_name="__main__")
        assert state.gl_context is None
