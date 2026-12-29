"""Keys, mouse and gamepads, from made-up devices."""

from collections import defaultdict
from types import SimpleNamespace

import pygame
import pytest

from soragl.io.input_handler import InputHandler


@pytest.fixture
def devices(monkeypatch):
    """What the player holds. `InputHandler` keeps its state on the class, so each test
    gets a class of its own."""
    held = SimpleNamespace(keys=set(), buttons=[0, 0, 0], mouse=(0, 0))

    class Keys(defaultdict):
        def __len__(self):  # pygame's answer is as long as its highest key code
            return 1 << 31

        def __missing__(self, key):
            return False

    def keys():
        return Keys(None, dict.fromkeys(held.keys, True))

    monkeypatch.setattr(pygame.key, "get_pressed", keys)
    monkeypatch.setattr(pygame.mouse, "get_pressed", lambda: tuple(held.buttons))
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: held.mouse)

    class Handler(InputHandler):
        _text_input_buffer = []
        _action_mappings = {}
        _gamepads = {}
        _gamepad_buttons = {}
        _prev_gamepad_buttons = {}
        _gamepad_axes = {}

    held.input = Handler
    Handler.update()
    return held


def frames(devices, read, *steps):
    """`read()` after each step changes what's held and a frame passes."""
    out = []
    for step in steps:
        step()
        devices.input.update()
        out.append(bool(read()))
    return out


def test_a_key_is_down_for_one_frame_and_held_until_released(devices):
    def press():
        devices.keys.add(pygame.K_SPACE)

    def hold():
        pass

    steps = (press, hold, devices.keys.clear, hold)
    seen = {
        "held": lambda: devices.input.get_keyboard_pressed(pygame.K_SPACE),
        "down": lambda: devices.input.get_key_down(pygame.K_SPACE),
        "up": lambda: devices.input.get_key_up(pygame.K_SPACE),
    }
    assert {name: frames(devices, read, *steps) for name, read in seen.items()} == {
        "held": [True, True, False, False],
        "down": [True, False, False, False],
        "up": [False, False, True, False],
    }


def test_a_mouse_button_is_down_for_one_frame(devices):
    def left(value):
        return lambda: devices.buttons.__setitem__(0, value)

    steps = (left(1), left(1), left(0), left(0))
    down = frames(devices, lambda: devices.input.get_mouse_down(0), *steps)
    up = frames(devices, lambda: devices.input.get_mouse_up(0), *steps)
    assert (down, up) == ([True, False, False, False], [False, False, True, False])


def test_mouse_delta_is_since_the_last_frame(devices):
    devices.mouse = (30, 10)
    devices.input.update()
    devices.mouse = (25, 40)
    devices.input.update()
    assert devices.input.get_mouse_pos() == (25, 40)
    assert devices.input.get_mouse_delta() == (-5, 30)


def test_scroll_and_text_add_up_within_a_frame_and_clear_with_the_next(devices):
    handler = devices.input
    for event in (
        pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1),
        pygame.event.Event(pygame.MOUSEWHEEL, x=1, y=2),
        pygame.event.Event(pygame.TEXTINPUT, text="h"),
        pygame.event.Event(pygame.TEXTINPUT, text="i"),
    ):
        handler.process_event(event)
    assert (handler.get_mouse_scroll(), handler.get_text_input()) == ((1, 3), "hi")
    handler.begin_frame()
    assert (handler.get_mouse_scroll(), handler.get_text_input()) == ((0, 0), "")


def test_an_action_follows_the_key_it_is_bound_to(devices):
    handler = devices.input
    handler.bind_action("jump", pygame.K_SPACE)
    devices.keys.add(pygame.K_SPACE)
    handler.update()
    assert handler.is_action_pressed("jump") and handler.is_action_just_pressed("jump")
    handler.bind_action("jump", pygame.K_j)
    assert not handler.is_action_pressed("jump")
    handler.unbind_action("jump")
    assert handler.get_action_key("jump") is None
    assert not handler.is_action_pressed("jump")  # unbound: off, not an error


def test_a_gamepad_can_be_plugged_in_used_and_pulled_out(devices, monkeypatch):
    pad = SimpleNamespace(pressed=False, stick=0.0)
    pad.init = pad.quit = lambda: None
    pad.get_name = lambda: "pad"
    pad.get_instance_id = lambda: 7
    pad.get_numbuttons = pad.get_numaxes = lambda: 1
    pad.get_button = lambda _: pad.pressed
    pad.get_axis = lambda _: pad.stick
    monkeypatch.setattr(pygame.joystick, "Joystick", lambda _: pad)
    handler = devices.input
    plug = pygame.event.Event(pygame.JOYDEVICEADDED, device_index=0)
    handler.process_event(plug)
    handler.update()
    pad.pressed, pad.stick = True, 0.5
    handler.update()
    assert handler.get_gamepad_button_down(7, 0)
    assert handler._gamepad_axes[7][0] == 0.5
    handler.update()
    assert handler.get_gamepad_button(7, 0)
    assert not handler.get_gamepad_button_down(7, 0)
    handler.process_event(pygame.event.Event(pygame.JOYDEVICEREMOVED, instance_id=7))
    handler.update()
    assert handler.get_gamepad_count() == 0
    assert not handler.get_gamepad_button(7, 0)  # gone: off, not an error
