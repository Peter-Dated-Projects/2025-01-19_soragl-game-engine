import moderngl
import pygame
import pytest

from soragl import context


@pytest.mark.parametrize("version", [b"1.1.0", b"2.1 Mesa 25.0", b"3.2.0", None])
def test_an_old_graphics_driver_is_a_clear_error_and_not_a_crash(monkeypatch, version):
    monkeypatch.setattr(context, "glGetString", lambda name: version)
    monkeypatch.setattr(moderngl, "create_context", lambda **_: pytest.fail("crashes"))
    with pytest.raises(pygame.error, match="needs OpenGL 3.3"):
        context.create_gl_context()


@pytest.mark.parametrize(
    "version", [b"3.3.0 NVIDIA 595.1", b"4.1 Metal - 90", b"4.6.0"]
)
def test_a_new_enough_driver_is_used(monkeypatch, version):
    monkeypatch.setattr(context, "glGetString", lambda name: version)
    monkeypatch.setattr(moderngl, "create_context", lambda **needs: needs)
    assert context.create_gl_context() == {"require": 330}
