"""Every bundled shader compiles, and a broken one leaves nothing behind."""

from importlib import resources

import moderngl
import pytest

from soragl import state
from soragl.graphics.renderer3d import _program
from soragl.graphics.shader import Shader, ShaderProgram

FOLDER = resources.files("soragl") / "data" / "shaders"
END = "_fragment.glsl"
NAMES = sorted(p.name.removesuffix(END) for p in FOLDER.iterdir() if END in p.name)


@pytest.mark.parametrize("name", NAMES)
def test_bundled_shaders_compile(gl_context, name):
    """Drivers differ in what they let through: Mesa (Linux) is stricter than a Mac."""
    _program(gl_context, name).release()


def test_a_shader_that_does_not_compile_is_not_kept(gl_context, monkeypatch, tmp_path):
    monkeypatch.setattr(state, "gl_context", gl_context)
    monkeypatch.setattr(ShaderProgram, "CACHE", {})
    (tmp_path / "bad.glsl").write_text("not a shader", encoding="utf-8")
    with pytest.raises(moderngl.Error):
        ShaderProgram(Shader.builtin("default_vertex"), Shader(tmp_path / "bad.glsl"))
    assert not ShaderProgram.CACHE  # shutting down releases what's in here
