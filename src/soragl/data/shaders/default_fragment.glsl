#version 330 core

layout(location = 0) out vec4 color;

uniform sampler2D[10] u_textures;

in vec2 f_uv;
in float f_tex;

// GLSL 3.30 only lets a constant pick from an array of samplers
vec4 sample_texture(int i) {
    switch (i) {
        case 1: return texture(u_textures[1], f_uv);
        case 2: return texture(u_textures[2], f_uv);
        case 3: return texture(u_textures[3], f_uv);
        case 4: return texture(u_textures[4], f_uv);
        case 5: return texture(u_textures[5], f_uv);
        case 6: return texture(u_textures[6], f_uv);
        case 7: return texture(u_textures[7], f_uv);
        case 8: return texture(u_textures[8], f_uv);
        case 9: return texture(u_textures[9], f_uv);
    }
    return texture(u_textures[0], f_uv);
}

void main() {
    color = sample_texture(int(f_tex));
    // color = vec4(vec3(f_uv, 0.0), 1.0);
}
