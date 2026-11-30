#version 450 core

layout(location = 0) in vec3 in_position;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 shadow_projection;
} scene;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
} model_data;

void main() {
    gl_Position = scene.shadow_projection * model_data.model * vec4(in_position, 1.0);
}