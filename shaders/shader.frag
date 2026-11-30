#version 450 core

layout(location = 0) in vec3 in_frag_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_vertex_color;
layout(location = 3) in vec2 in_uv;
layout(location = 4) in vec4 in_shadow_pos;

layout(location = 0) out vec4 out_color;

struct PointLight {
    vec4 position;
    vec4 color;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    vec4 angles;
};

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 shadow_projection;
    vec3 camera_position;
    float padding0;
    vec3 directional_light_direction;
    float padding1;
    vec3 directional_light_color;
    float padding2;
    vec3 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    uint shadow_source_type;
} scene;

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
    mat4 model;
    vec3 albedo;
    float padding0;
    vec3 specular;
    float alpha;
    uint is_unlit;
    uint use_vertex_color;
} model_data;

layout(set = 1, binding = 1) uniform sampler2D albedo_map;
layout(set = 1, binding = 2) uniform sampler2D specular_map;
layout(set = 1, binding = 3) uniform sampler2D emissive_map;
layout(set = 0, binding = 3) uniform sampler2DShadow shadow_map;

layout(push_constant) uniform PushConstants {
    uint sampling_mode;
    float time;
} pc;

vec3 calcBlinnPhong(vec3 light_dir, vec3 light_color, vec3 normal, vec3 view_dir, vec3 current_albedo, vec3 spec_strength) {
    float diff = max(dot(normal, light_dir), 0.0);
    vec3 diffuse = diff * current_albedo * light_color;
    vec3 halfway_dir = normalize(light_dir + view_dir);
    float spec = pow(max(dot(normal, halfway_dir), 0.0), model_data.alpha);
    vec3 specular = spec * spec_strength * light_color;
    return diffuse + specular;
}

vec2 getDistortedUV(vec2 uv) {
    if (pc.sampling_mode == 1u) {
        return uv + vec2(sin(uv.y * 10.0 + pc.time * 3.0) * 0.06, 
                         cos(uv.x * 10.0 + pc.time * 3.0) * 0.06);
    } 
    else if (pc.sampling_mode == 3u) {
        vec2 rel = uv - vec2(0.5);
        float r = length(rel);
        float angle = atan(rel.y, rel.x) + sin(r * 8.0 - pc.time * 2.5) * 1.2;
        return vec2(0.5) + vec2(cos(angle), sin(angle)) * r;
    }
    return uv;
}

float calculateShadow(vec4 shadow_coord) {
    vec3 proj_coords = shadow_coord.xyz / shadow_coord.w;

    proj_coords.xy = proj_coords.xy * 0.5 + 0.5;

    if (shadow_coord.w <= 0.0 || proj_coords.z > 1.0 || proj_coords.z < 0.0 || 
        proj_coords.x < 0.0 || proj_coords.x > 1.0 || 
        proj_coords.y < 0.0 || proj_coords.y > 1.0) {
        return 1.0;
    }

    float shadow = 0.0;
    vec2 texel_size = 1.0 / textureSize(shadow_map, 0);
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            shadow += texture(shadow_map, vec3(proj_coords.xy + vec2(x, y) * texel_size, proj_coords.z));
        }
    }
    return shadow / 9.0;
}

void main() {
    if (model_data.is_unlit == 1u) {
        vec3 col = (model_data.use_vertex_color == 1u) ? in_vertex_color : model_data.albedo;
        out_color = vec4(col, 1.0);
        return;
    }

    vec2 uv = getDistortedUV(in_uv);

    vec4 texel;
    vec3 emissive_color;

    if (pc.sampling_mode == 1u) {
        float r = texture(albedo_map, uv + vec2(0.008, 0.0)).r;
        float g = texture(albedo_map, uv).g;
        float b = texture(albedo_map, uv - vec2(0.008, 0.0)).b;
        texel = vec4(r, g, b, 1.0);
        emissive_color = texture(emissive_map, uv).rgb;
    } 
    else if (pc.sampling_mode == 2u) {
        vec4 col = vec4(0.0);
        vec3 emis = vec3(0.0);
        float blur_size = 0.025 + 0.01 * sin(pc.time * 3.0);
        for (int x = -2; x <= 2; ++x) {
            for (int y = -2; y <= 2; ++y) {
                vec2 sample_uv = uv + vec2(x, y) * blur_size;
                col += texture(albedo_map, sample_uv);
                emis += texture(emissive_map, sample_uv).rgb;
            }
        }
        texel = col / 25.0;
        emissive_color = emis / 25.0;
    } 
    else {
        texel = texture(albedo_map, uv);
        emissive_color = texture(emissive_map, uv).rgb;
    }

    vec3 base_albedo = texel.rgb * ((model_data.use_vertex_color == 1u) ? in_vertex_color : model_data.albedo);
    vec3 spec_sample = texture(specular_map, uv).rgb;
    vec3 spec_intensity = model_data.specular * (spec_sample.r > 0.0 ? spec_sample : vec3(1.0));

    vec3 normal = normalize(in_normal);
    vec3 view_dir = normalize(scene.camera_position - in_frag_pos);
    vec3 result = scene.ambient_light * base_albedo;
    float shadow_factor = calculateShadow(in_shadow_pos);
   float dir_shadow = (scene.shadow_source_type == 0u) ? shadow_factor : 1.0;
    vec3 dir_light_dir = normalize(-scene.directional_light_direction);
    result += dir_shadow * calcBlinnPhong(dir_light_dir, scene.directional_light_color, normal, view_dir, base_albedo, spec_intensity);

    for (uint i = 0u; i < scene.point_light_count; ++i) {
        vec3 light_vec = point_lights[i].position.xyz - in_frag_pos;
        float dist = length(light_vec);
        vec3 light_dir = normalize(light_vec);
        float attenuation = 1.0 / max(dist * dist, 0.0001);
        vec3 light_color = point_lights[i].color.rgb * attenuation;
        result += calcBlinnPhong(light_dir, light_color, normal, view_dir, base_albedo, spec_intensity);
    }

    for (uint i = 0u; i < scene.spot_light_count; ++i) {
        vec3 light_vec = spot_lights[i].position.xyz - in_frag_pos;
        float dist = length(light_vec);
        vec3 light_dir = normalize(light_vec);
        float attenuation = 1.0 / max(dist * dist, 0.0001);
        float theta = dot(light_dir, normalize(-spot_lights[i].direction.xyz));
        float cos_inner = spot_lights[i].angles.x;
        float cos_outer = spot_lights[i].angles.y;
        float spot_factor = clamp((theta - cos_outer) / max(cos_inner - cos_outer, 0.0001), 0.0, 1.0);
        vec3 light_color = spot_lights[i].color.rgb * attenuation * spot_factor;

        float spot_shadow = (scene.shadow_source_type == 1u && i == 0u) ? shadow_factor : 1.0;
        result += spot_shadow * calcBlinnPhong(light_dir, light_color, normal, view_dir, base_albedo, spec_intensity);
    }

    result += emissive_color;
    out_color = vec4(result, 1.0);
}