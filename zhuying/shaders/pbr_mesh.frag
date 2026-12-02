#version 410 core
uniform sampler2D u_base_color;
uniform sampler2D u_normal_map;
uniform sampler2D u_emissive_map;
uniform sampler2D u_ground;
uniform bool u_has_base_color;
uniform bool u_has_normal_map;
uniform bool u_has_emissive_map;
uniform vec3 u_base_factor;
uniform vec3 u_emissive_factor;
uniform float u_roughness;
uniform vec4 u_clearance;
uniform bool u_allow_cutaway;
uniform bool u_reflect;
uniform float u_water_y;
uniform vec3 u_sun_dir;
uniform vec3 u_sun;
uniform vec3 u_ambient;

in vec3 v_world;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_tangent;
in vec3 v_color;

layout(location = 0) out vec4 g_color;
layout(location = 1) out vec4 g_normal;

void main() {
    if (u_reflect && v_world.y < u_water_y - 0.015) discard;

    // Smooth protagonist sightline dither cutaway for tall Blender buildings/eaves
    if (u_allow_cutaway && u_clearance.w > 0.0 && v_world.z > u_clearance.z + 0.45) {
        float d = length((gl_FragCoord.xy - u_clearance.xy) * vec2(1.0, 0.80)) / u_clearance.w;
        float fade = (1.0 - smoothstep(0.32, 1.12, d)) * 0.91;
        if (fract(dot(floor(gl_FragCoord.xy * 0.52), vec2(0.61803, 0.38197))) < fade) discard;
    }

    vec4 tex = u_has_base_color ? texture(u_base_color, v_uv) : vec4(1.0);
    if (tex.a < 0.45) discard;
    vec3 albedo_srgb = tex.rgb * u_base_factor * v_color;
    vec3 albedo = pow(clamp(albedo_srgb, 0.0, 1.0), vec3(2.0));

    vec3 n = normalize(v_normal);
    if (u_has_normal_map && length(v_tangent.xyz) > 0.01) {
        vec3 t = normalize(v_tangent.xyz - n * dot(n, v_tangent.xyz));
        vec3 b = cross(n, t) * (v_tangent.w < 0.0 ? -1.0 : 1.0);
        vec3 nm = texture(u_normal_map, v_uv).xyz * 2.0 - 1.0;
        n = normalize(mat3(t, b, n) * nm);
    }

    // Shoreline moisture integration from the map ground wetness field
    vec2 gcoord = v_world.xz / vec2(textureSize(u_ground, 0));
    float damp = 0.0;
    if (all(greaterThanEqual(gcoord, vec2(0.0))) && all(lessThanEqual(gcoord, vec2(1.0)))) {
        damp = texture(u_ground, gcoord).b * smoothstep(1.2, 0.0, max(0.0, v_world.y - u_water_y));
    }
    albedo *= 1.0 - 0.24 * damp;

    vec3 emis = u_emissive_factor;
    if (u_has_emissive_map) {
        emis *= pow(texture(u_emissive_map, v_uv).rgb, vec3(2.0));
    }
    float emis_strength = clamp(max(emis.r, max(emis.g, emis.b)), 0.0, 1.0);

    // Match light.frag's exact G-buffer tag contract:
    //   0.00..0.027 = wet stone specular (with g_color.a == 0.25)
    //   0.055       = glazed ceramic / polished bronze specular
    //   0.20..0.50  = full emissive glow (windows, lanterns, candles, sword runes)
    float tag = 0.0;
    float mat_alpha = 0.75;
    if (emis_strength > 0.08) {
        albedo = mix(albedo, max(albedo, emis * 1.45), smoothstep(0.08, 0.35, emis_strength));
        tag = 0.34;
        mat_alpha = 0.90;
    } else if (u_roughness <= 0.48) {
        tag = 0.055;
        mat_alpha = 0.85;
    } else if (n.y > 0.65 && u_roughness <= 0.76) {
        float wet_amt = clamp(damp * 0.95 + (u_allow_cutaway ? 0.0 : 0.14), 0.0, 1.0);
        tag = 0.027 * wet_amt;
        mat_alpha = 0.25;
    }

    if (u_reflect) {
        float ndl = max(0.0, dot(n, normalize(u_sun_dir)));
        albedo = albedo * (u_ambient * 1.15 + u_sun * (0.12 + 0.72 * ndl)) + emis * 1.85;
        mat_alpha = 1.0;
    }

    g_color = vec4(albedo, mat_alpha);
    g_normal = vec4(n * 0.5 + 0.5, tag);
}
