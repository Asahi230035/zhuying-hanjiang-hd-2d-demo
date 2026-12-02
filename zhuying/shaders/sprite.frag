#version 410 core
uniform sampler2DArray u_atlas;
uniform bool u_people;
uniform sampler2DArray u_relief;
uniform vec4 u_clearance;
uniform float u_water_y;
uniform bool u_reflect;
uniform vec3 u_sun, u_sun_dir;
uniform vec3 u_ambient;
in vec3 world;
in vec2 st;
in vec4 tint;
layout(location = 0) out vec4 g_color;
layout(location = 1) out vec4 g_normal;

float hash(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec2 sharp_pixel_uv(vec2 uv, vec2 texSize) {
    vec2 texel = uv * texSize;
    vec2 seam = floor(texel + 0.5);
    vec2 fw = max(fwidth(texel), vec2(0.0005));
    return (seam + clamp((texel - seam) / fw, -0.5, 0.5)) / texSize;
}

void main() {
    if (u_reflect && world.y < u_water_y - 0.015) discard;
    float layer = floor(st.x);
    vec2 raw_uv = vec2(fract(st.x), st.y);
    vec2 texSize = vec2(textureSize(u_atlas, 0).xy);
    vec2 sample_uv = sharp_pixel_uv(raw_uv, texSize);

    vec4 px = texture(u_atlas, vec3(sample_uv, layer));
    if (px.a < 0.50 || (tint.a < 0.995 && hash(floor(gl_FragCoord.xy * 0.63)) > tint.a)) discard;
    if (u_clearance.w > 0.0 && world.z > u_clearance.z + 0.55) {
        float d = length((gl_FragCoord.xy - u_clearance.xy) * vec2(1.0, 0.67)) / u_clearance.w;
        float cutaway = 1.0 - smoothstep(0.72, 1.12, d);
        if (hash(floor(gl_FragCoord.xy * 0.55)) < cutaway) discard;
    }

    vec3 a = pow(clamp(px.rgb * tint.rgb, 0.0, 1.0), vec3(u_people ? 1.58 : 1.90));
    vec4 detail = texture(u_relief, vec3(raw_uv, layer));
    vec3 relief = detail.rgb * 2.0 - 1.0;
    float flip_x = sign(dFdx(st.x));
    if (flip_x == 0.0) flip_x = 1.0;

    vec3 n;
    if (u_people) {
        // Pure per-pixel normal map on flat HD-2D card: smooth volumetric lighting with zero mesh warp
        n = normalize(vec3(relief.x * flip_x * 0.92, relief.y * 0.85 + 0.28, max(0.35, relief.z)));
        // Subtle directional rim highlight along the pixel silhouette so characters pop in 3D space
        float rim = smoothstep(0.28, 0.82, 1.0 - abs(n.z));
        float key_side = clamp(dot(n, normalize(u_sun_dir)) * 0.5 + 0.5, 0.0, 1.0);
        a += a * rim * key_side * 0.20;
    } else {
        vec3 surface = cross(dFdx(world), dFdy(world));
        surface *= sign(surface.z) / max(0.00001, length(surface));
        n = normalize(vec3(relief.x * flip_x, 0.32 + relief.y, 0.71 * relief.z) + surface * 0.46);
    }

    if (u_reflect) {
        a *= u_ambient + u_sun * mix(0.22, 1.0, max(0.0, dot(n, normalize(u_sun_dir)))) + detail.a * 1.4;
    }
    g_color = vec4(a, 0.96);
    g_normal = vec4(n * 0.5 + 0.5, u_people ? 0.88 : 0.54 + 0.17 * detail.a);
}
