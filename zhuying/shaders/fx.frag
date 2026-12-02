#version 410 core
uniform sampler2DArray u_vfx;
uniform bool u_focus_only;
uniform float u_time;
in vec2 st;
in vec4 ink;
flat in float style;
out vec4 color;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.55;
    for (int i = 0; i < 3; i++) {
        v += a * vnoise(p);
        p = p * 2.07 + vec2(1.7, 3.1);
        a *= 0.5;
    }
    return v;
}

void main() {
    vec2 p = st * 2.0 - 1.0;
    float b = 1.0;
    vec3 rgb = ink.rgb;

    if (style < 0.5) {
        // Soft glowing ember / orb with hot HDR core
        float l = dot(p, p);
        b = exp(-l * 4.5) * (1.0 - smoothstep(0.62, 1.0, l));
        rgb *= 0.90 + 1.95 * exp(-l * 22.0);
    } else if (style < 1.5) {
        // Crisp directional streak / blade edge
        b = pow(max(0.0, 1.0 - abs(p.y)), 0.65);
        rgb *= 0.92 + 0.85 * pow(max(0.0, 1.0 - abs(p.y)), 3.2);
    } else if (style < 2.5) {
        // Shockwave ring with sharp outer rim
        float r = length(p);
        b = smoothstep(0.46, 0.72, r) * (1.0 - smoothstep(0.74, 0.98, r)) * 0.92;
        rgb *= 1.0 + 0.75 * smoothstep(0.66, 0.82, r) * (1.0 - smoothstep(0.82, 0.95, r));
    } else if (style < 3.5) {
        // Diamond / petal shard
        vec2 a = abs(p);
        b = step(a.y, 0.46 * (1.0 - a.x)) * step(a.x, 0.99);
        rgb *= 0.79 + step(p.y, 0.06) * 0.44;
    } else if (style < 5.5) {
        // Sprite-sheet VFX stamp (style == 5)
        vec4 stamp = texture(u_vfx, vec3(fract(st.x), st.y, floor(st.x)));
        rgb *= stamp.rgb;
        b = stamp.a;
    } else if (style < 6.5) {
        // Style 6: Flowing FBM ink-and-sword-qi HDR ribbon
        float n = fbm(vec2(st.x * 4.5 - u_time * 3.8, st.y * 3.2));
        float across = abs(p.y);
        float core = exp(-across * across * 14.0);
        float flame = smoothstep(0.95, 0.12, across + (n - 0.48) * 0.52);
        float taper = smoothstep(0.0, 0.14, st.x) * smoothstep(1.0, 0.82, st.x);
        b = clamp(flame * taper, 0.0, 1.0);
        rgb = mix(rgb * (0.72 + 0.78 * n), vec3(2.85, 2.95, 3.10) + rgb * 0.6, core * 0.72);
    } else if (style < 7.5) {
        // Style 7: Rotating sword-array rune circle
        float r = length(p);
        float ang = atan(p.y, p.x);
        float outer = smoothstep(0.76, 0.84, r) * (1.0 - smoothstep(0.86, 0.96, r));
        float inner = smoothstep(0.50, 0.56, r) * (1.0 - smoothstep(0.58, 0.64, r));
        float ticks = smoothstep(0.35, 0.85, cos(ang * 8.0 - u_time * 2.4)) * smoothstep(0.56, 0.62, r) * (1.0 - smoothstep(0.78, 0.84, r));
        float wisps = fbm(vec2(ang * 2.5 + u_time * 1.4, r * 5.0)) * smoothstep(0.96, 0.42, r) * 0.32;
        b = clamp(outer * 1.15 + inner * 0.9 + ticks * 0.75 + wisps, 0.0, 1.0);
        rgb *= 1.05 + 1.25 * (outer + inner * 0.8);
    } else if (style < 8.5) {
        // Style 8: Wuxia starburst impact flare
        float r = length(p);
        vec2 a = abs(p);
        float cross1 = exp(-a.y * 12.0) * exp(-a.x * 2.2) + exp(-a.x * 12.0) * exp(-a.y * 2.2);
        vec2 d = abs(vec2(p.x + p.y, p.x - p.y) * 0.7071);
        float cross2 = (exp(-d.y * 14.0) * exp(-d.x * 3.1) + exp(-d.x * 14.0) * exp(-d.y * 3.1)) * 0.65;
        float core = exp(-r * r * 18.0);
        b = clamp((cross1 + cross2 + core * 1.35) * (1.0 - smoothstep(0.72, 1.0, r)), 0.0, 1.0);
        rgb = mix(rgb * 1.35, vec3(3.4, 3.2, 2.8), clamp(core, 0.0, 1.0));
    } else {
        // Style 9: Volumetric ground dust / mist puff
        float r = length(p);
        float n = fbm(st * 3.6 + vec2(u_time * 0.35, -u_time * 0.25));
        b = smoothstep(0.96, 0.22, r + (n - 0.5) * 0.35) * 0.78;
    }

    if (b < 0.008 || (u_focus_only && ink.a * b < 0.21)) discard;
    color = vec4(rgb, ink.a * b);
}
