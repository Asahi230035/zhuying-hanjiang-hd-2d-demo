#version 410 core
uniform mat4 u_view;
uniform vec3 u_focus;
uniform float u_time;
out float intensity;
float hash(float x) { return fract(sin(x*91.27+32.3)*4231.75); }
void main(){
    float id = float(gl_VertexID/2);
    float end = float(gl_VertexID%2);
    float t = fract(u_time*(.78+.28*hash(id+4.))+hash(id));
    vec2 seed = vec2(hash(id+21.), hash(id+43.))*22.;
    vec2 xz = mod(seed-u_focus.xz,22.) + u_focus.xz-11.;
    vec3 p = vec3(xz.x+t*.7, .16+(1.-t)*5., xz.y+t*.2);
    p += vec3(-.026,.18,-.008)*end;
    intensity = (.07+.07*hash(id+8.))*smoothstep(0.,.08,t)*(1.-smoothstep(.84,1.,t));
    gl_Position = u_view * vec4(p,1.);
}
