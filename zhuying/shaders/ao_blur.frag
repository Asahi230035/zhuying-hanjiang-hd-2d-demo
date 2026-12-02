#version 410 core
uniform sampler2D u_ao,u_depth,u_normal;
uniform vec2 u_axis;
in vec2 uv;
out float ao;
void main(){
    float d=texture(u_depth,uv).r;
    vec3 n=texture(u_normal,uv).xyz;
    float sum=0.,total=0.;
    for(int i=-2;i<=2;i++){
        vec2 q=uv+float(i)*u_axis/vec2(textureSize(u_ao,0));
        float w=exp(-.38*float(i*i)-3200.*abs(texture(u_depth,q).r-d)
                    -14.*length(texture(u_normal,q).xyz-n));
        sum+=w*texture(u_ao,q).r;total+=w;
    }
    ao=sum/max(.001,total);
}
