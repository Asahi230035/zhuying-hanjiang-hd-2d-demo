uniform float u_time,u_wind_strength,u_bell;
uniform vec2 u_wind_dir;
vec3 bend(vec3 p,vec2 st,float mat){
    float gust=sin(dot(p.xz,u_wind_dir)*.35-u_time*1.6);
    if(u_bell!=0. && (mat==54. || mat==28.) && p.y<3.35 && distance(p.xz,vec2(19.5,6.87))<1.33){
        p.xz+=vec2(.026,-.044)*u_bell*clamp((3.35-p.y)/2.45,0.,1.);
    }
    if(mat==14.){
        float freeSpan=pow(sin(3.14159*st.x),2.)*smoothstep(0.,.60,st.y);
        p.y+=freeSpan*(.045*gust+.022*sin(u_time*3.2+st.x*7.))*u_wind_strength;
    }else if(mat==35.){
        float fall=pow(1.-st.y,1.5);
        p.xz+=u_wind_dir*fall*(.11*gust+.060*sin(p.y*3.-u_time*2.8))*u_wind_strength;
    }else if(mat==12. || mat==13.){
        p.xz+=u_wind_dir*st.y*(.085*sin(u_time*1.65+st.x)+.028*gust)*u_wind_strength;
    }
    return p;
}
