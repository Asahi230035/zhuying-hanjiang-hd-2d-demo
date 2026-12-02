"""Static 3D geometry authored around the tile map."""
from math import cos, sin, pi, sqrt
import random

import numpy as np

from zhuying.engine.model3d import load_asset, load_model, place_model
from zhuying.world.scenery3d import BOARDS, MASONRY, WEAVE, TIMBER, PAINTED, spar

from zhuying.world.maps import APRON_LENGTH, MOORED_SCALE, ferry_position, MOSS, EARTH, PAVING, WOOD, ROOF, PLASTER, CLIFF, SOLID, ALTAR_SWORDS

WHITE = (1., 1., 1.)
STONE = (.96, 1., 1.03)
DARK_STONE = (.61, .69, .76)
OLD_RED = (.34, .16, .115)
BRONZE = (.49, .39, .22)
GOLD = (.86, .60, .29)
TILE = (.80, .96, .99)
INK = (.155, .24, .235)


def normal(a, b, c):
    u = [b[i]-a[i] for i in range(3)]
    v = [c[i]-a[i] for i in range(3)]
    x, y, z = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
    length = sqrt(x*x+y*y+z*z) or 1.
    return x/length, y/length, z/length


class Mesh:
    def __init__(self):
        self.data = []

    def triangle(self, points, mat, color, n=None, uv=None):
        n = n or normal(*points)
        if uv is None:
            if abs(n[1]) > .4:
                uv = [(p[0]*.49, p[2]*.49) for p in points]
            else:
                uv = [((p[0] if abs(n[2]) > .65 else p[2])*.62, -p[1]*.7) for p in points]
        for p, st in zip(points, uv):
            self.data.extend((*p, *n, *st, *color, float(mat)))

    def quad(self, p, mat=SOLID, color=WHITE, n=None, uv=None):
        for idx in ((0, 1, 2), (0, 2, 3)):
            self.triangle(tuple(p[i] for i in idx), mat, color, n,
                          None if uv is None else tuple(uv[i] for i in idx))

    def box(self, x, y, z, sx, sy, sz, mat, color, angle=0.):
        ca, sa = cos(angle), sin(angle)
        p = [(x+px*ca-pz*sa, y+py, z+px*sa+pz*ca)
             for py in (0, sy) for px, pz in
             ((-sx/2, -sz/2), (-sx/2, sz/2), (sx/2, sz/2), (sx/2, -sz/2))]
        for idx in ((4,5,6,7),(1,0,3,2),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
            self.quad(tuple(p[i] for i in idx), mat, color)

    def prism(self, x, y, z, rx, rz, height, sides, mat, color, top=.88, angle=0):
        ring = [(cos(angle + pi*2*i/sides), sin(angle + pi*2*i/sides)) for i in range(sides)]
        low = [(x+u*rx, y, z+v*rz) for u, v in ring]
        high = [(x+u*rx*top, y+height, z+v*rz*top) for u, v in ring]
        for i in range(sides):
            j = (i+1) % sides
            shade = .88 + .12 * cos(i * 1.1)
            side_color = tuple(c*shade for c in color)
            self.quad((low[i],high[i],high[j],low[j]), mat, side_color)
            self.triangle(((x,y+height,z), high[j], high[i]), mat, color, (0,1,0))

    def link(self, a, b, thickness, mat, color):
        ax, ay, az = a
        bx, by, bz = b
        dx, dz = bx-ax, bz-az
        length = sqrt(dx*dx + dz*dz) or 1.
        sx, sz = dz/length*thickness/2, -dx/length*thickness/2
        p = [(ax-sx,ay,az-sz),(ax+sx,ay,az+sz),(bx+sx,by,bz+sz),(bx-sx,by,bz-sz)]
        self.quad(p, mat, color, (0,1,0))
        self.quad((p[0],p[3],(p[3][0],by-thickness,p[3][2]),(p[0][0],ay-thickness,p[0][2])), mat, color)
        self.quad((p[2],p[1],(p[1][0],ay-thickness,p[1][2]),(p[2][0],by-thickness,p[2][2])), mat, color)


def terrain(mesh, world):
    def bank_vertex(px, pz, y, apron=0.):
        adjoining = [(dx + .5, dz + .5) for dx in (-1, 0) for dz in (-1, 0)
                     if world.cell(px + dx, pz + dz)]
        if len(adjoining) in (1, 2, 3):
            sign = 1 if len(adjoining) == 1 else -1
            bend = .22 + .13 * sin(px * 1.71 + pz * .88)
            return (px + (sign * bend - apron) * sum(i for i, _ in adjoining), y,
                    pz + (sign * bend - apron) * sum(j for _, j in adjoining))
        return px, y, pz
    for (x, z), tile in world.cells.items():
        if (x, z) in world.deck_cells:
            continue
        y = tile.y
        grain = 1. + .105 * sin(x * .27 + z * .72) + .045 * sin(x * 2.81 + z * 5.31)
        color = tuple(c * grain for c in {
            MOSS: (.86, 1.05, .91), EARTH: (1.01, .99, .87),
            PAVING: (.98, 1.04, 1.02), WOOD: (.86, .74, .58), CLIFF: (.83, .90, .91),
        }[tile.kind])
        points = tuple(bank_vertex(px, pz, y) for px, pz in ((x, z), (x, z + 1), (x + 1, z + 1), (x + 1, z)))
        material = CLIFF if world.night and tile.kind == MOSS else tile.kind
        mesh.quad(points, material, color, (0, 1, 0))
        neighbors = ((-1,0),(0,1),(1,0),(0,-1))
        for i, (dx,dz) in enumerate(neighbors):
            other = world.cell(x+dx,z+dz)
            if (x+dx,z+dz) in world.deck_cells:
                other = None
            low = other.y if other else world.bottom_y
            if not other and world.index == 0 and 10 <= x < 13 and 15 <= z < 23:
                t = max(-1,min(1,((z+.5)-19.4)/3.8))
                low = max(low,world.water_y-.32+.64*sqrt(max(0,1-t*t)))
            if y-low < .003:
                continue
            a,b = points[i],points[(i+1)%4]
            if not other and not world.night and y>=world.water_y:
                # Both incident edges share the same toe at each corner, including concave coves.
                corners=((x,z),(x,z+1),(x+1,z+1),(x+1,z))
                soft=tile.kind in (MOSS,EARTH)
                middle_y=y*.52+world.water_y*.48
                outer=1.08 if soft else .31
                middle=[bank_vertex(*corners[j],middle_y,outer*.36) for j in (i,(i+1)%4)]
                feet=[bank_vertex(*corners[j],world.water_y-.29,outer) for j in (i,(i+1)%4)]
                mesh.quad((a,middle[0],middle[1],b),MOSS if soft else PAVING,(.66,.72,.58))
                mesh.quad((middle[0],feet[0],feet[1],middle[1]),CLIFF,(.67,.72,.62))
                continue
            if not other and world.night:
                # Larger faces near the cloud layer taper towards the rock roots.
                lip = max(low, y-.65)
                la,lb = (a[0],lip,a[2]), (b[0],lip,b[2])
                mesh.quad((a,la,lb,b),CLIFF,(.83,.86,.91),(dx,0,dz))
                slant = .85 + .6*sin(x*2.4+z*3.2)
                da = (a[0]-dx*slant, low, a[2]-dz*slant)
                db = (b[0]-dx*slant, low, b[2]-dz*slant)
                mesh.quad((la,da,db,lb),CLIFF,(.57,.65,.76),(dx,.17,dz))
            else:
                mesh.quad((a,(a[0],low,a[2]),(b[0],low,b[2]),b),
                          CLIFF, (.79,.81,.82),(dx,0,dz))


def lantern(mesh, lights, x, y, z, s, cool=False, hanging=False):
    light = (.23, .81, .95) if cool else (1., .51, .17)
    first=len(mesh.data)
    if hanging:
        mesh.box(x,y+s*.46,z,.029,s*.65,.029,SOLID,BRONZE)
    else:
        mesh.prism(x,y,z,s*.25,s*.25,s*.14,6,PAVING,DARK_STONE)
        mesh.prism(x,y+s*.1,z,s*.115,s*.115,s*.68,6,CLIFF,STONE,.72)
        y += .72*s
    if hanging:
        for dy,r,top,h in ((0,.17,1.49,.14),(.14,.253,1.,.23),(.37,.253,.65,.14)):
            mesh.prism(x,y+dy*s,z,r*s,r*s,h*s,12,9,(.98,.53,.20),top)
        for dy in (.09,.21,.34,.45):
            r = .245 if .1<dy<.4 else .207
            mesh.prism(x,y+dy*s,z,r*s,r*s,.018*s,12,SOLID,OLD_RED,1.)
        mesh.box(x,y-.18*s,z,.037*s,.20*s,.037*s,SOLID,OLD_RED)
    else:
        mesh.prism(x,y,z,.28*s,.28*s,.09*s,8,CLIFF,STONE,.90)
        mesh.box(x,y+.09*s,z,.30*s,.37*s,.30*s,9,light)
        for dx in (-.17,0,.17):
            for dz in (-.17,.17):
                mesh.box(x+s*dx,y+.07*s,z+s*dz,s*.038,s*.42,s*.038,WOOD,OLD_RED)
        for dy in (.12,.36):
            mesh.box(x,y+s*dy,z,s*.40,s*.037,s*.39,CLIFF,STONE)
        mesh.prism(x,y+.47*s,z,.37*s,.37*s,.20*s,8,ROOF,STONE,.30)
        mesh.prism(x,y+.66*s,z,.083*s,.083*s,.14*s,8,SOLID,BRONZE,.26)
    if hanging:
        for i in range(first,len(mesh.data),12):
            mesh.data[i+6]=x*.83+z
            mesh.data[i+7]=max(0.,(y+1.11*s-mesh.data[i+1])/s)
            mesh.data[i+11]=13. if mesh.data[i+11]==9 else 12.
    lights.append((x,y+s*.27,z,2.45*s+.7, light, 2.4 if cool else 3.3))


def bridge(mesh, x, y, z, night):
    half = 3.6 if night else 3.8
    for side in (-1,1):
        for i in range(9):
            t = i/8*2-1
            height = .39 + .47*(1-t*t)
            if night:
                px,pz = x+t*half,z+side*1.35
            else:
                px,pz = x+side*1.37,z+t*half
            mesh.box(px,y-.17,pz,.22,height,.22,CLIFF,STONE)
            mesh.prism(px,y+height-.13,pz,.19,.19,.14,6,PAVING,STONE,.65)
            if i:
                mesh.link((px,y+height-.27,pz), prev, .10,PAVING,STONE)
            prev = px,y+height-.27,pz
    if not night:
        # Solid spandrels flank the bridge; its silhouette leaves an open narrow arch below.
        for side in (-1,1):
            for i in range(16):
                t = i/16*2-1
                s = (i+1)/16*2-1
                z0,z1 = z+t*half,z+s*half
                px = x+side*1.44
                a,b = y+.13+.30*(1-t*t), y+.13+.30*(1-s*s)
                low1,low2 = y-.85+sqrt(max(0,1-t*t))*.72, y-.85+sqrt(max(0,1-s*s))*.72
                mesh.quad(((px,a,z0),(px,b,z1),(px,low2,z1),(px,low1,z0)),
                          PAVING, (.79,.87,.84), (side,0,0))


def stone(mesh,x,y,z,s,angle, dark=False):
    color = (.67,.78,.77) if not dark else (.57,.64,.76)
    mesh.prism(x,y-.22*s,z,s*.57,s*.4,s*.54,6,CLIFF,color,.65,angle)
    mesh.prism(x+.25*s,y-.15*s,z+.14*s,s*.42,s*.35,s*.35,5,CLIFF,color,.72,angle+.6)


# Width across the eaves, in map units. The art keeps its own aspect ratio.
STREET_WIDTH = {"house":5.0,"inn":6.1,"ropeshop":4.9,"records":6.1,
                "medicine":3.1,"foodstall":3.15,"paifang":5.35,
                "lakepavilion":5.15,"lookout":4.65,"bellcourt":4.65,"quay":5.8,"moon_entry":2.2,"herbshop":1.62}


def stoneware(mesh, x, y, z, radius, height, glaze):
    # The last two rings turn inside the lip so an open jar has a dark hollow.
    profile = ((.48,0.),(.55,.06),(.91,.24),(1.,.54),(.90,.72),
               (.54,.87),(.52,.94),(.63,.96),(.63,1.),(.46,1.),(.44,.82))
    sides = 14
    def point(i, r, h):
        theta = i*2*pi/sides
        return x+radius*r*cos(theta),y+height*h,z+radius*r*sin(theta)
    for j,((r0,h0),(r1,h1)) in enumerate(zip(profile,profile[1:])):
        tint = tuple(v*(.46 if j==9 else 1.) for v in glaze)
        for i in range(sides):
            mesh.quad((point(i,r0,h0),point(i,r1,h1),point(i+1,r1,h1),point(i+1,r0,h0)),
                      15,tint,uv=((i/sides,h0),(i/sides,h1),((i+1)/sides,h1),((i+1)/sides,h0)))
    for i in range(sides):
        mesh.triangle(((x,y+.81*height,z),point(i+1,.44,.82),point(i,.44,.82)),
                      SOLID,(.12,.10,.075),(0,1,0))


def frontage(mesh,lights,plants,kind,x,y,z,scale,yaw=0.):
    width = STREET_WIDTH[kind]*scale
    depth = width*.47
    has_glb = load_asset(kind) is not None
    if has_glb:
        front = z + depth * .43
        plants.append((kind, x, y, z, scale, yaw))
    elif kind in ("medicine","foodstall"):
        front = z+.48*scale
        dz=front-z
        plants.append((kind,x-dz*sin(yaw),y+.02,z+dz*cos(yaw),scale,yaw))
    else:
        mesh.box(x,y-.19,z,width*.84,.25,depth,CLIFF,(.81,.85,.73),yaw)
        front = z+depth*.43
        dz=front-z
        plants.append((kind,x-dz*sin(yaw),y+.02,z+dz*cos(yaw),scale,yaw))
    if kind in ("inn","house","records","ropeshop","lookout","bellcourt"):
        dx,dz=-width*.21,front-z+.16
        lights.append((x+dx*cos(yaw)-dz*sin(yaw),y+width*.34,z+dx*sin(yaw)+dz*cos(yaw),3.25*scale,(1.,.50,.16),2.8))
    if kind in ("medicine","foodstall"):
        stoneware(mesh,x-width*.30,y,front+.12*scale,.23*scale,.62*scale,(.37,.47,.38))
        stoneware(mesh,x-width*.15,y,front+.16*scale,.17*scale,.41*scale,(.55,.32,.19))
    if kind=="inn" and not has_glb:
        # A side-mounted cloth sign leaves the entrance and walking lane clear.
        bx,bz=x-width*.42,front+.16
        spar(mesh,(bx,y+2.28*scale,bz),(bx-.61*scale,y+2.28*scale,bz),.028,.026,TIMBER)
        for k in range(6):
            v0,v1=k/6,(k+1)/6
            def edge(u,v):
                return (bx-(.08+.45*u)*scale,y+(2.25-v*1.12)*scale,bz+.035*sin(v*5.+u)*scale)
            mesh.quad((edge(1,v1),edge(0,v1),edge(0,v0),edge(1,v0)),35,WHITE,(0,0,1),
                      ((0,1-v1),(1,1-v1),(1,1-v0),(0,1-v0)))
    if kind=="inn":
        lights.append((x+width*.26,y+width*.57,front-.16,2.65*scale,(1.,.52,.21),2.1))


WATER_PLANTS=("lotus","duckweed","pondweed","driftleaves")


def lotus_bed(plants,x,y,z,seed):
    rng=random.Random(seed)
    for j,kind in enumerate(WATER_PLANTS):
        px=x+rng.uniform(-1.1,1.1)
        pz=z+rng.uniform(-.80,.80)
        depth=-.17 if kind=="pondweed" else .028+.003*j
        plants.append((kind,px,y+depth,pz,rng.uniform(1.25,2.35),rng.uniform(-pi,pi)))


def ferry_mesh():
    mesh = Mesh()
    paint=48+PAINTED.index("ferry")
    # Symmetrical cross-sections define a keel, flared gunwales and raised bow.
    def hull(u,side,top):
        beam = .81*(1.-abs(u)**2.7)+.055
        return (u*3.08,.01+.35*top+abs(u)**3*.33,side*beam*(.66+.43*top))
    for j in range(16):
        u,v = j/8-1.,(j+1)/8-1.
        mesh.quad((hull(u,-1,1),hull(u,1,1),hull(v,1,1),hull(v,-1,1)),WOOD,(.91,.77,.53),(0,1,0))
        for side in (-1,1):
            for band in range(3):
                a,b = band/3,(band+1)/3
                mesh.quad((hull(u,side,a),hull(v,side,a),hull(v,side,b),hull(u,side,b)),
                          paint,WHITE,(0,.16,side),((.06+.445*(u+1),.08+a*.16),(.06+.445*(v+1),.08+a*.16),
                                    (.06+.445*(v+1),.08+b*.16),(.06+.445*(u+1),.08+b*.16)))
            mesh.link(hull(u,side,1),hull(v,side,1),.074,WOOD,(.85,.65,.34))
    # Open-ended barrel vault. The passenger and punter stand on the exposed decks.
    def hood(x,angle,radius=.79):
        return (x,.73+sin(angle)*1.16*radius,cos(angle)*radius)
    for j in range(20):
        a,b=pi*j/20,pi*(j+1)/20
        corners=(hood(-1.61,a),hood(.48,a),hood(.48,b),hood(-1.61,b))
        uv_a=.64+.29*sin(a)
        uv_b=.64+.29*sin(b)
        mesh.quad(corners,paint,WHITE,(0,sin(a),cos(a)),((.21,uv_a),(.44,uv_a),(.44,uv_b),(.21,uv_b)))
        for x in (-1.62,-.90,-.24,.49):
            spar(mesh,hood(x,a,.81),hood(x,b,.81),.024,.024,TIMBER)
    for side in (-1,1):
        z=side*.72
        for x in (-1.56,-.52,.49):
            spar(mesh,(x,.34,z),(x,.78,z),.038,.032,TIMBER)
        spar(mesh,(-1.6,.66,z),(.55,.66,z),.039,.039,TIMBER)
        for j in range(16):
            u,v=j/8-1.,(j+1)/8-1.
            spar(mesh,hull(u,side,.68),hull(v,side,.68),.022,.022,WEAVE)
    for x in (-.95,-.18):
        mesh.box(x,.43,0.,.19,.07,1.09,BOARDS,STONE)
    for x in (-.54,2.49):
        mesh.prism(x,.44,.18,.15,.15,.18,12,WEAVE,(.92,.87,.70),1.10)
    for x in (-1.6,.95):
        mesh.box(x,.37,0.,.11,.10,1.55,BOARDS,STONE)
    spar(mesh,(-2.08,.91,.18),(-2.66,.09,.91),.035,.039,TIMBER)
    blade=((-2.62,.12,.83),(-2.55,.12,.91),(-2.85,-.12,1.16),(-2.98,-.12,1.04))
    back=tuple((px,py-.029,pz) for px,py,pz in blade)
    mesh.quad(blade,BOARDS,STONE)
    mesh.quad(back[::-1],BOARDS,STONE)
    for i in range(4):
        j=(i+1)%4
        mesh.quad((blade[i],back[i],back[j],blade[j]),BOARDS,STONE)
    return np.asarray(mesh.data,dtype="f4")


def mooring_bounds(world):
    """Reserve water for the whole hull and oar, including between route samples."""
    berths = [(p.x-3.25*p.size*MOORED_SCALE,p.x+3.25*p.size*MOORED_SCALE,
               p.z-1.04*p.size*MOORED_SCALE,p.z+1.42*p.size*MOORED_SCALE)
              for p in world.props if p.kind=="ferry"]
    if world.index==3:
        points=[ferry_position(i/20) for i in range(21)]
        # Both route coordinates are monotone, so these boxes enclose entire segments.
        berths.extend((x-3.25,xx+3.25,zz-1.04,z+1.42) for (x,z),(xx,zz) in zip(points,points[1:]))
    return berths


def clear_moorings(berths, plants):
    def outside(item):
        kind,x,_,z,size,_=item
        if kind not in (*WATER_PLANTS,"bankrocks","reeds","stone","silverreed"):
            return True
        margin=.38+size*(1.35 if kind=="bankrocks" else .95)
        return all(x<left-margin or x>right+margin or z<near-margin or z>far+margin
                   for left,right,near,far in berths)
    return [item for item in plants if outside(item)]


def indoor_room(mesh, lights, world):
    """Build a warm Song-dynasty timber hall shell around indoor scenes (indices 6, 7)."""
    y0 = .10
    h = 4.2
    x0, x1, z0, z1 = 2.8, 19.2, 2.8, 14.2
    cx = (x0 + x1) * .5
    cz = (z0 + z1) * .5
    w = x1 - x0
    d = z1 - z0
    # North plaster & wainscot wall with glowing wooden lattice windows
    mesh.box(cx, y0, z0, w + .4, .95, .28, WOOD, (.56, .43, .31))
    mesh.box(cx, y0 + .95, z0, w + .4, h - .95, .24, PLASTER, (.82, .77, .66))
    for wx in (6.5, 15.5):
        mesh.box(wx, y0 + 1.55, z0 + .12, 2.2, 1.35, .08, 22, (.94, .82, .56))
        mesh.box(wx, y0 + 1.48, z0 + .15, 2.38, .10, .12, TIMBER, (.58, .44, .30))
        mesh.box(wx, y0 + 2.92, z0 + .15, 2.38, .10, .12, TIMBER, (.58, .44, .30))
    # Side walls (west & east)
    for sx in (x0, x1):
        mesh.box(sx, y0, cz, .28, .95, d, WOOD, (.54, .41, .29))
        mesh.box(sx, y0 + .95, cz, .24, h - .95, d, PLASTER, (.78, .73, .63))
    # South doorway threshold frame (low flank walls so camera sightline stays wide open)
    mesh.box(5.6, y0, z1, 5.4, .55, .26, WOOD, (.48, .37, .26))
    mesh.box(16.4, y0, z1, 5.4, .55, .26, WOOD, (.48, .37, .26))
    mesh.box(11.0, y0, z1, 2.6, .08, .36, PAVING, STONE)
    # Lacquered / timber interior columns and upper crossbeams
    col_mat = 26 if world.index == 7 else TIMBER
    for px in (3.3, 8.2, 13.8, 18.7):
        spar(mesh, (px, y0, z0 + .22), (px, y0 + h, z0 + .22), .14, .13, col_mat, WHITE, 8)
        mesh.prism(px, y0, z0 + .22, .22, .22, .16, 8, MASONRY, STONE)
    spar(mesh, (x0, y0 + h - .25, z0 + .25), (x1, y0 + h - .25, z0 + .25), .15, .15, TIMBER, WHITE, 6)
    # Warm interior overhead candle / lantern pools (6-slot point shadow showcase!)
    if world.index == 6:
        lights.extend([
            (10.8, 2.5, 5.4, 10.5, (1.0, .66, .30), 6.2),
            (6.8, 1.85, 8.4, 8.8, (1.0, .60, .24), 5.4),
            (14.8, 1.85, 8.6, 8.8, (1.0, .60, .24), 5.4),
            (11.0, 2.4, 11.4, 9.2, (.98, .68, .36), 4.6),
        ])
    else:
        lights.extend([
            (11.0, 2.4, 5.2, 7.8, (1.0, .58, .24), 3.5),
            (6.2, 1.8, 5.6, 5.4, (.98, .55, .22), 2.5),
            (16.0, 1.6, 7.8, 5.6, (1.0, .56, .22), 2.6),
            (11.0, 2.2, 11.8, 6.0, (.92, .62, .38), 1.9),
        ])


def build(world):
    mesh, lights, plants = Mesh(), [], []
    if world.index==5:
        from zhuying.world.region import build_region
        plants=build_region(mesh)
        return np.asarray(mesh.data,dtype="f4"),plants,lights
    custom_terrain = load_asset(f"map_{world.index}_terrain", allow_cutaway=False)
    if custom_terrain is None or not custom_terrain.has_geometry:
        terrain(mesh, world)
        if getattr(world, "indoor", False):
            indoor_room(mesh, lights, world)
    elif getattr(world, "indoor", False):
        # Preserve interior candle lights even when Blender supplies custom indoor geometry
        _dummy = Mesh()
        indoor_room(_dummy, lights, world)
    berths=mooring_bounds(world)
    if world.index in (0, 3, 4) and (custom_terrain is None or not custom_terrain.has_geometry):
        for x in range(0,world.width,2):
            for z in range(0,world.depth,2):
                if world.cell(x,z) and world.cell(x+1,z+1):
                    continue
                def riverbed(px,pz):
                    shore = any(world.cell(px+dx,pz+dz) for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)))
                    depth = .30 if shore else 1.65+.42*sin(px*.63+pz*.31)
                    if shore and any(left-2<=px<=right+2 and near-2<=pz<=far+2
                                     for left,right,near,far in berths):
                        depth=max(.82,depth)
                    return (px,world.water_y-depth,pz)
                mesh.quad(tuple(riverbed(px,pz) for px,pz in ((x,z),(x,z+2),(x+2,z+2),(x+2,z))),
                          CLIFF,(.34,.45,.52) if world.night else (.56,.73,.65),(0,1,0))
    # Dress banks outside the walking surface. Keep the navigable channel clear.
    if world.index in (0, 3):
        rng = random.Random(300+world.index)
        for x,z in sorted(world.cells):
            if x%2 or z%2 or world.cell(x,z+1) or rng.random()>.73:
                continue
            size = rng.uniform(.65,1.18)
            plants.append(("bankrocks",x+.63,world.water_y-.07,z+1.30,size,rng.uniform(-.22,.22)))
            if rng.random()<.57:
                lotus_bed(plants,x+.48,world.water_y,z+1.91,x*191+z)
    if world.index==3:
        # A low, continuous far bank carries a second row of roofs behind the old arches.
        def bank_z(x):
            return 2.2+1.25*sin(x*.19)+.48*sin(x*.46)
        for x in range(-12,88,2):
            za,zb=bank_z(x),bank_z(x+2)
            mesh.quad(((x,1.78,za),(x+2,1.78,zb),(x+2,3.3,-13),(x,3.3,-13)),
                      MOSS,(.69,.82,.67),(0,1,0))
            mesh.quad(((x,1.78,za),(x,world.water_y-.24,za+.59),
                       (x+2,world.water_y-.24,zb+.59),(x+2,1.78,zb)),CLIFF,DARK_STONE,(0,.61,.79))
        for j,x in enumerate(range(-7,84,3)):
            z=bank_z(x)-.64-1.18*(j%3)
            plants.append((("camphor","bamboo","willowtree")[j%3],x,2.02,z,3.15+.77*(j%4),0.))
        for j,x in enumerate((2.,12.,18.,55.,64.,73.)):
            plants.append(("inn" if j in (2,4) else "house",x,2.55,-6.4+(j%3)*.72,1.16,0.))
        for x,z in ((12.8,33.5),(20.9,34.9),(34.1,34.6),(41.7,33.5),(62.5,35.4)):
            lotus_bed(plants,x,world.water_y,z,int(30*x+z))
    for i, p in enumerate(world.props):
        x,z,s = p.x,p.z,p.size
        y = world.height(x,z)
        kind = p.kind
        if kind in ("bamboo","ginkgo","grass","shrub","tuft","wall","old_pine","fishrack","reeds","willowtree",
                    "cherry","cherry_young","camphor","silverreed","fernlog","chrysanthemum","aster","tea_bush",
                    "berrywall","petalrock","moon_entry","dye_rack","herbshop","kiln","cargo","portload","gardenbed",
                    "teatable","archives","watchshed","forelantern"):
            py = y + (1.75 if kind == "forelantern" else 0.)
            plants.append((kind,x,py,z,s,p.yaw))
            if kind in ("herbshop","moon_entry","kiln"):
                lantern(mesh,lights,x+.60*s,y+.79*s,z+.38*s,.50*s,hanging=True)
            elif kind == "watchshed":
                lights.append((x + .62 * s, y + 1.45 * s, z + .25 * s, 4.4 * s, (1., .52, .18), 2.8))
            elif kind == "forelantern":
                lights.append((x, py + .45 * s, z, 3.6 * s, (1., .46, .14), 2.35))
            elif kind == "teatable" and not getattr(world, "indoor", False):
                lights.append((x + .30 * s, y + .95 * s, z + .15 * s, 3.4 * s, (1., .56, .22), 2.0))
            if kind in ("cherry","cherry_young") and world.cell(int(x),int(z)).kind==PAVING:
                r=s*.235
                mesh.prism(x,y+.006,z,r,r,.063,12,MASONRY,(.86,.86,.79),1.)
                mesh.prism(x,y+.070,z,r*.89,r*.89,.009,12,MOSS,(.77,.85,.67),1.)
            if kind=="gardenbed":
                plants.append(("chrysanthemum",x,y+.44*s,z+.02*s,.36*s,0.))
        elif kind=="willow":
            plants.append((kind,x,y+1.74,z,s,0.))
        elif kind == "ferry":
            plants.append((kind,x,world.water_y-.09,z,s,0.))
        elif kind in ("records","inn","house","ropeshop"):
            frontage(mesh,lights,plants,kind,x,y,z,s,p.yaw)
        elif kind=="stall":
            frontage(mesh,lights,plants,"medicine" if i%2 else "foodstall",x,y,z,s)
        elif kind=="festoon":
            for dx in (-2.65,2.65):
                mesh.prism(x+dx,y,z,.085,.085,3.56,8,WOOD,OLD_RED,.82)
            for j in range(10):
                def cord(t):
                    return (x-2.65+5.3*t,y+3.54-.54*sin(pi*t),z)
                first=len(mesh.data)
                mesh.link(cord(j/10),cord((j+1)/10),.025,12,BRONZE)
                for k in range(first,len(mesh.data),12):
                    along=max(0.,min(1.,(mesh.data[k]-x+2.65)/5.3))
                    mesh.data[k+6]=x*.83+z
                    mesh.data[k+7]=.40*sin(pi*along)
            for dx in (-1.28,1.28):
                plants.append(("silklights",x+dx,y+1.80,z,1.53,0.))
                lights.append((x+dx,y+2.65,z,4.85,(1.,.44,.14),4.2))
        elif kind == "teahouse":
            if load_asset("teahouse") is not None:
                plants.append(("teahouse", x, y, z, s / 2.85, p.yaw))
            else:
                mesh.box(x,y-.22,z,s*1.19,.32,s*.68,WOOD,(.70,.60,.46))
                plants.append((kind,x,y+.085,z+s*.18,s,0.))
            lights.append((x-s*.43,y+s*.52,z+s*.23,2.9,(1.,.48,.15),2.4))
        elif kind=="quay_shed":
            width=5.75*s
            paint=48+PAINTED.index("silkshed" if x<29 else "crateshed")
            for dx in (-.47,.47):
                for dz in (-.77,.85):
                    mesh.prism(x+dx*width,y,z+dz*s,.092*s,.092*s,2.43*s,8,TIMBER,WHITE)
            # Three bays of suspended canvas: raised seams over the spars, slack cloth between.
            cloth=(.72,.57,.34) if x<29 else (.38,.49,.50)
            def canopy(u,v):
                sag=sin(u*3*pi)**2
                return (x+(u-.5)*width,y+s*(2.69-.41*v-.19*sag*(.48+.52*v)
                                             -.10*sin(v*pi)),z+s*(-1.02+2.06*v))
            for j in range(18):
                a,b=j/18,(j+1)/18
                for k in range(4):
                    v,w=k/4,(k+1)/4
                    mesh.quad((canopy(a,v),canopy(a,w),canopy(b,w),canopy(b,v)),
                              14,cloth,uv=((a*3,v),(a*3,w),(b*3,w),(b*3,v)))
                pa,pb=canopy(a,1.),canopy(b,1.)
                mesh.quad(((pa[0],pa[1]-.19*s,pa[2]),(pb[0],pb[1]-.19*s,pb[2]),pb,pa),
                          14,cloth,(0,0,1),((a*3,.0),(b*3,.0),(b*3,.26),(a*3,.26)))
            for post in range(4):
                rear_x,rear_y,rear_z=canopy(post/3,0.)
                lip_x,lip_y,lip_z=canopy(post/3,1.)
                spar(mesh,(rear_x,rear_y-.15*s,rear_z),(lip_x,lip_y-.15*s,lip_z),
                     .033*s,.026*s,TIMBER)
            # Split the painted inventory across three shelf depths; posts and the
            # awning still occlude the goods and receive independent cast shadows.
            for left,right,depth in ((.02,.42,.55),(.42,.68,-.29),(.68,.98,.34)):
                xa,xb=x+(left-.5)*width,x+(right-.5)*width
                zz=z+depth*s
                mesh.box((xa+xb)*.5,y,zz-.23*s,xb-xa,1.47*s,.44*s,BOARDS,(.55,.49,.40))
                mesh.quad(((xa,y+.03,zz+.02),(xb,y+.03,zz+.02),(xb,y+1.79*s,zz+.02),
                           (xa,y+1.79*s,zz+.02)),paint,WHITE,(0,0,1),
                          ((left,.02),(right,.02),(right,.67),(left,.67)))
            # A low plank displays goods in front of the painted back shelves.
            counter_z=z+1.03*s
            mesh.box(x,y+.31*s,counter_z,3.65*s,.12*s,.57*s,BOARDS,(.88,.81,.66))
            for dx in (-1.52,1.52):
                mesh.box(x+dx*s,y,counter_z,.16*s,.32*s,.40*s,TIMBER,WHITE)
            stock = ((-1.40,-.08,.28,.72,(.45,.55,.46)),
                                    (-.83,.08,.21,.47,(.67,.40,.22)),
                                    (-.14,-.03,.32,.83,(.40,.47,.34)),
                                    (.57,.08,.23,.55,(.53,.33,.23)),
                                    (1.34,-.07,.30,.70,(.37,.49,.47)))
            if x>29:
                stock = ((-.98,-.05,.31,.81,(.50,.29,.18)),(-.48,.11,.16,.39,(.61,.58,.46)))
                for dx,dy in ((.27,0.),(.96,0.),(.61,.37)):
                    mesh.box(x+dx*s,y+(.43+dy)*s,counter_z,.66*s,.37*s,.50*s,BOARDS,(.85,.69,.49))
                    for at in (-.19,.19):
                        mesh.box(x+(dx+at)*s,y+(.43+dy)*s,counter_z+.01*s,.065*s,.38*s,.51*s,
                                 TIMBER,(.58,.49,.34))
            for dx,dz,r,h,glaze in stock:
                stoneware(mesh,x+dx*s,y+.43*s,counter_z+dz*s,r*s,h*s,glaze)
            # Warm side-hanging lamp under the awning: lights half the vendor's face, kettle spout & wet cobbles!
            lamp_x = x - .24 * width if x < 29 else x + .22 * width
            lantern(mesh, lights, lamp_x, y + 1.56 * s, counter_z + .16 * s, .52 * s, hanging=True)
            lights.append((lamp_x, y + 1.62 * s, counter_z + .24 * s, 5.2 * s, (1., .54, .18), 3.45))
        elif kind=="parasol":
            spar(mesh,(x,y,z),(x,y+2.44*s,z),.038*s,.031*s,TIMBER)
            mesh.prism(x,y+.69*s,z,.71*s,.49*s,.11*s,10,BOARDS,WHITE,1.)
            for j in range(14):
                a,b=2*pi*j/14,2*pi*(j+1)/14
                rim=lambda t:(x+cos(t)*1.06*s,y+2.08*s,z+sin(t)*1.06*s)
                uv=((.48,.935),(.48+.46*cos(b),.77+.13*sin(b)),(.48+.46*cos(a),.77+.13*sin(a)))
                mesh.triangle(((x,y+2.48*s,z),rim(b),rim(a)),48+PAINTED.index("oilumbrella"),WHITE,uv=uv)
                spar(mesh,rim(a),(x,y+2.47*s,z),.012*s,.014*s,TIMBER)
            for j in range(3):
                px=x+(j-1)*.23*s
                mesh.prism(px,y+.80*s,z,.095*s,.082*s,.19*s,10,19,(.78,.86,1.),.84)
        elif kind=="quayflower":
            mesh.box(x,y,z,.67*s,.72*s,.67*s,19,STONE)
            plants.append(("quayflower",x,y,z+.24*s,1.28*s,0.))
        elif kind=="gangplank":
            # The fixed apron ends just shy of the boarding gunwale.
            for j in range(7):
                top=(.33 if cos(p.yaw)>0 else .20)*(1.-j/6)+.042*j/6
                mesh.box(x,top-.07,z+cos(p.yaw)*j*APRON_LENGTH/6,.90,.07,.137,BOARDS,WHITE)
        elif kind=="garden_walk":
            for j in range(11):
                px=x+(j-5)*.85
                pz=z+.52*sin(j*.54)
                mesh.prism(px,world.height(px,pz)+.008,pz,.39,.29,.039,7,PAVING,STONE,.98,.18*j)
            for z1,z2 in ((4.2,8.4),(10.5,13.65)):
                for j in range(round((z2-z1)/.72)):
                    zz=z1+j*.72
                    mesh.box(38.,world.height(38.,zz)+.01,zz,.15,.10,.65,PAVING,STONE)
        elif kind=="court_wall":
            mesh.box(x,y-.04,z,s,.26,.34,19,STONE)
            mesh.box(x,y+.22,z,s,.58,.27,21,(.90,.88,.76))
            mesh.box(x,y+.80,z,s+.08,.12,.43,16,(.76,.80,.77))
            for sign in (-1,1):
                mesh.box(x+sign*s*.49,y,z,.27,.98,.42,19,STONE)
        elif kind=="quay_stairs":
            for j in range(18):
                tread_z=26.-(j+.5)*4/18
                height=world.stair_height(tread_z)
                mesh.box(x,.04,tread_z,s,height-.04,4/18+.006,PAVING,(.88,.88,.78))
        elif kind in ("quay_wall","quay_edge"):
            shore=kind=="quay_edge"
            low=world.water_y-.26 if shore else .19
            high=.23 if shore else 1.58
            mesh.box(x,low,z,s,high-low,.38,19,(.88,.93,.82))
            mesh.box(x,high-.04,z,s+.07,.13,.48,PAVING,STONE)
            if not shore:
                for j in range(round(s/1.3)+1):
                    px=x-s/2+j*s/round(s/1.3)
                    mesh.box(px,high+.07,z,.16,.47,.19,19,STONE)
                mesh.box(x,high+.48,z,s,.12,.22,PAVING,STONE)
        elif kind == "ropebridge":
            for k in range(31):
                px = x-5.+k/3.
                ground = world.height(px,z)
                mesh.box(px,ground+.008,z,.295,.085,2.45,WOOD,(.72,.59,.45))
            for side in (-1,1):
                zz = z+side*1.19
                for dx in (-5.,5.):
                    mesh.prism(x+dx,world.height(x+dx,z),zz,.13,.13,1.21,8,WOOD,STONE,.88)
                for k in range(24):
                    def rope(t):
                        return x-5.+t*10.,1.42+t*.50-.51*sin(t*pi),zz
                    mesh.link(rope(k/24),rope((k+1)/24),.055,SOLID,BRONZE)
                    if k%3==0:
                        px,py,pz = rope(k/24)
                        mesh.box(px,world.height(px,z),pz,.046,py-world.height(px,z),.046,WOOD,STONE)
        elif kind == "watchtower":
            frontage(mesh,lights,plants,"lookout",x,y,z,s)
        elif kind == "broken_arch":
            # Individually cut voussoirs; a few missing stones expose the failed spans.
            for k in range(13):
                if k in (1,2) and s<1:
                    continue
                a,b = k*pi/13+.01,(k+1)*pi/13-.01
                def block(radius,t,side):
                    return x+radius*cos(t)*s,.07+radius*sin(t)*.88,z+side*.58
                for side in (-1,1):
                    mesh.quad(tuple(block(r,t,side) for r,t in ((1.40,a),(1.86,a),(1.86,b),(1.40,b))),
                              CLIFF,(.81,.87,.83),(0,0,side))
                for r in (1.40,1.86):
                    mesh.quad(tuple(block(r,t,side) for t,side in ((a,-1),(a,1),(b,1),(b,-1))),
                              CLIFF,(.72,.78,.70))
        elif kind == "ruin_pier":
            for k in range(6):
                mesh.box(x,world.water_y-.25+k*.20,z,1.47-k*.07,.19,1.31-k*.06,
                         CLIFF,(.92,.92,.80),.025*k)
        elif kind in ("dock","landing"):
            # Boards run across the joists. The water end sits on braced piles.
            for k in range(13):
                mesh.box(x,.07,z+(k-6)*.20,2.45,.11,.183,WOOD,(.77,.71,.54))
            for side in (-1,1):
                for dz in (-1.1,.87):
                    px,pz = x+side*1.09,z+dz
                    mesh.prism(px,world.water_y-.44,pz,.115,.115,1.44,8,WOOD,(.62,.52,.38))
                    for j in range(3):
                        mesh.prism(px,.26+j*.055,pz,.124,.124,.032,8,SOLID,BRONZE,1.)
                mesh.link((x+side*1.09,.36,z-1.1),(x+side*1.09,.11,z-.16),.037,SOLID,BRONZE)
                mesh.link((x+side*1.09,.11,z-.16),(x+side*1.09,.36,z+.87),.037,SOLID,BRONZE)
        elif kind=="gate":
            frontage(mesh,lights,plants,"paifang",x,y,z,s,p.yaw)
        elif kind=="temple":
            if load_asset("hall") is not None:
                plants.append(("hall", x, y, z, s, p.yaw))
            else:
                mesh.box(x,y-.20,z,7.7*s,.33*s,4.65*s,PAVING,STONE)
                plants.append(("hall",x,y+.12,z+2.22*s,6.25*s,0.))
            for side in (-1,1):
                lights.append((x+side*2.10*s,y+2.25*s,z+2.34*s,3.8*s,(1.,.49,.17),3.15))
        elif kind=="pavilion":
            frontage(mesh,lights,plants,"lakepavilion",x,y,z,s)
            for side in (-1,1):
                lights.append((x+side*1.20*s,y+1.41*s,z+.88*s,2.15*s,(1.,.47,.13),1.42))
        elif kind in ("lantern","ghost_lamp"):
            asset = load_asset("stone_lantern")
            if asset is not None and asset.has_geometry:
                if asset.pbr_primitives:
                    plants.append(("stone_lantern", x, y, z, 0.86 * s, p.yaw))
                elif len(asset.engine_vertices) > 0:
                    mesh.data.extend(place_model(asset.engine_vertices, x, y, z, scale=0.86 * s, yaw=p.yaw).ravel().tolist())
                glow = (.42, .85, 1.05) if kind == "ghost_lamp" else (1.0, .58, .22)
                lights.append((x, y + 1.38 * s, z, 4.8 * s, glow, 3.1 if kind == "ghost_lamp" else 3.8))
            else:
                lantern(mesh,lights,x,y,z,s,kind=="ghost_lamp")
        elif kind in ("bridge","causeway"):
            if kind == "bridge" and load_asset("bridge") is not None:
                plants.append(("bridge", x, y, z, 1.0, p.yaw))
            else:
                bridge(mesh,x,y,z,kind=="causeway")
                post_asset = load_asset("bridge_post")
                if post_asset is not None and post_asset.has_geometry and kind == "bridge":
                    for bx in (x - 1.95, x + 1.95):
                        for bz in (z - 1.05, z + 1.05):
                            if post_asset.pbr_primitives:
                                plants.append(("bridge_post", bx, y + 0.04, bz, 0.78, 0.0))
                            elif len(post_asset.engine_vertices) > 0:
                                mesh.data.extend(place_model(post_asset.engine_vertices, bx, y + 0.04, bz, scale=0.78).ravel().tolist())
        elif kind == "stone":
            stone(mesh,x,y,z,s,p.yaw,world.night)
        elif kind=="peak":
            if i%3==0:
                plants.append(("ridge",x,-3.65,z-3.,s*.75,0.))
            else:
                plants.append(("crag",x,-3.35,z,s,p.yaw*.12))
        elif kind=="spire":
            plants.append(("crag",x,-3.70,z,s,p.yaw*.12))
        elif kind == "pine":
            plants.append(("old_pine",x,y,z,s,p.yaw))
        elif kind == "stele":
            stele_asset = load_asset("sword_stele")
            if stele_asset is not None and stele_asset.has_geometry:
                if stele_asset.pbr_primitives:
                    plants.append(("sword_stele", x, y, z, 0.68 * s, p.yaw))
                elif len(stele_asset.engine_vertices) > 0:
                    mesh.data.extend(place_model(stele_asset.engine_vertices, x, y, z, scale=0.68 * s, yaw=p.yaw).ravel().tolist())
            else:
                mesh.box(x,y,z,.93*s,.26*s,.55*s,PAVING,STONE)
                mesh.box(x,y+.19*s,z,.66*s,1.08*s,.29*s,CLIFF,(.93,.98,1.03))
                mesh.box(x,y+1.24*s,z,.56*s,.13*s,.26*s,PAVING,STONE)
                mesh.box(x,y+.35*s,z+.15*s,.29*s,.73*s,.017,PLASTER,(.58,.79,.83))
                for j in range(4):
                    mesh.box(x+.02*s,y+(.48+j*.135)*s,z+.168*s,.12*s,.035*s,.018,
                             SOLID,(.22,.35,.36))
            if world.night:
                lantern(mesh,lights,x-.79,y,z+.24,.83,cool=True)
        elif kind == "chest":
            mesh.box(x,y,z,.91*s,.47*s,.69*s,WOOD,WHITE)
            mesh.prism(x,y+s*.41,z,.55*s,.41*s,.17*s,8,WOOD,(.97,.90,.77),.76)
            for dx in (-.27,.27):
                mesh.box(x+dx*s,y,z,.076*s,.49*s,.71*s,SOLID,BRONZE)
            mesh.box(x,y+s*.25,z+.355*s,.16*s,.18*s,.041,SOLID,GOLD)
        elif kind == "bell":
            frontage(mesh,lights,plants,"bellcourt",x,y,z,s)
        elif kind == "incense":
            censer_asset = load_asset("bronze_censer")
            if censer_asset is not None and censer_asset.has_geometry:
                if censer_asset.pbr_primitives:
                    plants.append(("bronze_censer", x, y, z, 0.95 * s, 0.0))
                elif len(censer_asset.engine_vertices) > 0:
                    mesh.data.extend(place_model(censer_asset.engine_vertices, x, y, z, scale=0.95 * s).ravel().tolist())
            else:
                plants.append(("censer",x,y,z,1.51*s,0.))
            lights.append((x,y+.65,z,2.4,(1.,.56,.22),2.1))
        elif kind == "sword":
            blade = (.49,.65,.70) if i%3 else (.59,.73,.74)
            xe = x+cos(p.yaw)*s*.32
            ze = z+sin(p.yaw)*s*.32
            mesh.link((x,y+.01,z),(xe,y+s*.74,ze),.075,SOLID,blade)
            mesh.box(xe,y+s*.65,ze,.31,.057,.057,SOLID,BRONZE,p.yaw)
            mesh.link((xe,y+s*.71,ze),(x+cos(p.yaw)*s*.42,y+s*.90,z+sin(p.yaw)*s*.42),.06,SOLID,INK)
        elif kind == "altar":
            # Project the engraved face as a ground material, preserving the combat overlay.
            mesh.prism(x,y-.10,z,3.53,2.93,.12,48,CLIFF,DARK_STONE)
            for j in range(48):
                a,b=j*pi/24,(j+1)*pi/24
                ring=((0.,0.),(cos(b),sin(b)),(cos(a),sin(a)))
                mesh.triangle(tuple((x+3.47*u,y+.025,z+2.87*v) for u,v in ring),
                              10,WHITE,(0,1,0),tuple((.5+.5*u,.5+.5*v) for u,v in ring))
            for dx,dz,h in ((-4.4,-3.2,1.50),(4.4,-3.15,1.72),(-4.95,2.60,1.22)):
                plants.append(("swordrock",x+dx,world.height(x+dx,z+dz),z+dz,h,0.))
            for dx in (-3.66,3.66):
                lantern(mesh,lights,x+dx,y,z-1.83,.96,True)
                stone(mesh,x+dx*.83,y,z-2.96,.86,dx,True)
            for dx,dz,tip in ALTAR_SWORDS:
                sword_x,sword_z=x+dx,z+dz
                ground = world.height(sword_x,sword_z)
                mesh.link((sword_x,ground,sword_z),
                          (sword_x+.29,ground+tip,sword_z+.21),.11,SOLID,(.56,.66,.66))
                mesh.box(sword_x+.26,ground+tip*.81,sword_z+.17,.53,.07,.082,SOLID,BRONZE,-.31)
    return np.array(mesh.data, dtype="f4"), clear_moorings(berths,plants), lights
