"""Pygame Chinese typography and mouse targets, composited after scene postprocessing."""
from functools import lru_cache
from math import hypot, sin
from pathlib import Path

import pygame as pg

from zhuying.gameplay.battle import SKILLS, SKILL_BY_KEY, MAX_QI, XINFA_BY_KEY
from zhuying.gameplay.save import has_save, save_summary
from zhuying.paths import ASSETS
from zhuying.world.region import ROAD_EVENTS, SITES
from zhuying.world.maps import ALL_WORLDS, WORLDS, REGION_ORDER, PAVING, EARTH

W,H = 1280,720
INK = (14,24,26)
CREAM = (241,232,207)
DUST = (183,190,175)
GOLD = (233,192,116)
EMBER = (234,151,107)
JADE = (147,217,194)
PALE = (220,213,182)
HAIRLINE = (137,134,104)
RED = (222,104,77)
COLORS = {"gold":GOLD,"red":EMBER,"jade":JADE}


def font_path(serif):
    local = ASSETS/"fonts"/("Book.otf" if serif else "Text.otf")
    mac = Path("/System/Library/Fonts/Supplemental/Songti.ttc" if serif else
               "/System/Library/Fonts/STHeiti Medium.ttc")
    windows = Path("C:/Windows/Fonts/simsun.ttc" if serif else "C:/Windows/Fonts/msyh.ttc")
    return next((str(p) for p in (local,mac,windows) if p.exists()),None)


@lru_cache(maxsize=50)
def font(size, book=False):
    return pg.font.Font(font_path(book),size)


@lru_cache(maxsize=640)
def glyph(label, size, color, book):
    return font(size,book).render(label,True,color)


def txt(dst,label,x,y,size=20,color=CREAM,book=False,align="left",shadow=False):
    im = glyph(str(label),size,color,book)
    rect = im.get_rect()
    if align=="center":
        rect.midtop = (round(x),round(y))
    elif align=="right":
        rect.topright = (round(x),round(y))
    else:
        rect.topleft = (round(x),round(y))
    if shadow:
        shadow_img = glyph(str(label),size,(12,18,21),book)
        dst.blit(shadow_img, rect.move(1,2))
    dst.blit(im,rect)
    return rect


def wrap_text(text, width, size=14, book=True):
    """Wrap Chinese/mixed text into balanced lines guaranteed <= width px without orphan punctuation."""
    f = font(size, book)
    if f.size(text)[0] <= width:
        return [text]
    punct = set("，。！？；：、……·")
    out, buf = [], ""
    for ch in text:
        if buf and f.size(buf + ch)[0] > width:
            if ch in punct and len(buf) > 1:
                out.append(buf[:-1])
                buf = buf[-1] + ch
                continue
            out.append(buf)
            buf = ch
        else:
            buf += ch
    if buf:
        out.append(buf)
    return out


def lines(dst, text, start, width, size=30, color=CREAM, book=True):
    x, y = start
    for ln in wrap_text(text, width, size, book):
        txt(dst, ln, x, y, size, color, book)
        y += round(size * 1.52)


def diamond(dst,x,y,r,color, width=0):
    pg.draw.polygon(dst,color,((x,y-r),(x+r,y),(x,y+r),(x-r,y)),width)


@lru_cache(maxsize=3)
def material(name):
    return pg.image.load(str(ASSETS/"interface"/f"{name}.png")).convert()


@lru_cache(maxsize=96)
def skin(name,width,height,tone=None):
    src=material(name)
    sw,sh=src.get_size()
    dst=pg.Surface((width,height),pg.SRCALPHA)
    # Preserve the metal fittings and the paper mounting; stretch the quiet inner field.
    sx=(0,round(sw*.055),round(sw*.942),sw)
    sy=(0,round(sh*.12),round(sh*.88),sh)
    mx=min(width//4,24 if name=="paper" else 13)
    my=min(height//4,18 if name=="paper" else 10)
    dx=(0,mx,width-mx,width)
    dy=(0,my,height-my,height)
    for j in range(3):
        for i in range(3):
            bounds=pg.Rect(sx[i],sy[j],sx[i+1]-sx[i],sy[j+1]-sy[j])
            size=dx[i+1]-dx[i],dy[j+1]-dy[j]
            dst.blit(pg.transform.smoothscale(src.subsurface(bounds),size),(dx[i],dy[j]))
    if tone:
        color=tuple(max(0,min(40,int((v-base)*.60))) for v,base in zip(tone[:3],(14,24,26)))
        dst.fill((*color,0),special_flags=pg.BLEND_RGBA_ADD)
        dst.set_alpha(tone[3])
    return dst


def panel(dst,rect,edge=True,fill=(14,25,27,234)):
    r=pg.Rect(rect)
    if edge:
        dst.blit(skin("lacquer",r.w,r.h,fill),r)
    else:
        pg.draw.rect(dst,fill,r)


def line(dst,x,y,w,color=HAIRLINE):
    pg.draw.line(dst,color,(x,y),(x+w,y))


def bar(dst,x,y,w,h,val,col,empty=(49,57,54)):
    pg.draw.rect(dst,empty,(x,y,w,h))
    filled = min(w,max(0,round(w*val)))
    if filled:
        pg.draw.rect(dst,col,(x,y,filled,h))
        pg.draw.line(dst,tuple(min(255,c+21) for c in col),(x,y),(x+filled-1,y))
    pg.draw.rect(dst,(13,23,24),(x-1,y-1,w+2,h+2),width=1)


def gradient(direction):
    image = pg.Surface((W,H),pg.SRCALPHA)
    if direction=="left":
        for x in range(665):
            alpha = round(210 * (1-x/665)**1.33)
            pg.draw.line(image,(11,20,21,alpha),(x,0),(x,H))
    else:
        for y in range(362,H):
            alpha = round(187*((y-362)/(H-362))**1.75)
            pg.draw.line(image,(11,20,21,alpha),(0,y),(W,y))
    return image


class UI:
    def __init__(self):
        self.surface = pg.Surface((W,H),pg.SRCALPHA)
        self.left = gradient("left")
        self.bottom = gradient("low")
        self.scrim = pg.Surface((W,H),pg.SRCALPHA)
        self.scrim.fill((10,18,20,173))
        self.targets = []
        self.hover = (-1,-1)
        self.maps = {w.index: self.minimap(w) for w in ALL_WORLDS.values()}
        sheet=pg.image.load(str(ASSETS/"interface"/"skills.png")).convert_alpha()
        extra=pg.image.load(str(ASSETS/"interface"/"skills_extra.png")).convert_alpha()
        self.skill_cutin=pg.image.load(str(ASSETS/"interface"/"cutin.png")).convert()
        self.ability_icons={}
        for i, skill in enumerate(SKILLS):
            if i < 8:
                src=sheet.subsurface(pg.Rect((i%4)*80,(i//4)*80,80,80))
            else:
                src=extra.subsurface(pg.Rect((i-8)*80,0,80,80))
            icon=pg.transform.smoothscale(src,(44,44))
            muted=icon.copy()
            muted.fill((141,145,140,255),special_flags=pg.BLEND_RGBA_MULT)
            self.ability_icons[skill.key]=(icon,muted)
        self.xinfa_icons={}
        for key, xf in XINFA_BY_KEY.items():
            src=extra.subsurface(pg.Rect(xf.icon_index*80,0,80,80))
            self.xinfa_icons[key]=pg.transform.smoothscale(src,(22,22))

    @staticmethod
    def minimap(world):
        unit=8
        out=pg.Surface((world.width*unit,world.depth*unit))
        out.fill((86,126,123) if not world.night else (79,94,105))
        for (x,z),tile in world.cells.items():
            if not tile.walk:
                color=(153,156,132)
            elif tile.kind==PAVING:
                color=(197,182,145)
            elif tile.kind==EARTH:
                color=(185,164,124)
            else:
                color=(149,162,128)
            r=pg.Rect(x*unit,z*unit,unit,unit)
            pg.draw.rect(out,color,r)
            if not world.cell(x,z+1):
                pg.draw.line(out,(87,99,83),r.bottomleft,r.bottomright,2)
        for p in world.props:
            x,z=round(p.x*unit),round(p.z*unit)
            dims={"house":(4.4,2.4),"inn":(5.2,3.),"records":(5.4,3.),"temple":(7.2,4.2),
                  "pavilion":(3.5,2.8),"gate":(4.,1.3),"bell":(3.9,3.2),"ropeshop":(4.3,2.4),
                  "teahouse":(1.4,.8),"watchtower":(3.,2.5),"stall":(2.6,1.2),"quay_shed":(5.6,2.),"herbshop":(1.7,1.),"kiln":(1.6,.8),
                  "moon_entry":(2.2,.55)}
            if p.kind in dims:
                w,h=dims[p.kind]
                if abs(sin(p.yaw))>.7:w,h=h,w
                r=pg.Rect(0,0,round(w*p.size*unit),round(h*p.size*unit))
                r.center=(x,z)
                pg.draw.rect(out,(111,88,65),r)
                inside=r.inflate(-2,-2)
                pg.draw.rect(out,(140,115,83),inside)
                pg.draw.line(out,(215,192,147),r.midleft,r.midright,1)
            elif p.kind in ("quay_wall","court_wall"):
                pg.draw.line(out,(92,87,70),(x-round(p.size*unit/2),z),(x+round(p.size*unit/2),z),2)
            elif p.kind in ("teatable","archives","watchshed"):
                r=pg.Rect(0,0,round(1.6*p.size*unit),round(1.1*p.size*unit));r.center=(x,z)
                pg.draw.rect(out,(126,95,62),r)
            elif p.kind.startswith("cherry"):
                pg.draw.circle(out,(178,127,126),(x,z),max(4,round(p.size*1.2)))
            elif p.kind in ("ginkgo","old_pine","pine","bamboo"):
                pg.draw.circle(out,(106,132,103),(x,z),max(2,round(p.size*.73)))
            elif p.kind in ("bridge","ropebridge","causeway","landing","dock"):
                w,h=(2.6,7.6) if p.kind=="bridge" else (9.,2.2) if p.kind in ("ropebridge","causeway") else (2.,2.6)
                r=pg.Rect(0,0,round(w*unit),round(h*unit));r.center=x,z
                pg.draw.rect(out,(133,102,70),r)
        return out

    @staticmethod
    @lru_cache(maxsize=12)
    def portrait(name,height,flip):
        base = pg.image.load(str(ASSETS/"portraits"/f"{name}.png")).convert_alpha()
        ratio = height/base.get_height()
        image = pg.transform.smoothscale(base,(round(base.get_width()*ratio),height))
        if flip:
            image = pg.transform.flip(image,True,False)
        return image

    def click(self, pos):
        for rect, action in reversed(self.targets):
            if rect.collidepoint(pos):
                return action
        return None

    def button(self, rect,label,action, *, primary=False, disabled=False, size=21, active=False):
        r = pg.Rect(rect)
        hot = r.collidepoint(self.hover) and not disabled
        if action:
            self.targets.append((r, action))
        if primary or active:
            fill = (77,70,45,245) if not hot else (101,88,52,248)
            ink = CREAM
        else:
            fill = (28,45,44,241) if hot else (16,29,31,225)
            ink = DUST if not disabled else (122,139,132)
        panel(self.surface,r,True,fill)
        text_y = r.centery - font(size,True).get_height()//2
        txt(self.surface,label,r.centerx,text_y,size,ink,True,"center")

    def options(self, game):
        if game.state not in ("title","ending") and not game.paused:
            return
        for r,label,action in [((904,23,115,37),"画质 流畅" if game.fast_quality else "画质 高","quality"),
                               ((1029,23,106,37),"音乐 关" if game.audio.muted else "音乐 开","mute"),
                               ((1146,23,106,37),"动效 低" if game.reduced else "动效 全","motion")]:
            self.button(r,label,action,size=15)

    def title(self,game):
        out = self.surface
        out.blit(self.left,(0,0))
        out.blit(self.bottom,(0,0))
        pg.draw.line(out,(156,150,104,160),(77,122),(77,523))
        diamond(out,77,122,4,GOLD)
        diamond(out,77,523,4,GOLD)
        txt(out,"Z H U Y I N G  ·  H A N J I A N G",108,154,14,GOLD)
        title_rect = txt(out,"竹影寒江录",100,178,86,CREAM,True,shadow=True)
        seal = pg.Rect(title_rect.right+14,202,32,33)
        pg.draw.rect(out,(158,67,47,245),seal)
        pg.draw.rect(out,(232,147,110,230),seal.inflate(-5,-5),1)
        txt(out,"剑",seal.centerx,seal.y+2,20,(246,210,178),True,"center")
        txt(out,"竹影摇寒江，晚钟未曾息。",111,316,25,PALE,True,shadow=True)
        if has_save():
            self.button((109,386,230,52),"继续江湖", "resume_save",primary=True,size=24)
            info = save_summary()
            if info:
                txt(out,info,355,402,15,JADE,shadow=True)
            self.button((109,450,230,46),"重新开始", "start",size=20)
            self.button((109,508,121,39),"离开", "quit",size=18)
        else:
            self.button((109,414,230,55),"开始游戏", "start",primary=True,size=25)
            self.button((109,482,121,39),"离开", "quit",size=18)
        txt(out,"Enter 开始  ·  WASD 移动  ·  E 互动  ·  F3 管线观测  ·  F11 全屏",
            109,651,16,DUST,shadow=True)
        self.options(game)

    @staticmethod
    @lru_cache(maxsize=1)
    def hero_badge():
        art=pg.image.load(str(ASSETS/"portraits"/"hero.png")).convert_alpha()
        w,h=art.get_size()
        face=art.subsurface(pg.Rect(round(w*.25),round(h*.015),round(w*.49),round(h*.48)))
        badge=pg.Surface((71,79),pg.SRCALPHA)
        badge.fill((56,51,39,255))
        badge.blit(pg.transform.smoothscale(face,badge.get_size()),(0,0))
        mask=pg.Surface(badge.get_size(),pg.SRCALPHA)
        pts=((9,0),(61,0),(70,9),(70,65),(51,78),(10,78),(0,68),(0,10))
        pg.draw.polygon(mask,(255,255,255,255),pts)
        badge.blit(mask,(0,0),special_flags=pg.BLEND_RGBA_MULT)
        pg.draw.polygon(badge,GOLD,pts,1)
        return badge

    def player(self,game):
        out = self.surface
        s = game.supplies
        panel(out,(31,27,247,83),fill=(15,25,26,218))
        out.blit(self.hero_badge(),(24,22))
        txt(out,"萧砚",104,28,21,CREAM,True)
        txt(out,f"药 {s.heals}   丹 {s.pills}",265,34,12,DUST,align="right")
        for y,name,value,maximum,color in ((60,"气血",s.hp,300,(191,96,67)),
                                            (81,"内力",s.qi,MAX_QI,(97,171,168))):
            txt(out,name,104,y,13,DUST)
            bar(out,137,y+9,91,5,value/maximum,color)
            txt(out,str(value),266,y,13,CREAM,align="right")
        next_y = 113
        if game.battle or s.learned:
            panel(out,(31,next_y,247,29),fill=(15,25,26,215))
            txt(out,"剑意",44,next_y+3,14,DUST)
            bar(out,91,next_y+13,137,4,s.spirit/100,GOLD)
            txt(out,str(s.spirit),266,next_y+3,14,GOLD,align="right")
            next_y += 33
        # Minimal HUD Xinfa quick-switch badge + clue counter
        xf = XINFA_BY_KEY[s.xinfa]
        xrect = pg.Rect(31, next_y, 247, 30)
        hot = xrect.collidepoint(self.hover)
        panel(out, xrect, True, (36, 48, 44, 232) if hot else (15, 25, 26, 212))
        out.blit(self.xinfa_icons[s.xinfa], (37, next_y + 4))
        txt(out, xf.name, 65, next_y + 5, 14, JADE if len(s.xinfa_unlocked) > 1 else CREAM, True)
        right_hint = f"Q 换({len(s.xinfa_unlocked)})" if len(s.xinfa_unlocked) > 1 else (f"证 {len(s.clues)}" if s.clues else "心法")
        txt(out, right_hint, 268, next_y + 6, 12, GOLD if len(s.xinfa_unlocked) > 1 else DUST, align="right")
        self.targets.append((xrect, "xinfa"))

    def exploration(self,game):
        self.player(game)
        out = self.surface
        panel(out,(968,23,286,105))
        txt(out,game.world.name if game.index or game.pos[0]<30 else "栖霞寺",986,28,22,CREAM,True)
        txt(out,game.objective(),986,91,15,PALE)
        img = self.maps[game.index]
        factor=min(88/img.get_width(),49/img.get_height())
        map_x,map_y = 1149,33
        out.blit(pg.transform.scale(img,(round(img.get_width()*factor),round(img.get_height()*factor))),(map_x,map_y))
        _,target,_ = game.world.events[game.story_target()]
        diamond(out,map_x+round((8*target[0]+4)*factor),map_y+round((8*target[1]+4)*factor),3,GOLD)
        pg.draw.circle(out,CREAM,(map_x+round(game.pos[0]*8*factor),map_y+round(game.pos[1]*8*factor)),3)
        self.targets.append((pg.Rect(968,23,286,105),"map"))
        dx,dz = target[0]+.5-game.pos[0],target[1]+.5-game.pos[1]
        directions = ("东" if dx>.65 else "西" if dx<-.65 else "") + ("南" if dz>.75 else "北" if dz<-.75 else "")
        if directions:
            txt(out,f"向{directions} · {round(hypot(dx,dz))} 步",986,61,14,GOLD)
        txt(out,"WASD 移动   Shift 快行   E 互动   Q 心法   Tab 地图   G 舆图   Esc 暂停",35,677,15,DUST,shadow=True)
        # World-space NPC ambient speech bubbles (auto-wrapped & sized so text never overflows)
        placed_bubbles = []
        for pos3, words in game.ambient_bubbles():
            anchor = game.camera.project(pos3)
            if not anchor:
                continue
            wrapped = wrap_text(words, 268, 14, True)
            f14 = font(14, True)
            line_h = 20
            bw = max(f14.size(ln)[0] for ln in wrapped) + 28
            bh = len(wrapped) * line_h + 12
            bx = max(18, min(W - bw - 18, round(anchor[0] - bw / 2)))
            min_by = 166 if (game.region and game.region[2] > game.time) else 16
            by = max(min_by, min(H - bh - 68, round(anchor[1] - bh - 8)))
            rect = pg.Rect(bx, by, bw, bh)
            for prev in placed_bubbles:
                if rect.colliderect(prev.inflate(8, 6)):
                    rect.bottom = max(min_by + bh, prev.top - 6)
            placed_bubbles.append(rect)
            panel(out, rect, True, (22, 33, 35, 224))
            for idx_ln, ln in enumerate(wrapped):
                txt(out, ln, rect.centerx, rect.y + 6 + idx_ln * line_h, 14, CREAM, True, "center")
        # Overworld enemy ecology alert icons (? / !)
        for en in game.world.encounters:
            lvl = game.alerts.get(en.key, 0.)
            if lvl < .20 or not game.encounter_active(en):
                continue
            ex, ez = en.scenery_position(0)
            anchor = game.camera.project((ex, game.world.height(ex, ez) + 1.85, ez))
            if anchor:
                px, py = round(anchor[0]), round(anchor[1])
                urgent = lvl >= .75
                sym = "!" if urgent else "?"
                col = RED if urgent else GOLD
                panel(out, (px - 14, py - 24, 28, 26), True, (58, 26, 22, 236) if urgent else (42, 37, 24, 226))
                txt(out, sym, px, py - 22, 18, col, True, "center")
        near = game.nearby()
        if near:
            _,key,name,_=near
            if key in ("monk","boatman","guard","ferry","ferry_back","enter_inn","enter_records","exit_inn","exit_records","inn_guest"):
                cell=game.world.events[key][1]
                x,z=cell[0]+.5,cell[1]+.5
                anchor=game.camera.project((x,game.world.height(x,z)+1.95,z))
                if anchor:
                    px,py=map(round,anchor);py+=round(2*sin(game.time*3)) if not game.reduced else 0
                    panel(out,(px-12,py-21,24,23),True)
                    txt(out,"E",px,py-20,15,GOLD,align="center")
            self.button((31,620,max(156,60+font(17,True).size(near[3])[0]),39),"E  "+near[3],"interact",primary=True,size=17)

    def timeline(self,game):
        b = game.battle
        out = self.surface
        box = (404,20,472,76)
        panel(out,box)
        for i,u in enumerate(b.timeline()):
            x = 445+i*78
            if i==0:
                pg.draw.rect(out,(65,63,43,242),(409,25,72,65))
                line(out,417,89,56,GOLD)
            icon = self.turn_icon(u.kind)
            out.blit(icon,icon.get_rect(midtop=(x,26)))
            label = "赤焰弟子" if u.kind=="cult" else u.profile.name
            txt(out,label,x,66,14,JADE if u.kind=="hero" else CREAM,align="center")

    @staticmethod
    @lru_cache(maxsize=12)
    def turn_icon(kind):
        art = pg.image.load(str(ASSETS/"interface"/"turn_icons"/f"{kind}_{'cut0' if kind=='hero' else 'blow0'}.png")).convert_alpha()
        mask = pg.mask.from_surface(art)
        body = max(mask.get_bounding_rects(),key=lambda r:r.width*r.height)
        top = body.copy()
        top.height = max(1,round(top.height*.59))
        crop = art.subsurface(top)
        factor = min(57/top.width,39/top.height)
        return pg.transform.scale(crop,(round(top.width*factor),round(top.height*factor)))

    def battle(self,game):
        b = game.battle
        out = self.surface
        self.player(game)
        self.timeline(game)
        for u in b.units[1:]:
            if u.hp <= 0:
                continue
            p = game.visual_position(u.key,u.cell).copy()
            p[1] += 2.25 if u.kind=="boss" else 1.18 if u.kind=="boar" else 1.08 if u.kind=="wolf" else 1.73
            at = game.camera.project(p)
            if at is None:
                continue
            x,y = map(round,at)
            label = u.profile.name if u.kind!="cult" else "赤焰弟子"
            if u.kind=="boss":
                label += f"  {u.hp}"
            txt(out,label,x,y-19,14,CREAM,True,"center",True)
            bar(out,x-29,y+3,58,4,u.hp/u.profile.hp,(194,99,66))
            # Tactical status / intent pill
            state_note = ("失衡破防" if u.stunned else
                          "蓄力冲锋" if u.charging=="boar" else
                          "举哨示警" if u.charging=="horn" else
                          "破防" if u.broken else
                          "架招" if u.guarded else "")
            if state_note:
                col = EMBER if u.charging else JADE if u.stunned or u.broken else GOLD
                txt(out, state_note, x, y - 37, 12, col, True, "center", True)
        if b.telegraph:
            panel(out,(980,24,274,59),True,(44,29,28,237))
            txt(out,"烈焰斩",997,27,21,EMBER,True)
            txt(out,"厉千秋下次行动时命中红格",997,55,14,PALE)
        elif b.charge_lines:
            panel(out,(960,24,294,59),True,(44,29,28,237))
            txt(out,"野猪直线冲锋",977,27,20,EMBER,True)
            txt(out,"侧移避开红格可诱其撞壁失衡",977,55,14,PALE)
        visible = b.visible_skills()
        n = len(visible)
        slot_w = 130 if n <= 8 else (122 if n == 9 else 112)
        gap = 6 if n <= 8 else 5
        total_w = n * slot_w + (n - 1) * gap
        bar_w = max(1104, total_w + 24)
        bar_x = (W - bar_w) // 2
        start_x = (W - total_w) // 2
        panel(out,(bar_x,591,bar_w,105),fill=(13,23,25,229))
        key_labels = {"shatter": "9", "pierce": "0"}
        for i,skill in enumerate(visible):
            x = start_x + i * (slot_w + gap)
            rect = pg.Rect(x, 628, slot_w, 56)
            enabled = game.player_turn and b.available(skill.key)
            active = game.selected == skill.key
            hot = enabled and rect.collidepoint(self.hover)
            fill = (65,62,41,245) if active or hot else (19,31,32,231)
            panel(out,rect,True,fill)
            self.targets.append((rect,skill.key))
            out.blit(self.ability_icons[skill.key][int(not enabled)],(x+4,634))
            txt(out,skill.name,x+52,633,15 if n <= 9 else 14,CREAM if enabled else DUST,True)
            if skill.key in ("heal","qi"):
                count=game.supplies.heals if skill.key=="heal" else game.supplies.pills
                detail=f"余 {count}"
            elif skill.cost:
                detail=f"{skill.cost} "+("剑意" if skill.key=="ultimate" else "内力")
            else:
                detail="护体" if skill.key=="rest" else "剑招"
            txt(out,detail,x+52,660,12,GOLD if active else DUST)
            pg.draw.rect(out,(20,25,26),(x+4,634,12,15))
            hotkey = key_labels.get(skill.key, str(i + 1))
            txt(out,hotkey,x+6,633,11,GOLD)
        text = "敌方行动中"
        if game.player_turn:
            text = "你的回合 · 选择武学" if b.moved else "你的回合 · 可移动一次，再选武学"
        elif b.active and b.active.kind=="hero":
            text = "正在施展"
        if game.selected:
            text = SKILL_BY_KEY[game.selected].note
            area = b.area(game.selected,game.cursor)
            targets = [u.profile.name for u in b.units[1:] if u.hp>0 and u.cell in area]
            tags = b.preview_tags(game.selected, game.cursor)
            tag_note = (" · " + "/".join(tags)) if tags else ""
            text += "   ·   " + (("命中 " + "、".join(targets) + tag_note) if targets else "此处无目标")
        else:
            hot = self.click(self.hover)
            if hot in SKILL_BY_KEY:
                text = SKILL_BY_KEY[hot].note
            elif game.player_turn and game.cursor != b.hero.cell:
                move = b.reachable().get(game.cursor)
                if move:
                    text = f"移动 {len(move[1])} 格   ·   到达后仍可出招"
        txt(out,text,bar_x+16,597,17,CREAM)
        txt(out,"点击格子 / Enter 确认   Q 换心法   Esc / 右键 取消",bar_x+bar_w-16,599,14,DUST,align="right")
        # Calligraphic wuxia banner when casting martial techniques
        if game.action_text and game.action_text[1] > game.time and game.action_text[0]:
            cap = game.action_text[0]
            attack=game.attacks.get("hero")
            if (cap=="万剑归宗" and attack and not game.reduced and
                    0.<=game.time-attack[1]<.88):
                age=game.time-attack[1]
                strip=skin("lacquer",718,100).copy()
                strip.blit(self.skill_cutin,(6,5))
                txt(strip,cap,672,21,40,CREAM,True,"right",True)
                strip.set_alpha(round(255*min(1.,age/.10,(.88-age)/.16)))
                out.blit(strip,(281,115))
            elif game.last_banner and game.last_banner[1] <= game.time <= game.last_banner[2] and not game.reduced:
                bcap, bstart, bend = game.last_banner
                age = game.time - bstart
                dur = max(.1, bend - bstart)
                alpha = round(235 * min(1., age / .12, (dur - age) / .20))
                bw = max(210, font(28, True).size(bcap)[0] + 84)
                strip = pg.Surface((bw, 52), pg.SRCALPHA)
                pg.draw.rect(strip, (14, 23, 25, 224), (0, 0, bw, 52))
                pg.draw.line(strip, GOLD, (14, 4), (bw - 14, 4), 1)
                pg.draw.line(strip, GOLD, (14, 47), (bw - 14, 47), 1)
                diamond(strip, 20, 26, 4, GOLD)
                diamond(strip, bw - 20, 26, 4, GOLD)
                txt(strip, bcap, bw // 2, 7, 28, CREAM, True, "center", True)
                strip.set_alpha(max(0, min(255, alpha)))
                out.blit(strip, (640 - bw // 2, 102))
            else:
                box=pg.Rect(0,0,max(182,font(24,True).size(cap)[0]+64),45)
                box.midtop=(640,104)
                panel(out,box,True,(41,34,27,223))
                txt(out,cap,640,108,24,CREAM,True,"center")
        for popup in game.effects.text:
            x,y,z = popup.point
            age = game.time-popup.time
            p = game.camera.project((x,y+.9+age*.81,z))
            if p:
                txt(out,popup.label,p[0]+(0,-21,22,-8)[popup.lane%4],p[1]-(popup.lane%2)*8,25,popup.color,True,"center",True)

    def dialogue(self,game):
        out = self.surface
        out.blit(self.bottom,(0,0))
        name,words=game.current_line()
        portraits={"萧砚":"hero","了尘":"monk","厉千秋":"boss","船家":"ferryman",
                   "摆渡人":"boatwoman","守隘人":"warden","山匪":"bandit","山匪哨探":"bandit",
                   "赤焰门弟子":"cult","游方百晓生":"ferryman","青衫剑客":"warden","云游剑客":"warden"}
        role=portraits.get(name)
        rect=pg.Rect(56,510,1168,180) if role else pg.Rect(120,534,1040,148)
        out.blit(skin("paper",rect.w,rect.h),rect)
        dark=(49,39,32)
        if role:
            right=role!="hero"
            bust=self.portrait(role,305,False)
            if bust.get_width()>310:
                bust=pg.transform.smoothscale(bust,(310,round(305*310/bust.get_width())))
            px=rect.right-25-bust.get_width() if right else rect.left+18
            out.blit(bust,(px,rect.bottom-10-bust.get_height()))
            tx=rect.left+52 if right else rect.left+324
            plaque=pg.Rect(tx,rect.y+19,max(108,32+font(22,True).size(name)[0]),38)
            panel(out,plaque,fill=(74,45,34,255))
            txt(out,name,plaque.centerx,plaque.y+2,22,(247,221,166),True,"center")
            lines(out,words,(tx,rect.y+65),774,25,dark,True)
        else:
            lines(out,words,(rect.left+55,rect.y+37),rect.width-108,25,dark,True)
        next_x=rect.right-335 if role and role!="hero" else rect.right-45
        txt(out,"续  →",next_x,rect.bottom-36,15,(104,76,50),True,"right")
        self.targets.append((pg.Rect(0,0,W,H),"dialogue"))

    def chapter(self,game):
        if not game.region or game.region[2] <= game.time or game.state not in ("dialogue","explore"):
            return
        part,region,_ = game.region
        out = self.surface
        if part:
            txt(out,part,640,71,16,GOLD,True,"center",True)
        txt(out,region,640,95,46,CREAM,True,"center",True)
        for x in (579,701):
            diamond(out,x,153,3,GOLD)
        line(out,584,153,112,GOLD)

    def ending(self,game):
        out = self.surface
        out.blit(self.bottom,(0,0))
        txt(out,"竹影寒江录",640,128,74,CREAM,True,"center",True)
        line(out,490,236,300,GOLD)
        txt(out,"本篇完",640,273,27,GOLD,True,"center",True)
        txt(out,"月光铺满剑台，栖霞寺的钟声随风而至。",640,337,27,CREAM,True,"center",True)
        elapsed = int(game.play_time)
        txt(out,f"历时 {elapsed//60:02d}:{elapsed%60:02d}   ·   出战 {game.battle_turns} 回合   ·   击退 {game.kills} 名对手",
            640,412,17,PALE,align="center",shadow=True)
        self.button((524,487,232,53),"返回标题","title",primary=True)
        self.options(game)

    def local_map(self,game):
        out=self.surface
        self.targets.clear()
        out.blit(self.scrim,(0,0))
        r=pg.Rect(96,61,1088,598)
        out.blit(skin("paper",r.w,r.h),r)
        ink=(53,46,35);muted=(105,86,60)
        txt(out,game.world.name,139,77,34,ink,True)
        txt(out,game.objective(),1143,97,18,muted,align="right")
        source=self.maps[game.index]
        scale=min(668/source.get_width(),352/source.get_height())
        size=tuple(round(v*scale) for v in source.get_size())
        x0,y0=137+(668-size[0])//2,159+(352-size[1])//2
        out.blit(pg.transform.smoothscale(source,size),(x0,y0))
        for i,(key,(name,pos,_)) in enumerate(game.world.events.items()):
            target=key==game.story_target()
            x=x0+round((pos[0]*8+4)*scale); y=y0+round((pos[1]*8+4)*scale)
            col=(142,53,37) if target else (68,65,49)
            pg.draw.circle(out,col,(x,y),8)
            txt(out,str(i+1),x,y-9,12,CREAM,align="center")
            txt(out,f"{i+1:02}  {name}",843,151+i*31,17,col,True)
        diamond(out,x0+round(game.pos[0]*8*scale),y0+round(game.pos[1]*8*scale),7,(37,104,103))
        clue_names = {"boatman":"船家证词","ropes":"七圈旧缆","floodmark":"水则碑名","inn_ticket":"赤焰夜渡票",
                      "secret_archive":"公所暗格档","smuggle_clue":"河湾火漆牌","roster_clue":"守军排班表","relic_seven":"七痕铜铃"}
        clue_str = "、".join(clue_names[c] for c in game.supplies.clues if c in clue_names)
        txt(out, f"◆ 所在位置" + (f"     ·     已查物证：{clue_str}" if clue_str else ""), 145, 548, 16, (37, 104, 103))
        self.button((808,575,158,42),"G  江湖行旅","regional",size=17)
        self.button((983,575,160,42),"收起地图","map",size=17)

    def overland(self,game):
        out=self.surface
        self.player(game)
        for i in REGION_ORDER:
            x,z=SITES[i]
            pos=game.camera.project((x+.5,game.world.height(x+.5,z+.5)+1.80,z-.50))
            if not pos or not (70<pos[0]<W-70 and 58<pos[1]<H-96):continue
            chosen=game.road_target==i
            seen=game.allowed_site(i)
            label=WORLDS[i].name
            r=pg.Rect(0,0,122,34)
            r.midbottom=(round(pos[0]),round(pos[1]))
            self.button(r,label,"visit_"+str(i) if seen else None,size=18,disabled=not seen,active=chosen)
            diamond(out,r.centerx,r.bottom+4,4,GOLD if chosen else DUST)
        for key, (name, (rx, rz), _, verb) in ROAD_EVENTS.items():
            pos = game.camera.project((rx + .5, game.world.height(rx + .5, rz + .5) + 1.65, rz - .25))
            if not pos or not (70 < pos[0] < W - 70 and 58 < pos[1] < H - 108):
                continue
            done = key in game.road_cleared
            r = pg.Rect(0, 0, 118, 30)
            r.midbottom = (round(pos[0]), round(pos[1]))
            self.button(r, name, "road_" + key, size=15, active=not done)
        road_near = game.nearby_road_event()
        if road_near:
            self.button((31, 602, max(180, 62 + font(17, True).size(road_near[3])[0]), 38),
                        "E  " + road_near[3], "road_" + road_near[1], primary=True, size=17)
        panel(out,(905,23,345,67))
        txt(out,"江湖行旅",923,28,23,CREAM,True)
        dest=game.road_target
        txt(out,"点击已通地点前往" if dest is None else "前往 "+WORLDS[dest].name,923,59,16,GOLD)
        panel(out,(225,652,830,42))
        txt(out,"方向键 / WASD 行走     点击地名循路前往     Tab 全图     Enter 确认     Esc 返回",
            W//2,660,17,CREAM,True,"center")

    def perf_hud(self, game):
        """Real-time Native OpenGL 4.1 rendering pipeline inspector overlay (F3)."""
        out = self.surface
        st = getattr(game, "render_stats", None) or {}
        panel(out, (878, 134, 374, 214), True, (11, 20, 22, 224))
        txt(out, "原生 OpenGL 4.1 管线观测", 896, 146, 17, GOLD, True)
        line(out, 896, 172, 338, HAIRLINE)
        fps = st.get("fps", 0.0)
        fms = st.get("frame_ms", 0.0)
        rows = [
            ("FPS / 帧耗时", f"{fps:5.1f} FPS  ({fms:4.1f} ms)", JADE if fps >= 55 else EMBER),
            ("绘制 / 状态", f"Draw {st.get('draw_calls', 0)} · FBO {st.get('fbo_binds', 0)} · Prog {st.get('program_binds', 0)}", CREAM),
            ("场景几何", f"Tris {st.get('scene_tris', 0):,} · Actors {st.get('actors', 0)}", CREAM),
            ("内部分辨率", f"{st.get('internal_res', '1280x720')} · {'流畅' if game.fast_quality else '高画质'}", PALE),
            ("渲染通道(F4)", st.get("pass_name", "Final HD-2D"), GOLD),
            ("光影开关", f"投影:{'开' if game.cast_shadows else '关'}  间接光:{'开' if game.global_light else '关'}", DUST),
        ]
        y = 180
        for k, v, col in rows:
            txt(out, k, 896, y, 13, DUST)
            txt(out, v, 1236, y, 13, col, align="right")
            y += 23
        gpu = st.get("gl_renderer", "")
        if len(gpu) > 34:
            gpu = gpu[:33] + "…"
        txt(out, gpu, 896, 322, 12, DUST)

    def overlay(self,game):
        out = self.surface
        out.blit(self.scrim,(0,0))
        self.targets.clear()
        if game.paused:
            panel(out,(433,134,414,458))
            title = "暂歇"
            can_save = game.battle is None and game.state not in ("title", "ending")
            opts = [
                ("继续行旅", "continue", False),
                ("保存进度", "save_game", not can_save),
                ("读取存档", "load_game", not has_save()),
                ("返回标题", "title", False),
                ("离开", "quit", False),
            ]
            info = "Esc 继续  ·  F3 管线观测  ·  F11 全屏"
            txt(out,title,640,152,44,CREAM,True,"center")
            for i,(label,cmd,dis) in enumerate(opts):
                self.button((500,230+i*56,280,44),label,cmd,primary=i==0,disabled=dis)
            txt(out,info,640,536,15,DUST,align="center")
        else:
            panel(out,(433,182,414,355))
            title = "战败"
            opts = [("重试本战","retry"),("返回标题","title")]
            if game.battle.encounter.key not in ("temple","boss"):
                opts.insert(1,("退回起点","withdraw"))
            info = "Enter 重试   ·   Esc 返回标题"
            txt(out,title,640,201,45,CREAM,True,"center")
            for i,(label,cmd) in enumerate(opts):
                self.button((500,290+i*55,280,44),label,cmd,primary=i==0)
            txt(out,info,640,477,16,DUST,align="center")
        self.options(game)

    def draw(self,game,pointer):
        self.hover = pointer
        out = self.surface
        out.fill((0,0,0,0))
        self.targets.clear()
        if game.state=="title":
            self.title(game)
        elif game.state=="overland":
            self.overland(game)
        elif game.state=="explore":
            self.exploration(game)
        elif game.state in ("battle","defeat"):
            self.battle(game)
        elif game.state=="dialogue":
            self.dialogue(game)
        elif game.state=="ending":
            self.ending(game)
        self.chapter(game)
        if game.toast and game.toast[1]>game.time:
            note,_,color = game.toast
            tlines = wrap_text(note, 540, 19, True)
            f19 = font(19, True)
            tw = max(360, max(f19.size(ln)[0] for ln in tlines) + 48)
            th = len(tlines) * 26 + 22
            tx = (W - tw) // 2
            ty = 450 - (th - 48) // 2
            panel(out,(tx,ty,tw,th),True,(17,28,31,237))
            for i_ln, ln in enumerate(tlines):
                txt(out,ln,640,ty+11+i_ln*26,19,COLORS[color],True,"center")
        if game.map_open:
            self.local_map(game)
        elif game.paused or game.state=="defeat":
            self.overlay(game)
        if getattr(game, "show_perf_hud", False):
            self.perf_hud(game)
        age=game.time-game.arrival_time
        if 0<=age<.34:
            self.scrim.set_alpha(round(235*(1.-age/.34)))
            out.blit(self.scrim,(0,0))
            self.scrim.set_alpha(255)
        return out
