"""Exploration, movement physics, ferry, overland travel, and battle presentation."""
from dataclasses import dataclass, replace
from math import exp, hypot, sin, cos, pi, atan2, floor

import numpy as np
import pygame as pg

from zhuying.engine.camera import Camera
from zhuying.engine.effects import AMBER, CYAN, Effects, FlyText, ease, xyz
from zhuying.engine.renderer import ActorView
from zhuying.gameplay.battle import Battle, SKILLS, SKILL_BY_KEY, Supplies, XINFA_BY_KEY, distance
from zhuying.gameplay.save import has_save, load_game, load_settings, save_game, save_settings
from zhuying.gameplay.story import STORY, StoryMixin
from zhuying.world.maps import (
    ALL_WORLDS, APRON_LENGTH, FERRY_DECK_X, PLANK_DECK_Y, PLANK_LENGTH, PLANK_THICKNESS,
    PLANK_TIP_Y, REGION_ORDER, WORLDS, Encounter, apron_tip, ferry_position,
)
from zhuying.world.region import REGION, ROAD_EVENTS, SITES

WALK_SPEED = 3.15
RUN_SPEED = 5.65
WALK_CYCLE = 1.68
RUN_CYCLE = 2.32

MOVEMENT = {
    pg.K_w: (0,-1), pg.K_UP: (0,-1),
    pg.K_a: (-1,0), pg.K_LEFT: (-1,0),
    pg.K_s: (0,1), pg.K_DOWN: (0,1),
    pg.K_d: (1,0), pg.K_RIGHT: (1,0),
}
CONFIRM = {pg.K_RETURN,pg.K_KP_ENTER,pg.K_SPACE,pg.K_e}
SKILL_KEYS = {
    **{pg.K_1 + i: skill.key for i, skill in enumerate(SKILLS[:8])},
    pg.K_9: "shatter",
    pg.K_0: "pierce",
}


@dataclass
class Motion:
    points: list
    start: float
    step: float

    def progress(self,time):
        raw=max(0.,min(len(self.points)-1,(time-self.start)/self.step))
        last=len(self.points)-1
        ramp=.25
        if raw<ramp:
            return raw*raw*(2*ramp-raw)/(ramp*ramp)
        if last-raw<ramp:
            end=last-raw
            return last-end*end*(2*ramp-end)/(ramp*ramp)
        return raw

    def sample(self, time):
        frame=self.progress(time)
        i = min(len(self.points)-2,int(frame))
        return self.points[i]+(self.points[i+1]-self.points[i])*min(1.,frame-i)


class Game(StoryMixin):
    def __init__(self, audio):
        self.audio = audio
        self.camera = Camera()
        self.time = 0.
        self.state = "title"
        self.paused = False
        self.reduced = False
        self.fast_quality = False
        self.debug = 0
        self.show_perf_hud = False
        self.global_light = True
        self.cast_shadows = True
        self.request_quit = False
        self.hitstop = 0.0
        self.render_stats = {}
        self.reset()
        self.state = "title"

    def reset(self):
        self.index = 0
        self.pos = np.array(self.world.start,dtype="f4")
        self.y = self.world.height(*self.pos)
        self.supplies = Supplies()
        self.effects = Effects()
        self.cleared = set()
        self.used = set()
        self.battle = None
        self.story = []
        self.story_i = 0
        self.callback = None
        self.toast = None
        self.region = None
        self.paused = False
        self.walk = False
        self.map_open = False
        self.visited = {0}
        self.road_overview=False
        self.arrival_time=-100.
        self.north_bank = False
        self.stride = 0.
        self.running = False
        self.dir8=6  # E, SE, S, SW, W, NW, N, NE
        self.direction_request=(6,0.)
        self.brake_dir=6
        self.lookahead=np.zeros(2,dtype="f4")
        self.interaction_pose=None
        self.bell_impact=None
        self.bell_rang=-20.
        self.pose_flip=False
        self.patrol_clocks=[0.]*16
        self.npc_turn={}
        self.forced_night=None
        self.alerts={}
        self.road_cleared=set()
        self.last_banner=None
        self.recent_slope=0.
        self.step_lean = 0.
        self.turn_at = -10.
        self.stop_at = -10.
        self.dusk = 0.
        self.battle_turns = 0
        self.kills = 0
        self.play_time = 0.
        self.cursor = None
        self.selected = None
        self.poses = {}
        self.motions = {}
        self.attacks = {}
        self.hit_flash = {}
        self.reactions={}
        self.boss_final=None
        self.camera_beat=None
        self.hit_pause = 0.
        self.crossing = 0.
        self.defeat_at = 0.
        self.done_at = 0.
        self.after_action = ""
        self.events = []
        self.action_text = None
        self.autofight_after = self.time+.6

    @property
    def world(self):
        return REGION if self.index==5 else ALL_WORLDS[self.index]

    @property
    def busy(self):
        return self.time < self.done_at or bool(self.events) or bool(self.after_action)

    @property
    def player_turn(self):
        return self.battle is not None and self.battle.active is self.battle.hero and not self.busy

    @property
    def track(self):
        if self.battle and self.battle.encounter.key == "boss":
            return "boss"
        if self.battle:
            return "battle"
        return "explore"

    @property
    def daylight(self):
        if self.world.night:
            return 0.
        if self.index==3:
            return 1.-min(1.,max(0.,(self.dusk-.55)/.45))
        return 1.-self.dusk

    @property
    def lamp_gain(self):
        if self.world.night:
            return 1.
        twilight = self.dusk*self.dusk*(3.-2.*self.dusk)
        return .25+.75*twilight

    def exploration_focus(self):
        if self.state=="crossing":
            t=self.sailing_progress()
            return float(self.pos[0]),self.y+.20+.17*t,float(self.pos[1])-2.2-2.45*t
        if self.index==3 and self.pos[1]>22. and self.north_bank:
            return float(self.pos[0]),self.y+.37,float(self.pos[1])-4.65
        return float(self.pos[0]),self.y+.20,float(self.pos[1])-2.2

    def begin(self):
        self.reset()
        self.say("opening",self.explore)
        self.camera.update(self.exploration_focus(),1.,snap=True)
        self.region = ("第一章", "听竹栖霞", self.time+3.25)

    def explore(self):
        self.state = "explore"
        self.walk = False
        self.step_lean = 0.
        self.turn_at = self.stop_at = -10.
        self.autofight_after = self.time+.73

    def toast_for(self, message, color="gold", seconds=2.5):
        self.toast = message, self.time+seconds, color

    def board_ferry(self):
        self.interaction_pose=None
        self.state = "crossing"
        self.crossing = 0.
        self.boarding_from = self.pos.copy()
        self.effects.ripples.append((*self.boat_position(),self.time))
        self.audio.play("bell")

    def boarding_plank(self):
        side=-1. if self.north_bank else 1.
        if self.state!="crossing":
            return side
        retract=1.-ease((self.crossing-.62)/.18)
        extend=ease((self.crossing-4.62)/.18)
        return side*(retract-extend)

    def sailing_progress(self):
        t=ease((self.crossing-.80)/3.82) if self.state=="crossing" else 0.
        return 1.-t if self.north_bank else t

    def boat_position(self):
        x,z=ferry_position(self.sailing_progress())
        return x,self.world.water_y-.085+.020*sin(self.time*2.4),z

    def boarding_height(self, north, boat_y, boat_z, shore_y):
        side=-1 if north else 1
        distance=side*(self.pos[1]-boat_z)
        reach=side*(apron_tip(north)-boat_z)
        if distance<reach-PLANK_LENGTH:
            return boat_y+.43
        if distance<=reach:
            f=(distance-reach+PLANK_LENGTH)/PLANK_LENGTH
            return (boat_y+PLANK_DECK_Y)*(1.-f)+PLANK_TIP_Y*f+PLANK_THICKNESS
        if distance<=reach+APRON_LENGTH:
            f=(distance-reach)/APRON_LENGTH
            return .042*(1.-f)+(.33 if north else .20)*f
        return shore_y

    def sail(self, delta):
        self.crossing += delta
        x,y,z = self.boat_position()
        deck = np.array((x+FERRY_DECK_X,z+.07))
        old=self.pos.copy()
        shore=np.array((26.5,29.5) if self.north_bank else (10.5,39.5))
        if self.crossing<.62:
            # Align with the centre of the apron before stepping over the water.
            align=ease(self.crossing/.26)
            walk=ease((self.crossing-.26)/.36)
            self.pos=(self.boarding_from+(shore-self.boarding_from)*align)*(1.-walk)+deck*walk
            self.y=self.boarding_height(self.north_bank,y,z,self.world.height(*shore))
        elif self.crossing>=4.80:
            shore=np.array((10.5,39.5) if self.north_bank else (26.5,29.5))
            walk=ease((self.crossing-4.80)/.70)
            self.pos=deck+(shore-deck)*walk
            self.y=self.boarding_height(not self.north_bank,y,z,self.world.height(*shore))
        else:
            self.pos=deck
            self.y=y+.43
        moving=self.crossing<.62 or self.crossing>=4.80
        self.track_steps(self.pos-old if moving else (0.,0.),delta,False,WALK_CYCLE)
        if self.crossing>=5.50:
            first="ferry" not in self.used
            self.effects.ripples.append((x,y,z,self.time))
            self.north_bank=not self.north_bank
            self.used.add("ferry")
            self.y = self.world.height(*self.pos)
            if first:
                self.say("landfall",self.explore)
            else:
                self.explore()
            if not getattr(self, "no_autosave", False):
                save_game(self, "autosave")

    def enter_chapter(self, index, chapter, intro, dusk):
        first=index not in self.visited
        self.arrive(index,WORLDS[index].start,dusk=dusk)
        if first:
            self.region=(chapter,self.world.name,self.time+4.)
            self.say(intro,self.explore)

    def arrive(self,index,pos,north=False,dusk=None):
        if index < 5:
            self.visited.add(index)
        self.arrival_time=self.time
        self.index=index
        self.lookahead[:]=0.
        self.interaction_pose=self.bell_impact=None
        self.north_bank=north
        self.crossing=0.
        self.pos=np.array(pos,dtype="f4")
        self.y=self.world.height(*self.pos)
        defaults={0:.35,3:.55,4:1.,6:0.}
        self.dusk=(defaults[index] if dusk is None else dusk)
        self.effects=Effects()
        self.battle=None
        self.selected=None
        self.cursor=None
        self.alerts.clear()
        self.paused=self.map_open=False
        self.region=(None,self.world.name,self.time+2.1)
        self.toast=None
        self.camera.update(self.exploration_focus(),1.,snap=True,harbor=index==3,indoor=getattr(self.world,"indoor",False))
        self.explore()
        if not getattr(self, "no_autosave", False):
            save_game(self, "autosave")

    def depart(self,index,chapter,intro,dusk):
        self.open_roads(index,(WORLDS[index].start,False,chapter,intro,dusk))

    def open_roads(self,target=None,entry=None):
        src_site = 3 if self.index in (6, 7) else self.index
        self.departure=(self.index,self.pos.copy(),self.north_bank,self.dusk)
        self.entry_offer=(target,entry)
        self.road_target=target
        self.road_path=[]
        self.map_open=self.paused=False
        anchor=SITES[src_site]
        self.index=5
        self.road_overview=False
        self.arrival_time=self.time
        self.pos=np.array((anchor[0]+.5,anchor[1]+.5),dtype="f4")
        self.y=REGION.height(*self.pos)
        self.dusk=.22
        self.state="overland"
        self.walk=False
        self.turn_at=self.stop_at=-10.
        self.step_lean=0.
        self.region=self.toast=None
        self.effects=Effects()
        self.camera.update(self.exploration_focus(),1.,regional=True,snap=True)

    def allowed_site(self,index):
        return index in self.visited or index==self.entry_offer[0]

    def walk_to_site(self,index):
        if self.state!="overland" or not self.allowed_site(index):
            return
        self.road_target=index
        self.road_overview=False
        x,z=SITES[index]
        if hypot(self.pos[0]-x-.5,self.pos[1]-z-.5)<.85:
            self.enter_site(index)
        else:
            self.road_path=REGION.path(self.pos,index)

    def enter_site(self,index):
        if index==self.entry_offer[0]:
            pos,north,chapter,intro,dusk=self.entry_offer[1]
            first=index not in self.visited
            self.arrive(index,pos,north,dusk)
            if first and intro:
                self.region=(chapter,self.world.name,self.time+3.)
                self.say(intro,self.explore)
        elif index==self.departure[0]:
            self.arrive(*self.departure)
        else:
            north=index==3 and "ferry" in self.used
            pos=(26.5,29.5) if north else (20.5,23.5) if index==0 else WORLDS[index].start
            self.arrive(index,pos,north)

    def road_update(self,delta,keys):
        dx=int(bool(keys[pg.K_d] or keys[pg.K_RIGHT]))-int(bool(keys[pg.K_a] or keys[pg.K_LEFT]))
        dz=int(bool(keys[pg.K_s] or keys[pg.K_DOWN]))-int(bool(keys[pg.K_w] or keys[pg.K_UP]))
        manual=bool(dx or dz)
        old=self.pos.copy()
        if manual:
            self.road_path=[]
            stride=(8.4 if keys[pg.K_LSHIFT] or keys[pg.K_RSHIFT] else 6.2)*delta/hypot(dx,dz)
            self.try_step(dx*stride,dz*stride)
        elif self.road_path:
            remaining=10.*delta
            while remaining>0 and self.road_path:
                target=np.asarray(self.road_path[0],dtype="f4")
                d=target-self.pos
                gap=hypot(*d)
                if gap<=remaining:
                    self.pos=target
                    self.road_path.pop(0)
                    remaining-=gap
                else:
                    self.pos+=d*(remaining/gap)
                    break
            if not self.road_path:
                self.enter_site(self.road_target)
                return
        delta_pos=self.pos-old
        running=not manual or bool(keys[pg.K_LSHIFT] or keys[pg.K_RSHIFT])
        self.track_steps(delta_pos, delta, running, 4.9 if running else 3.6)
        self.y=REGION.height(*self.pos)

    def encounter(self, enc, ambush=False):
        self.walk = False
        if enc.intro:
            self.say(enc.intro,lambda:self.start_battle(enc, ambush=ambush))
        else:
            self.start_battle(enc, ambush=ambush)

    def start_battle(self, enc, retry=False, ambush=False):
        if not retry:
            self.snapshot = self.supplies.copy(), self.pos.copy()
        self.battle = Battle(self.world, enc, self.supplies, self.pos, ambush=ambush)
        self.state = "battle"
        self.cursor = self.battle.hero.cell
        self.selected = None
        self.after_action = ""
        self.events = []
        self.poses.clear()
        self.motions.clear()
        self.attacks.clear()
        self.hit_flash.clear()
        self.reactions.clear()
        self.boss_final=None
        self.camera_beat=None
        self.action_text = ("背后抢先手 · 剑意 +25", self.time + 1.8) if ambush else None
        self.done_at = self.time+.48
        self.audio.play("bell")

    def retry(self):
        enc = self.battle.encounter
        supplies,self.pos = self.snapshot
        self.supplies = supplies.copy()
        self.effects = Effects()
        self.start_battle(enc,retry=True)

    def withdraw(self):
        if self.battle.encounter.key in ("temple","boss"):
            self.retry()
            return
        supplies,_ = self.snapshot
        self.supplies = supplies.copy()
        self.pos = np.array(self.world.start,dtype="f4")
        self.y = self.world.height(*self.pos)
        self.battle = None
        self.effects = Effects()
        self.explore()

    def end_battle(self):
        outcome = self.battle.over
        if outcome == "defeat":
            self.state = "defeat"
            return
        key = self.battle.encounter.key
        end = self.battle.hero.cell
        self.pos = np.array((end[0]+.5,end[1]+.5),dtype="f4")
        self.y = self.world.height(*self.pos)
        self.cleared.add(key)
        self.alerts.pop(key, None)
        self.battle_turns += self.battle.turns
        self.kills += len(self.battle.units)-1
        if key=="boss":
            boss=next(u for u in self.battle.units if u.kind=="boss")
            self.boss_final=ActorView("boss_fall4",*xyz(self.world,boss.cell,0.),2.12,self.poses.get(boss.key,True))
        self.battle = None
        self.selected = None
        self.cursor = None
        self.audio.play("bell")
        if key == "boss":
            self.say("ending",self.finish)
            extra = []
            if "boatman" in self.used:
                extra += STORY["ferry_ending"]
            if "relic_seven" in self.used:
                extra += STORY["relic_ending"]
            if extra:
                self.story = self.story[:-1]+extra+self.story[-1:]
        else:
            if key == "temple":
                self.region = ("", "栖霞寺", self.time+2.6)
                self.toast_for("已击退赤焰门 · 寻找了尘","jade",3.1)
            elif key == "inn_spar":
                self.supplies.heals += 1
                self.supplies.pills += 1
                self.recover()
                self.toast_for("切磋获胜 · 获赠金疮药与回气丹，气血内力尽复","gold",3.2)
            elif key == "boar_valley":
                self.supplies.heals += 1
                self.supplies.qi = min(Supplies().qi,self.supplies.qi+24)
                self.toast_for("制服侧谷野猪 · 获金疮药 × 1，前路哨棚已开","jade",3.0)
            else:
                self.supplies.qi = min(Supplies().qi,self.supplies.qi+18)
                self.toast_for("胜利 · 回复 18 内力","jade")
            self.explore()
            if not getattr(self, "no_autosave", False):
                save_game(self, "autosave")

    def finish(self):
        self.state = "ending"
        self.audio.play("bell")

    def track_steps(self, moved, dt, running, cycle):
        dx,dz = moved
        distance = hypot(dx,dz)
        was_walking = self.walk
        self.walk = distance>.0001
        if self.walk:
            requested=int(floor(atan2(dz,dx)/(pi/4)+.5))%8
            if requested!=self.direction_request[0]:
                self.direction_request=(requested,self.time)
            reverse=(requested-self.dir8)%8==4
            if requested!=self.dir8 and (not was_walking or reverse or self.time-self.direction_request[1]>=.08):
                if reverse:
                    self.turn_at=self.time
                    self.brake_dir=self.dir8
                    if was_walking and (running or self.running) and self.state=="explore":
                        self.footfall(True)
                self.dir8=requested
            if not was_walking and self.time-self.stop_at>.22:
                self.stride=0.
            self.running=running
            old=self.stride
            self.stride+=distance/cycle*(.92 if self.recent_slope>.015 else 1.)
            if floor((old+.25)*2)!=floor((self.stride+.25)*2) and self.state=="explore":
                self.footfall(running or self.recent_slope<-.02)
        elif was_walking:
            self.stop_at=self.time
        desired=(dx/distance)*(.115 if running else .055) if self.walk else 0.
        self.step_lean+=(desired-self.step_lean)*(1.-exp(-dt*18.))

    def footfall(self,kick):
        x,z=self.pos
        ground=self.world.height(x,z)
        tile=self.world.cell(floor(x),floor(z))
        timber=(self.index==0 and abs(x-19.9)<1.25 and abs(z-23.5)<1.35 or
                self.index==3 and abs(x-10.5)<1.25 and abs(z-38.55)<1.3 or
                self.index==4 and abs(x-16.5)<4.8 and abs(z-24.5)<1.2)
        wet=ground<self.world.water_y+.04 or (self.index==0 and x>53.0)
        material="water" if wet else "wood" if timber else "stone" if tile and tile.kind==2 else "soil"
        self.audio.play("foot_"+material)
        point=np.array((x,ground+.035,z))
        if wet:self.effects.ripples.append((x,ground,z,self.time))
        if not self.reduced:
            self.effects.add_step(point, material, self.time, sprint=self.running or kick)
            if kick or wet:
                self.effects.burst("splash" if wet else "dust", point, point, self.time, .38)

    def move_explore(self, delta, keys):
        dx,dz = 0,0
        for k,(x,z) in MOVEMENT.items():
            if keys[k]:
                dx,dz = dx+x,dz+z
        length = hypot(dx,dz)
        old = self.pos.copy()
        running = bool(keys[pg.K_LSHIFT] or keys[pg.K_RSHIFT])
        if length:
            pace = (RUN_SPEED if running else WALK_SPEED)*delta/length
            self.try_step(dx*pace,dz*pace)
        cycle=RUN_CYCLE if running else WALK_CYCLE
        if dx and not dz:
            cycle=2.16 if running else 1.40
        self.recent_slope=self.world.height(*self.pos)-self.world.height(*old)
        displacement=self.pos-old
        speed=hypot(*displacement)
        lead=displacement*(.62/max(.001,speed)) if running and speed>.001 and not self.reduced else np.zeros(2)
        self.lookahead+=(lead-self.lookahead)*(1.-exp(-delta*5.4))
        if speed>.001:self.interaction_pose=None
        self.track_steps(displacement, delta, running, cycle)
        self.y += (self.world.height(*self.pos)-self.y)*(1-exp(-12*delta))
        if self.time >= self.autofight_after:
            for en in self.world.encounters:
                if en.key in ("temple","boss","guard") or not self.encounter_active(en):
                    self.alerts.pop(en.key, None)
                    continue
                ex, ez = en.x + .5, en.z + .5
                vx, vz = float(self.pos[0]) - ex, float(self.pos[1]) - ez
                dist = hypot(vx, vz)
                if dist < 1.32:
                    # Behind enemy facing -> Backstab Ambush!
                    inv = 1. / max(.01, dist)
                    dot = (vx * en.facing[0] + vz * en.facing[1]) * inv
                    ambush = dot < -.20 and self.alerts.get(en.key, 0.) < .65
                    self.alerts.pop(en.key, None)
                    self.encounter(en, ambush=ambush)
                    return
                if dist <= en.sight:
                    inv = 1. / max(.01, dist)
                    dot = (vx * en.facing[0] + vz * en.facing[1]) * inv
                    in_cone = dot > .20 or dist < 2.2
                    rate = (1.15 if dist < 2.5 else .62) if in_cone else -.45
                    level = max(0., min(1., self.alerts.get(en.key, 0.) + delta * rate))
                    if level > .02:
                        self.alerts[en.key] = level
                    else:
                        self.alerts.pop(en.key, None)
                    if level >= 1.0 and in_cone and not en.optional:
                        self.alerts.pop(en.key, None)
                        self.encounter(en, ambush=False)
                        return
                else:
                    old_alert = self.alerts.get(en.key, 0.)
                    if old_alert > 0:
                        rem = old_alert - delta * .75
                        if rem <= 0:
                            self.alerts.pop(en.key, None)
                        else:
                            self.alerts[en.key] = rem

    def try_step(self, dx, dz):
        old = self.pos.copy()
        for axis,amount in enumerate((dx,dz)):
            if not amount:
                continue
            p = self.pos.copy()
            p[axis] += amount
            new = int(p[0]//1),int(p[1]//1)
            tile = self.world.cell(*new)
            if not tile or not tile.walk or abs(tile.y-self.world.height(*self.pos)) > .62:
                continue
            # A small four-point footprint keeps the feet on narrow edges.
            if self.world.point_walkable(*p) and not self.actor_blocks(p):
                self.pos = p
        return bool(np.any(old!=self.pos))

    def patrols(self):
        return {3:.48,4:.68,5:1.45,6:.62} if self.index==3 else {}

    def resident_position(self,index,resident):
        _,x,z=resident
        extent=self.patrols().get(index,0.)
        return x+extent*sin(self.patrol_clocks[index]*.46+index*1.91),z

    def actor_blocks(self, point):
        for i,resident in enumerate(getattr(self.world,"residents",())):
            x,z=self.resident_position(i,resident)
            if hypot(x-point[0],z-point[1])<.43:return True
        for encounter in self.world.encounters:
            if not self.encounter_active(encounter):
                continue
            for i,kind in enumerate(encounter.enemies):
                if encounter.key=="boss" and kind!="boss":
                    continue
                x,z = encounter.scenery_position(i)
                if hypot(x-point[0],z-point[1]) < (.52 if kind=="boss" else .44):
                    return True
        return False

    def highlights(self):
        if not self.player_turn:
            return {},set(),set()
        if self.selected:
            return {}, self.battle.scope(self.selected), self.battle.area(self.selected,self.cursor)
        return self.battle.reachable(),set(),set()

    def choose_skill(self, key):
        if not self.player_turn:
            return
        b = self.battle
        if not b.available(key):
            if key == "ultimate":
                note = "尚未领悟万剑归宗" if not self.supplies.learned else "剑意尚未蓄满"
            elif key in ("heal","qi"):
                note = "当前用不上这件物品"
            else:
                note = "内力不足"
            self.toast_for(note,"red",1.6)
            return
        self.audio.play("tap")
        if key in ("heal","qi","rest"):
            self.do_action(b.cast(key,b.hero.cell))
            return
        self.selected = key
        valid = b.legal_targets(key)
        if valid:
            enemies = [u.cell for u in b.units[1:] if u.hp>0]
            self.cursor = min(valid,key=lambda cell:(min(distance(cell,p) for p in enemies),
                                                   distance(cell,b.hero.cell),cell))
        elif key == "sweep":
            self.cursor = next(iter(b.scope(key)),b.hero.cell)
        else:
            self.cursor = b.hero.cell
        if not valid:
            self.toast_for("当前范围没有敌人 · 可取消后移动","gold",1.75)

    def confirm_battle(self):
        if not self.player_turn or self.cursor is None:
            return
        if self.selected:
            action = self.battle.cast(self.selected,self.cursor)
            if action:
                self.do_action(action)
            else:
                self.toast_for("此格无法命中","red",1.45)
        else:
            move = self.battle.move(self.cursor)
            if move:
                self.do_action(move)
            elif self.cursor != self.battle.hero.cell:
                self.toast_for("此格不可达","red",1.45)

    def keyboard_cursor(self, key):
        if self.cursor is None:
            self.cursor = self.battle.hero.cell
        dx,dz = MOVEMENT[key]
        x,z = self.battle.origin
        cx,cz = self.cursor
        for i in range(1,5):
            p = cx+dx*i,cz+dz*i
            if not (x <= p[0] < x+9 and z <= p[1] < z+7):
                break
            if p in self.battle.tile_set:
                self.cursor = p
                break

    def cancel(self):
        if self.state=="battle" and self.selected:
            self.selected = None
            self.cursor = self.battle.hero.cell
        elif self.state in ("battle","explore","dialogue","crossing"):
            self.paused = not self.paused

    def cycle_xinfa(self):
        if len(self.supplies.xinfa_unlocked) <= 1:
            self.toast_for("当前仅习得【听竹诀】· 探索竹林/公所/行旅可悟更多心法", "gold", 2.4)
            return
        new_key = self.supplies.cycle_xinfa()
        xf = XINFA_BY_KEY[new_key]
        self.audio.play("tap")
        self.toast_for(f"心法切换：【{xf.name}】 · {xf.note}", "jade", 2.6)

    def key(self, key):
        if self.state=="overland":
            if key==pg.K_TAB:
                self.road_overview=not self.road_overview
            elif key in (pg.K_ESCAPE,pg.K_g):
                self.arrive(*self.departure)
            elif key == pg.K_q:
                self.cycle_xinfa()
            elif key in CONFIRM:
                road_ev = self.nearby_road_event()
                if road_ev is not None:
                    self.trigger_road_event(road_ev[1])
                    return
                near=min(SITES,key=lambda i:hypot(self.pos[0]-SITES[i][0]-.5,self.pos[1]-SITES[i][1]-.5))
                if self.road_target is not None and near==self.departure[0]:
                    self.walk_to_site(self.road_target)
                elif self.allowed_site(near):
                    self.walk_to_site(near)
            return
        if self.map_open:
            if key==pg.K_g:
                self.open_roads()
                return
            if key in (pg.K_TAB,pg.K_ESCAPE,pg.K_RETURN):
                self.map_open=self.paused=False
            return
        if key in (pg.K_TAB,pg.K_g) and self.state=="explore" and not self.paused:
            if key==pg.K_g:
                self.open_roads()
                return
            self.map_open=self.paused=True
            return
        if self.paused:
            if key in (pg.K_ESCAPE,pg.K_RETURN,pg.K_SPACE):
                self.paused = False
            elif key == pg.K_q:
                self.to_title()
            return
        if self.state == "title":
            if key in CONFIRM:
                self.begin()
            elif key == pg.K_ESCAPE:
                self.request_quit = True
        elif self.state == "dialogue":
            if key in CONFIRM:
                self.advance()
            elif key == pg.K_ESCAPE:
                self.cancel()
        elif self.state == "explore":
            if key in CONFIRM:
                self.interact()
            elif key == pg.K_q:
                self.cycle_xinfa()
            elif key == pg.K_ESCAPE:
                self.cancel()
        elif self.state == "crossing" and key == pg.K_ESCAPE:
            self.cancel()
        elif self.state == "battle":
            if key == pg.K_ESCAPE:
                self.cancel()
            elif key == pg.K_q:
                self.cycle_xinfa()
            elif self.player_turn:
                if key in MOVEMENT:
                    self.keyboard_cursor(key)
                elif key in SKILL_KEYS:
                    self.choose_skill(SKILL_KEYS[key])
                elif key in CONFIRM:
                    self.confirm_battle()
        elif self.state == "defeat":
            if key in CONFIRM:
                self.retry()
            elif key == pg.K_ESCAPE:
                self.to_title()
        elif self.state == "ending" and (key in CONFIRM or key == pg.K_ESCAPE):
            self.to_title()

    def to_title(self):
        self.reset()
        self.state = "title"
        self.camera.update((11.8,.25,14.8),1.,title=True,snap=True)
        self.audio.play("tap")

    def command(self, command):
        if command=="regional":
            self.key(pg.K_g)
        elif command=="xinfa":
            self.cycle_xinfa()
        elif isinstance(command,str) and command.startswith("road_"):
            self.trigger_road_event(command[5:])
        elif isinstance(command,str) and command.startswith("visit_"):
            self.walk_to_site(int(command[6:]))
        elif command=="map":
            self.key(pg.K_TAB)
        elif command == "start":
            self.begin()
        elif command == "resume_save":
            if load_game(self):
                self.audio.play("bell")
                self.toast_for("已读取江湖进度", "jade", 2.2)
            else:
                self.toast_for("暂无可用存档", "gold", 1.8)
        elif command == "save_game":
            if save_game(self, "slot1"):
                self.audio.play("tap")
                self.paused = False
                self.toast_for("江湖进度已保存", "jade", 2.2)
            else:
                self.toast_for("当前状态不可存档", "gold", 2.0)
        elif command == "load_game":
            if load_game(self):
                self.audio.play("bell")
                self.toast_for("已读取江湖进度", "jade", 2.2)
            else:
                self.toast_for("暂无可用存档", "gold", 1.8)
        elif command == "continue":
            self.paused = False
        elif command == "title":
            self.to_title()
        elif command == "quit":
            self.request_quit = True
        elif command == "retry":
            self.retry()
        elif command == "withdraw":
            self.withdraw()
        elif command == "dialogue":
            self.advance()
        elif command == "interact":
            self.interact()
        elif command in SKILL_BY_KEY:
            self.choose_skill(command)
        elif command == "mute":
            self.audio.muted = not self.audio.muted
            save_settings(self)
        elif command=="quality":
            self.fast_quality=not self.fast_quality
            self.toast_for("流畅画质" if self.fast_quality else "高画质")
            save_settings(self)
        elif command == "motion":
            self.reduced = not self.reduced
            save_settings(self)

    def select_mouse(self, point):
        if self.player_turn and not self.paused:
            cell = self.camera.pick(point,self.battle)
            if cell is not None:
                self.cursor = cell
                return True
        return False

    def do_action(self, action):
        if action is None:
            return
        self.selected = None
        start = xyz(self.world,action.origin,0.)
        dest = xyz(self.world,action.target,0.)
        travel = 0.
        if action.path:
            step = .085 if action.kind in ("dash","pierce","charge_hit","crash") else .205
            track = [start]+[xyz(self.world,p,0.) for p in action.path]
            travel = (len(track)-1)*step
            self.motions[action.actor] = Motion(track,self.time,step)
            direction = track[-1]-track[0]
            if abs(direction[0])>.1:
                self.poses[action.actor] = direction[0] < 0
        kind = action.kind
        if kind != "move":
            actual_start = xyz(self.world,action.path[-1],0.) if action.path else start
            angle = dest[0]-actual_start[0]
            if abs(angle) > .1:
                self.poses[action.actor] = angle < 0
            length = 3.05 if kind == "ultimate" else 1.07 if kind=="inferno" else .78 if kind in ("shatter","pierce","crash","horn") else .73
            begin = self.time+travel
            aim = self.battle.telegraph if kind=="omen" and not action.impact_area else action.impact_area
            points = tuple(xyz(self.world,p) for p in sorted(aim))
            if kind == "wave":
                a = np.sign(dest-actual_start)
                dest = actual_start+np.array((a[0]*3.08,0.,a[2]*3.08))
            pose=(kind,begin,begin+length,actual_start,dest)
            self.action_text = action.caption,begin+length
            if action.actor == "hero" and kind not in ("rest","heal","qi"):
                self.last_banner = (action.caption, begin, begin + min(1.05, length))
            self.done_at = begin+length
            self.events=[(begin,"pose",(action.actor,pose)),(begin,"vfx",(kind,start if kind in ("dash","pierce") else actual_start,dest,begin,length,points))]
            times={"wave":(.29,.43),"sweep":(.27,.46),"ultimate":(1.55,1.86,2.18,2.53)}.get(kind,(.29,))
            for i,t in enumerate(times):
                self.events.append((begin+t,"hit",(action,i,len(times))))
                if action.hits and kind in ("wave","dash","pierce","shatter","sweep","inferno","ultimate","crash"):
                    self.events.append((begin+t,"decal",(action,i)))
            ghosts={"strike":2,"dash":5,"pierce":6,"shatter":3,"sweep":3,"wave":2}.get(kind,0)
            for j in range(ghosts):
                when=self.time+(.04+max(travel,.29)*j/max(1,ghosts-1))
                self.events.append((when,"afterimage",action.actor))
            if kind in ("ultimate","inferno","dash","pierce","shatter","wave","crash"):
                self.events.append((begin+times[0]-.12,"camera",(actual_start,dest,kind)))
            self.events.sort(key=lambda e:e[0])
            self.after_action = "next"
            if kind in ("ultimate","omen","inferno","horn","crash"):
                self.audio.play("charge")
        else:
            self.done_at = self.time+max(.18,travel+.08)
            if action.hits:
                self.events=[(self.done_at-.05,"hit",(action,0,1))]
            self.after_action = "move" if action.actor=="hero" else "next"
            self.audio.play("step")

    def deliver(self, action, part=0, parts=1):
        if action.hits:
            landed=self.battle.resolve_hits(action,part,parts)
            if not landed:return
            self.audio.play("big" if action.kind in ("ultimate","inferno","crash","shatter") else "slash")
            for hit in landed:
                p = xyz(self.world,hit.cell,.52)
                tag_str = " ".join(hit.tags[:2])
                label = f"{hit.damage} {tag_str}" if tag_str else str(hit.damage)
                color = (242,161,110) if hit.key=="hero" else ((255,196,92) if ("背击" in hit.tags or "撞墙失衡" in hit.tags) else (255,232,166))
                self.effects.text.append(FlyText(label,tuple(p),self.time,color,part if parts>1 else 0))
                self.effects.burst("hit",p,p,self.time,.42)
                if hit.pushed_to is not None:
                    src_pt = xyz(self.world, action.target, 0.)
                    dst_pt = xyz(self.world, hit.pushed_to, 0.)
                    self.motions[hit.key] = Motion([src_pt, dst_pt], self.time, .18)
                direction=np.asarray(hit.cell,dtype="f4")-np.asarray(action.origin,dtype="f4")
                direction/=max(1.,hypot(*direction))
                self.reactions[hit.key]=(self.time,direction,hit.dead)
                self.hit_flash[hit.key] = self.time+.34
                if hit.dead:
                    self.hit_flash[hit.key] = self.time+.72
                    self.done_at=max(self.done_at,self.time+.70)
                    self.effects.burst("disperse",p,p,self.time+.37,.44)
            energy = 1. if action.kind in ("ultimate","inferno","crash") else .52 if action.kind in ("sweep","dash","pierce","shatter") else .15
            self.effects.impact_at(xyz(self.world,action.target,.12),self.time,energy)
            if not self.reduced:
                self.hit_pause = .045+.035*energy
        elif action.kind in ("rest","heal","qi"):
            self.audio.play("bell")
        elif action.kind != "move":
            self.audio.play("swing")

    def battle_update(self):
        while self.events and self.events[0][0]<=self.time:
            when,event,data=self.events.pop(0)
            if event=="pose":self.attacks[data[0]]=data[1]
            elif event=="hit":self.deliver(*data)
            elif event=="vfx":self.effects.burst(*data)
            elif event=="afterimage" and not self.reduced:
                actor=next(u for u in self.battle.units if u.key==data)
                pose=next((a for a in self.actors() if a.frame.startswith(actor.kind+"_")),None)
                if pose:self.effects.ghosts.append((pose,when))
            elif event=="decal":
                action,part=data
                for hit in action.hits:
                    p=xyz(self.world,hit.cell,.023+part*.002)
                    mark="scorch" if action.kind=="inferno" else "fracture" if action.kind=="ultimate" else "scar"
                    self.effects.burst(mark,p,p,when,7.+part*.4)
            elif event=="camera" and not self.reduced:
                self.camera_beat=(*data,when)
        if self.time < self.done_at or self.events:
            return
        if self.after_action:
            previous, self.after_action = self.after_action,""
            if self.battle.over:
                self.end_battle()
                return
            if previous == "next":
                self.battle.start_turn()
            self.cursor = self.battle.hero.cell
        if self.battle.active is not self.battle.hero:
            self.do_action(self.battle.run_enemy())

    def visual_position(self, key, cell):
        motion = self.motions.get(key)
        return motion.sample(self.time) if motion else xyz(self.world,cell,0.)

    def actors(self):
        if self.battle:
            output = []
            for u in self.battle.units:
                present = u.hp > 0 or self.hit_flash.get(u.key,0.) > self.time
                if not present:
                    continue
                p = self.visual_position(u.key,u.cell)
                size = 2.12 if u.kind=="boss" else 1.08 if u.kind=="boar" else .95 if u.kind=="wolf" else 1.64
                lean = 0.
                if u.kind == "hero":
                    variant = "cut0"
                elif u.stunned > 0:
                    variant = "hurt"
                elif u.charging:
                    variant = "charge" + str(int(self.time * 4) % 2)
                else:
                    variant = "blow0"
                flip=self.poses.get(u.key,u.facing[0]<0 if u.facing[0] else u.kind!="hero")
                motion = self.motions.get(u.key)
                if motion and self.time < motion.start+(len(motion.points)-1)*motion.step:
                    distance=motion.progress(self.time)
                    segment=min(int(distance),len(motion.points)-2)
                    direction=motion.points[segment+1]-motion.points[segment]
                    if abs(direction[0])>.1:
                        flip=direction[0]<0
                    phase=distance/WALK_CYCLE
                    if u.kind=="hero":
                        prefix="sidewalk" if abs(direction[0])>1.8*abs(direction[2]) else (
                            "reverse" if direction[2]<-.1 else "gait")
                        variant=prefix+str(int(phase*16)%16)
                    else:
                        variant="gait"+str(int(phase*12)%12)
                    if not self.reduced:
                        p[1]+=.025*(1.-cos(phase*4*pi))
                hit = self.hit_flash.get(u.key,0.)-self.time
                tint = (1.27,1.24,1.19) if hit>.18 else (1.,1.,1.)
                if hit>0:
                    variant = "react1" if u.kind=="hero" else "hurt"
                    if not self.reduced:
                        lean = .08*sin(min(1.,hit/.34)*pi)
                attack = self.attacks.get(u.key)
                if attack and attack[1] <= self.time <= attack[2]:
                    kind,start,end,origin,dest = attack
                    frac = (self.time-start)/(end-start)
                    if u.kind=="hero":
                        if kind in ("rest","heal","qi"):
                            frames=("cut0","summon1","react2","react2","react3")
                        else:
                            rear=dest[2]<origin[2]-.35
                            prefix=("summon" if kind=="ultimate" else "backcut" if rear
                                    else "circle" if kind=="sweep" else "cut")
                            # Keep blade extension aligned with the damage event.
                            impact=.60 if kind=="ultimate" else .29/(end-start)
                            peak=6 if kind=="ultimate" else 4
                            index=(int(frac/impact*peak) if frac<impact else
                                   peak+int((frac-impact)/(1.-impact)*(8-peak)))
                            frames=(prefix+str(min(7,index)),)
                        variant=frames[min(len(frames)-1,int(frac*len(frames)))]
                    else:
                        impact=.29/(end-start)
                        keyframe=int(frac/impact*3) if frac<impact else 3+int((frac-impact)/(1-impact)*3)
                        variant="blow"+str(min(5,keyframe))
                    if not self.reduced and kind in ("strike","cleave","bite","dash","pierce","shatter","charge_hit"):
                        thrust = ease((frac-.20)/.19)*(1.-ease((frac-.44)/.50))
                        p += (dest-origin)*(.37*thrust-.07*sin(pi*min(1.,frac/.23)))
                        lean = (.12 if dest[0]>=origin[0] else -.12)*thrust
                reaction=self.reactions.get(u.key)
                if reaction:
                    age=self.time-reaction[0]
                    if u.hp<=0 and u.kind!="hero":
                        variant="fall"+str(min(4,int(age/.13)))
                    elif age<.32 and u.kind!="hero":
                        variant="recoil"+str(min(2,int(age/.105)))
                    if age<.36 and not self.reduced:
                        p=p.copy()
                        p[[0,2]]+=reaction[1]*.18*sin(pi*age/.36)
                if attack and hit<=0 and u.hp>0 and attack[1]<=self.time<attack[2]:
                    kind,start,end,origin,dest=attack
                    t=(self.time-start)/(end-start)
                    if u.kind=="hero" and kind in ("strike","wave","dash","pierce","shatter"):
                        variant="combo"+str(min(11,int(t*12)))
                    elif u.kind!="hero" and t<.28:
                        variant="charge"+str(int(t>=.14))
                if not self.reduced:
                    size *= 1.+.017*sin(self.time*3.+p[0])
                opacity=1. if u.hp>0 or u.kind=="boss" else min(1.,max(0.,hit*4.))
                output.append(ActorView(f"{u.kind}_{variant}",*p,size,flip,opacity,tint,lean))
            return output
        if self.state=="title":
            x,z = 11.58,20.2
            return [ActorView("hero_backstand0",x,self.world.height(x,z),z,1.45)]
        x,z = self.pos
        phase=self.stride%1.
        settle=max(0.,self.time-self.stop_at)
        reversing=self.walk and self.running and self.time-self.turn_at<.12
        direction=self.brake_dir if reversing else self.dir8
        side=direction in (0,4)
        diagonal=direction%2==1
        rear=direction in (5,6,7)
        flip=direction in (3,4,5)
        prefix=("side" if side else "ne" if diagonal and rear else "se" if diagonal else "n" if rear else "s")
        if reversing:
            frame="hero_settle"+str(min(3,int((self.time-self.turn_at)/.03)))
        elif self.walk:
            count=16 if side or diagonal else 8
            frame="hero_"+prefix+("run" if self.running else "walk")+str(int(phase*count))
        elif side:
            frame="hero_settle"+str((4 if phase>=.5 else 0)+min(3,int(settle/.056)))
        elif diagonal:
            frame="hero_"+prefix+("stop"+str(min(3,int(settle/.05))) if settle<.20 else "idle"+str(int(self.time*3)%4))
        else:
            frame=("hero_backstand" if rear else "hero_stand")+str(int(self.time*2.8)%4)
        if self.interaction_pose and self.time-self.interaction_pose[1]<1.35:
            kind,begin=self.interaction_pose
            flip=self.pose_flip
            frame="hero_"+kind+str(min(5,int((self.time-begin)*7.5)))
        if self.state=="crossing":
            on_deck=.80<=self.crossing<4.8
            frame=("hero_riverwind" if on_deck else "hero_embark")+str(int(self.crossing*6)%4)
        jump = 0.062 * max(0.0, -sin(phase * 4.0 * pi)) if self.walk and self.running and not self.reduced else 0.0
        lean = self.step_lean + (.03 if self.recent_slope > .015 and self.walk else 0.) * (-1 if flip else 1)
        display = [ActorView(frame, x, self.y + jump, z, 1.58, flip, lean=0.0 if self.reduced else lean)]
        if self.boss_final is not None and self.index==1:display.append(self.boss_final)
        if self.index==5:
            display[0].size=1.36
            for key, (name, pos, role, _) in ROAD_EVENTS.items():
                rx, rz = pos[0] + .5, pos[1] + .5
                frame = f"{role}_breathe{int(self.time * 2.5) % 4}"
                display.append(ActorView(frame, rx, REGION.height(rx, rz), rz, 1.38, x < rx))
            return display
        core=[]
        if self.index==0:
            core=[("monk",43.7,self.world.height(43.7,20.65),20.65,1.54),
                  ("ferryman",19.4,self.world.height(19.4,23.4),23.4,1.50)]
        elif self.index==3:
            bx,by,bz=self.boat_position()
            core=[("boatwoman",bx-2.13,by+.46,bz+.21,1.60)]
        elif self.index==4:
            core=[("warden",26.1,self.world.height(26.1,14.8),14.8,1.68)]
        for role,px,py,pz,h in core:
            gap=hypot(x-px,z-pz)
            if gap>18:continue
            job=role=="boatwoman" and self.state=="crossing" or gap>2.2 and (self.time*.34+px)%3.<1.9
            prefix,count=("craft",5) if job else ("breathe",4)
            face,when=self.npc_turn.get(role,(False,-10.))
            want=x<px if gap<2.2 and abs(x-px)>.32 else face
            if want!=face:face,when=want,self.time
            self.npc_turn[role]=(face,when)
            age=min(1.,(self.time-when)/.18)
            flip=(not face) if age<.5 else face
            frame=f"{role}_{prefix}{int(self.time*(5 if job else 2.6)+pz)%count}"
            if role=="monk" and "monk" in self.used and self.state=="dialogue":
                frame="monk_letter"
            display.append(ActorView(frame,
                                     px,py,pz,h,flip,width=1.-.18*sin(pi*age)))
        if self.index in (0,3,6,7):
            for i,resident in enumerate(self.world.residents):
                role=resident[0]
                px,pz=self.resident_position(i,resident)
                if hypot(x-px,z-pz)>21:continue
                walking=i in self.patrols()
                clock=self.patrol_clocks[i] if walking else self.time
                angle=clock*.46+i*1.91
                if walking:
                    frame=role+"_stroll"+str(int((sin(angle)+1.)*12)%8)
                    face=cos(angle)<0
                else:
                    frame=role+"_craft"+str(int(clock*4.4+i*1.91)%6)
                    face=x<px if hypot(x-px,z-pz)<2.2 else i%2==0
                if not walking and role in ("vendor","weaver","innkeeper") and int(clock/3.+i)%2:
                    suffix = "_thread" if role=="weaver" else "_pour"
                    frame=role+suffix+str(int(clock*4+i)%4)
                display.append(ActorView(frame,px,self.world.height(px,pz),pz,1.41,face))
        for en in self.world.encounters:
            if not self.encounter_active(en):
                continue
            if hypot(x-en.x,z-en.z) > 16:
                continue
            alert = self.alerts.get(en.key, 0.)
            for i,kind in enumerate(en.enemies):
                if en.key=="boss" and kind!="boss":
                    continue
                px,pz = en.scenery_position(i)
                if not self.world.point_walkable(px,pz,.07):
                    continue
                size = 2.12 if kind=="boss" else 1.08 if kind=="boar" else .95 if kind=="wolf" else 1.64
                pose_frame = f"{kind}_charge{int(self.time*3)%2}" if alert >= .35 else f"{kind}_blow0"
                flip_face = (x < px) if alert >= .25 else (en.facing[0] < 0)
                display.append(ActorView(pose_frame,px,self.world.height(px,pz),pz,size,flip_face))
        return display

    def update(self, delta, keys):
        if not self.paused:
            if self.hit_pause > 0:
                hold = min(delta,self.hit_pause)
                self.hit_pause -= hold
                delta -= hold
            self.time += delta
            if not self.reduced and self.index in (0,2,3) and int(self.time*1.8)!=int((self.time-delta)*1.8):
                # Land rain and drifting leaves on actual water close to the camera.
                k=int(self.time*1.8)
                x=float(self.pos[0])+sin(k*7.3)*5.
                z=float(self.pos[1])+cos(k*3.7)*4.
                if self.world.height(x,z)<=self.world.water_y+.01:
                    self.effects.ripples.append((x,self.world.water_y,z,self.time))
            for i,extent in self.patrols().items():
                _,x,z=self.world.residents[i]
                next_x=x+extent*sin((self.patrol_clocks[i]+delta)*.46+i*1.91)
                if hypot(next_x-self.pos[0],z-self.pos[1])>=.43 and self.world.point_walkable(next_x,z,.19):
                    self.patrol_clocks[i]+=delta
            if self.bell_impact is not None and self.time>=self.bell_impact:
                self.audio.play("bell")
                p=xyz(self.world,(19,6),.4)
                self.effects.burst("resonance",p,p,self.time,3.)
                self.bell_rang=self.time
                self.bell_impact=None
            if self.state not in ("title","ending"):
                self.play_time += delta
            if self.state=="overland":
                self.road_update(delta,keys)
            elif self.state == "explore":
                self.move_explore(delta,keys)
            elif self.state == "crossing":
                self.sail(delta)
            elif self.state == "battle":
                self.battle_update()
            if self.index==0:
                dusk = 0. if self.state=="title" else min(.93,max(0.,(self.pos[0]-14)/28))
                self.dusk += (dusk-self.dusk)*(1-exp(-delta*1.38))
            elif self.index==3:
                if self.forced_night is not None:
                    dusk = .97 if self.forced_night else (.30 if self.north_bank else .23)
                else:
                    dusk=.97 if "ledger" in self.used else .30 if self.north_bank else .23
                self.dusk += (dusk-self.dusk)*(1-exp(-delta*1.6))
            self.effects.update(self.time,delta)
            closeup = 0.
            if self.state=="title":
                target = (11.8,.25,14.8)
            elif self.battle:
                en = self.battle.encounter
                target = (en.x+.45,self.world.height(en.x+.5,en.z+.5)+.68,en.z-.63)
                attack = self.attacks.get(self.battle.active.key) if self.battle.active else None
                if attack and attack[0] in ("ultimate","inferno") and attack[1] < self.time < attack[2] and not self.reduced:
                    _,start,end,source,dest = attack
                    closeup = sin(pi*(self.time-start)/(end-start))
                    midpoint = source*.5+dest*.5
                    target = np.asarray(target)*(1.-closeup*.60)+midpoint*closeup*.60
                if self.camera_beat and not self.reduced:
                    origin,dest,kind,when=self.camera_beat
                    t=(self.time-when)/(.95 if kind=="ultimate" else .52)
                    if 0.<=t<1.:
                        pulse=sin(t*pi)
                        closeup=max(closeup,pulse*.65)
                        target=np.asarray(target)*(1.-.16*pulse)+(.35*origin+.65*dest)*.16*pulse
            elif self.state=="ending":
                target = (39.7,.74,10.4)
            else:
                target = self.exploration_focus()
            if self.state=="explore":
                target=np.asarray(target)+np.array((self.lookahead[0],0.,self.lookahead[1]))
            if self.state=="overland" and self.road_overview:
                target=(40.,.8,23.)
            self.camera.update(target,delta,overview=self.state=="overland" and self.road_overview,
                               harbor=self.index==3,sailing=sin(pi*self.sailing_progress()) if self.state=="crossing" else 0.,
                               title=self.state=="title",ending=self.state=="ending",
                               battle=bool(self.battle),regional=self.state=="overland",indoor=getattr(self.world,"indoor",False),
                               time=self.time,shake=self.effects.shake,
                               motion=not self.reduced,closeup=closeup)
        self.audio.set_track(self.track,delta, quiet=self.paused)
