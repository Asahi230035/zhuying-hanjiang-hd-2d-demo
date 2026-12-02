"""Narrative state, dialogues, world-space NPC bubbles, and event interactions."""
import json
from math import hypot

import numpy as np

from zhuying.engine.effects import AMBER, CYAN, xyz
from zhuying.gameplay.battle import Supplies
from zhuying.paths import DATA
from zhuying.world.maps import ALL_WORLDS, Encounter
from zhuying.world.region import ROAD_EVENTS

STORY = json.loads((DATA / "story.json").read_text(encoding="utf-8"))


class StoryMixin:
    """Mixin encapsulating dialogue progression, objectives, NPC bubbles, and world events."""

    def say(self, key, callback):
        self.story = STORY[key]
        self.story_i = 0
        self.callback = callback
        self.state = "dialogue"
        self.walk = False

    def advance(self):
        self.audio.play("tap")
        self.story_i += 1
        if self.story_i >= len(self.story):
            callback, self.callback = self.callback, None
            callback()

    def current_line(self):
        if self.state == "dialogue" and self.story_i < len(self.story):
            return self.story[self.story_i]
        return "", ""

    def story_target(self):
        if self.index == 6:
            return "exit_inn" if "ledger" in self.used else "ledger"
        if self.index == 3:
            if not self.north_bank:
                return "ferry"
            return "upland" if "ledger" in self.used else "enter_inn"
        if self.index == 4:
            if "guard" not in self.cleared:
                return "guard"
            return "boss" if self.supplies.learned else "stele"
        if "temple" not in self.cleared:
            return "temple"
        if "monk" not in self.used:
            return "monk"
        if "archive" not in self.used:
            return "archive"
        if "rubbing" not in self.used:
            return "rubbing"
        if "bell" not in self.used:
            return "bell"
        return "lake_boat" if 3 in self.visited else "pass"

    def objective(self):
        labels = {
            "temple": "沿湖岸向东，前往栖霞寺",
            "monk": "把师父的信交给了尘",
            "archive": "去寺东藏经廊查旧寺簿",
            "rubbing": "去雨院取下旧碑背面的拓本",
            "bell": "过水渠，敲响雨院铜钟",
            "pass": "出临溪水门，前往芦汀旧渡",
            "ferry": "到南岸木埠解缆",
            "lake_boat": "从听竹埠重返旧渡",
            "upland": "从北岸驿门上雁回残月",
            "enter_inn": "沿河上街，步入五柳客舍查渡册",
            "ledger": "在侧厢官案上翻看二十年前渡册",
            "exit_inn": "休整毕，推门回芦汀旧渡",
            "guard": "过悬桥与守隘人交涉，或探侧谷寻证",
            "stele": "过寒潭石梁，寻北岸剑碑悟剑",
            "boss": "前往古剑台，迎战厉千秋",
        }
        return labels[self.story_target()]

    def encounter_active(self, en):
        if en.key in self.cleared:
            return False
        if en.night_only and self.daylight > 0.45:
            return False
        return True

    def nearby_road_event(self):
        if self.state != "overland":
            return None
        best = None
        for key, (name, pos, _role, verb) in ROAD_EVENTS.items():
            gap = hypot(pos[0] + 0.5 - self.pos[0], pos[1] + 0.5 - self.pos[1])
            if gap <= 2.8 and (best is None or gap < best[0]):
                best = (gap, key, name, verb)
        return best

    def ambient_bubbles(self):
        """Return world-space ambient speech bubbles for nearby NPCs during exploration."""
        if self.state != "explore" or self.battle:
            return []
        px, pz = float(self.pos[0]), float(self.pos[1])
        night = self.world.night or (self.index == 3 and self.daylight < 0.45)
        bubbles = []

        def consider(x, z, text, h=1.88, radius=5.6):
            if hypot(x - px, z - pz) <= radius:
                bubbles.append(((x, self.world.height(x, z) + h, z), text))

        if self.index == 0:
            consider(19.4, 24.4, "阿芦如今在旧渡掌舵，那年多亏了那位背刀恩人。" if "boatman" in self.used else "小哥腕上的红绳……像极了二十年前那夜。")
            consider(25.5, 22.65, "南面竹林后径常有灰狼出没，绕桥走更稳当。")
            consider(43.7, 21.65, "东廊经柜与雨院铜钟就在东侧，莫忘了去拓碑叩钟。" if "monk" in self.used else "阿弥陀佛，施主请留步。")
        elif self.index == 3:
            consider(18.7, 27.0, "天色沉了，喝完这碗趁早收摊，东头货巷闹腾得很……" if night else "刚沏的明前茶！歇歇脚再顺石阶上街。")
            consider(36.4, 27.0, "夜里赤焰门的人老往河湾搬箱子，千万绕着走。" if night else "这批釉陶刚从南岸卸下来，当心脚下湿滑。")
            consider(58.6, 13.0, "二十年前的旧渡册如今暂存在五柳客舍侧厢案上。" if night else "查二十年前的渡册？直接推门进五柳客舍东侧官案便是。")
            consider(6.7, 41.1, "蔡家绳铺这截旧缆，当年系过七个娃娃的手腕。")
            consider(54.0, 19.6, "五柳客舍里既能歇脚切换昼夜，东侧官案还存着旧渡册。")
        elif self.index == 4:
            consider(24.8, 21.6, "北关已开，过寒潭石梁便是剑碑与古剑台，少侠保重。" if "guard" in self.cleared else "持械者止步！若有旧渡凭据，或可通融。")
        elif self.index == 6:
            consider(9.4, 5.8, "热茶在灶上温着，客官想挑灯待夜还是歇至天明，只管吩咐。")
            consider(14.4, 10.2, "雁回残月南边废哨侧谷有头黑野猪，撞上石壁便会失衡，阁下不妨一试。")
            consider(15.4, 6.2, "二十年前的渡册就在正案，东边书架暗格里还锁着一卷旧档。")
        return bubbles[:2]

    def nearby(self):
        options = []
        repeatable = (
            "incense", "pavilion", "ferry", "ferry_back", "enter_inn", "exit_inn",
            "enter_records", "exit_records", "inn_rest", "inn_time", "inn_guest",
            "back_lake", "back_temple", "back_bell", "back_market", "back_pass", "lake_boat",
        )
        for key, (name, p, verb) in self.world.events.items():
            if key == "lake_boat" and 3 not in self.visited:
                continue
            if (key == "ferry" and self.north_bank) or (key == "ferry_back" and not self.north_bank):
                continue
            if key in self.used and key not in repeatable:
                continue
            if key in ("guard", "temple") and key in self.cleared:
                continue
            if key == "monk" and "temple" not in self.cleared:
                continue
            gap = hypot(p[0] + 0.5 - self.pos[0], p[1] + 0.5 - self.pos[1])
            if gap <= 1.9 and key in ("ferry", "ferry_back"):
                approach = np.array((p[0] + 0.5, p[1] + 0.5)) - self.pos
                if any(not self.world.point_walkable(*(self.pos + t * approach))
                       for t in np.linspace(0.0, 1.0, 12)):
                    continue
            reach = 2.3 if key in ("monk", "guard", "boatman", "enter_inn", "enter_records", "exit_inn", "exit_records") else 1.9
            if gap <= reach:
                options.append((gap, key, name, verb))
        return min(options, default=None)

    def marker(self):
        if self.state not in ("explore", "dialogue") or self.battle:
            return None
        _, cell, _ = self.world.events[self.story_target()]
        if hypot(cell[0] + 0.5 - self.pos[0], cell[1] + 0.5 - self.pos[1]) > 11.0:
            return None
        return xyz(self.world, cell, 0.045), CYAN if self.index else AMBER

    def interact(self):
        near = self.nearby()
        if near is None:
            self.toast_for("沿右上角的指引前行", seconds=1.3)
            return
        _, key, _, _ = near
        self.audio.play("tap")
        poses = {
            "rubbing": "inspect", "ledger": "inspect", "archive": "inspect", "floodmark": "inspect",
            "stele": "inspect", "bell": "bell", "inn_rest": "meditate", "incense": "meditate",
            "secret_archive": "inspect", "roster_clue": "inspect", "smuggle_clue": "inspect",
            "relic_seven": "inspect", "xinfa_moon": "inspect", "skill_break": "inspect",
            "skill_pierce": "inspect", "inn_secret": "inspect",
        }
        if key in poses and (key not in ("bell", "rubbing") or key == self.story_target()):
            self.interaction_pose = (poses[key], self.time)
            cell = self.world.events[key][1]
            facing_x = cell[0] + 0.5 - float(self.pos[0])
            self.pose_flip = facing_x < 0 if abs(facing_x) > 0.15 else self.dir8 in (3, 4, 5)
        if key.startswith("chest"):
            self.used.add(key)
            self.supplies.heals += 1
            if key == "chest_cliff":
                self.supplies.pills += 1
            self.toast_for("获得 金疮药 × 1" if key != "chest_cliff" else "获得 金疮药 × 1、回气丹 × 1")
        elif key == "enter_inn":
            self.arrive(6, ALL_WORLDS[6].start, north=True, dusk=0.0)
        elif key == "exit_inn":
            dusk = 0.97 if (self.forced_night is True or (self.forced_night is None and "ledger" in self.used)) else 0.30
            self.arrive(3, (19.5, 15.5), north=True, dusk=dusk)
        elif key == "enter_records":
            self.arrive(7, ALL_WORLDS[7].start, north=True, dusk=0.0)
        elif key == "exit_records":
            dusk = 0.97 if (self.forced_night is True or (self.forced_night is None and "ledger" in self.used)) else 0.30
            self.arrive(3, (64.5, 14.5), north=True, dusk=dusk)
        elif key == "inn_rest":
            self.recover()
            self.toast_for("饮过一盏热茶，气血与内力尽复", "jade")
        elif key == "inn_time":
            currently_night = self.forced_night if self.forced_night is not None else ("ledger" in self.used)
            self.forced_night = not currently_night
            self.audio.play("bell")
            self.toast_for("挑灯待夜 · 芦汀旧渡已入夜色" if self.forced_night else "歇至天明 · 芦汀旧渡重见日光", "gold", 3.0)
        elif key == "inn_guest":
            if "inn_spar" not in self.cleared:
                enc = Encounter("inn_spar", 11, 8, ("guest",), optional=True)
                self.say("inn_guest", lambda: self.start_battle(enc))
            else:
                self.toast_for("青衫剑客抱拳：阁下剑法精进，雁回隘侧谷切记借石壁破野猪冲势。", "jade", 3.2)
        elif key == "inn_secret":
            self.used.add(key)
            self.supplies.clues.add("inn_ticket")
            self.supplies.pills += 1
            self.say("inn_secret", self.explore)
        elif key == "xinfa_moon":
            self.used.add(key)
            self.supplies.xinfa_unlocked.add("moon")
            self.supplies.xinfa = "moon"
            self.audio.play("bell")
            self.say("xinfa_moon", self.explore)
        elif key == "secret_archive":
            self.used.add(key)
            self.supplies.clues.add("secret_archive")
            self.supplies.xinfa_unlocked.add("peak")
            self.audio.play("bell")
            self.say("secret_archive", self.explore)
        elif key == "skill_break":
            self.used.add(key)
            self.supplies.skills_unlocked.add("shatter")
            self.audio.play("bell")
            self.say("skill_break", self.explore)
        elif key == "skill_pierce":
            self.used.add(key)
            self.supplies.skills_unlocked.add("pierce")
            self.audio.play("bell")
            self.say("skill_pierce", self.explore)
        elif key == "smuggle_clue":
            self.used.add(key)
            self.supplies.clues.add("smuggle_clue")
            self.say("smuggle_clue", self.explore)
        elif key == "roster_clue":
            self.used.add(key)
            self.supplies.clues.add("roster_clue")
            self.say("roster_clue", self.explore)
        elif key == "relic_seven":
            self.used.add(key)
            self.supplies.clues.add("relic_seven")
            self.audio.play("bell")
            self.say("relic_seven", self.explore)
        elif key == "boatman":
            self.used.add(key)
            self.supplies.clues.add("boatman")
            self.say("boatman", self.explore)
        elif key in ("ropes", "floodmark", "archive", "ledger"):
            if key == "archive" and "monk" not in self.used:
                self.toast_for("先去寺前找了尘")
                return
            self.used.add(key)
            if key in ("ropes", "floodmark"):
                self.supplies.clues.add(key)
            self.say(key, self.explore)
        elif key in ("incense", "pavilion"):
            if key == "incense":
                self.recover()
                self.toast_for("歇息片刻 · 气血与内力已复原", "jade")
            else:
                self.toast_for("风从湖面过，檐铃响了两声。")
            self.audio.play("bell")
        elif key == "monk":
            self.used.add("monk")
            self.say("monk", self.explore)
        elif key == "inn":
            self.recover()
            self.toast_for("饮过一盏热茶，气血与内力尽复", "jade")
        elif key in ("back_lake", "back_market", "lake_boat"):
            destinations = {
                "back_lake": (0, (20.5, 24.5)),
                "back_market": (3, (61.5, 11.5)),
                "lake_boat": (3, (5.5, 42.5)),
            }
            index, pos = destinations[key]
            if index in self.visited:
                self.open_roads(index, (pos, key == "back_market", None, None, None))
        elif key in ("rubbing", "bell", "pass"):
            if key == "rubbing" and "archive" not in self.used:
                self.toast_for(self.objective())
            elif key == "bell" and "rubbing" not in self.used:
                self.toast_for(self.objective())
            elif key == "pass":
                if "bell" not in self.used:
                    self.toast_for(self.objective())
                else:
                    self.depart(3, "第二章", "crossing", 0.55)
            else:
                self.used.add(key)
                if key == "bell":
                    self.bell_impact = self.time + 0.40
                self.say(key, self.explore)
                if key == "rubbing" and "boatman" in self.used:
                    self.story = self.story + STORY["bridge_witness"]
        elif key == "ferry_back" or (key == "ferry" and "ferry" in self.used):
            self.board_ferry()
        elif key == "ferry":
            self.say("ferryman_reply" if "boatman" in self.used else "ferry", self.board_ferry)
        elif key == "upland":
            if "ledger" in self.used:
                self.depart(4, "第三章", "mountain_pass", 1.0)
            else:
                self.toast_for(self.objective())
        elif key == "guard":
            if "roster_clue" in self.used:
                self.cleared.add("guard")
                self.say("guard_roster", self.explore)
            elif "boatman" in self.used:
                self.cleared.add("guard")
                self.say("guard_witness", self.explore)
            elif {"ropes", "floodmark"} <= self.used:
                self.cleared.add("guard")
                self.say("guard_river", self.explore)
            else:
                enc = self.world.encounters[0]
                self.say("guard_duel", lambda: self.start_battle(enc))
        elif key == "stele":
            if "guard" not in self.cleared:
                self.toast_for("先与守隘人交涉开道")
                return
            self.used.add(key)
            self.recover()
            self.supplies.learned = True
            self.supplies.spirit = 100
            p = xyz(self.world, self.world.events[key][1])
            self.effects.burst("stele", p, p, self.time, 2.6)
            self.audio.play("bell")
            self.say("stele", self.explore)
        elif key == "boss" and not self.supplies.learned:
            self.toast_for("寒潭以北还有一块剑碑，先去看看")
        elif key in ("temple", "boss"):
            enc = next(e for e in self.world.encounters if e.key == key)
            if key == "temple" and self.supplies.hp < 180:
                self.supplies.hp = 180
            self.encounter(enc)

    def trigger_road_event(self, key):
        if key not in ROAD_EVENTS:
            return
        self.audio.play("tap")
        if key == "merchant":
            if key not in self.road_cleared:
                self.road_cleared.add(key)
                self.supplies.heals += 1
                self.supplies.pills += 1
                self.supplies.xinfa_unlocked.add("peak")

                def after_merchant():
                    self.state = "overland"
                    self.toast_for("百晓生赠金疮药×1、回气丹×1，习得【破岳剑意】！", "gold", 3.4)

                self.say("road_merchant", after_merchant)
            else:
                self.toast_for("百晓生摇扇一笑：少侠珍重，雁回隘侧谷藏有剑谱残页。", "jade", 2.8)
        elif key == "wanderer":
            if key not in self.road_cleared:
                self.road_cleared.add(key)

                def after_wanderer():
                    self.supplies.spirit = min(100, self.supplies.spirit + 35)
                    self.supplies.heals += 1
                    self.state = "overland"
                    self.toast_for("路旁拆招得悟：剑意 +35，获赠金疮药 × 1！", "jade", 3.0)

                self.say("road_wanderer", after_wanderer)
            else:
                self.toast_for("云游剑客拱手：残月崖寒潭边尚有断桥遗物，少侠莫要错过。", "jade", 2.8)

    def recover(self):
        defaults = Supplies()
        self.supplies.hp, self.supplies.qi = defaults.hp, defaults.qi
