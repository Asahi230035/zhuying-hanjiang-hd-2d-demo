"""Turn order, pathfinding, directional combat, Xinfa passives, new enemies and range previews."""
from dataclasses import dataclass, field
import heapq
import math
import random


@dataclass(frozen=True)
class Profile:
    name: str
    hp: int
    attack: int
    defense: int
    speed: int
    movement: int
    reach: int = 1


PROFILES = {
    "hero": Profile("萧砚", 300, 58, 13, 14, 4),
    "wolf": Profile("灰狼", 57, 26, 4, 12, 3),
    "bandit": Profile("山匪", 83, 34, 8, 10, 3),
    "scout": Profile("山匪哨探", 76, 31, 6, 13, 4),
    "boar": Profile("侧谷野猪", 138, 44, 10, 9, 3),
    "cult": Profile("赤焰门弟子", 110, 38, 11, 11, 3, 2),
    "boss": Profile("厉千秋", 385, 53, 14, 11, 3),
    "merchant": Profile("游方百晓生", 135, 36, 10, 13, 3),
    "guest": Profile("云游剑客", 150, 40, 11, 13, 4),
}


@dataclass(frozen=True)
class Xinfa:
    key: str
    name: str
    short: str
    note: str
    icon_index: int  # index inside skills_extra.png (2, 3, 4)


XINFAS = (
    Xinfa("bamboo", "听竹诀", "听竹", "每回合自回 6 内力 · 侧击增伤 +10%", 2),
    Xinfa("moon", "寒潭映月功", "映月", "正面受击 -18% · 受击/调息额外 +8 剑意", 3),
    Xinfa("peak", "破岳剑意", "破岳", "背击/撞墙增伤 +20% · 破势附带破甲", 4),
)
XINFA_BY_KEY = {x.key: x for x in XINFAS}


@dataclass(frozen=True)
class Skill:
    key: str
    name: str
    note: str
    cost: int = 0
    multiplier: float = 1.
    unlockable: bool = False


SKILLS = (
    Skill("strike", "清风剑", "攻击相邻一格 · 无消耗"),
    Skill("wave", "流云斩", "直线三格 · 贯穿 · 20 内力", 20, 1.31),
    Skill("sweep", "回风扫叶", "周围八格 · 25 内力", 25, 1.10),
    Skill("dash", "踏雪无痕", "直线四格 · 突进 · 30 内力", 30, 1.60),
    Skill("ultimate", "万剑归宗", "四格内择一点 · 剑阵无视防御", 100, 2.85),
    Skill("rest", "调息", "回复 28 内力 · 减轻下一次伤害"),
    Skill("heal", "金疮药", "回复 120 气血"),
    Skill("qi", "回气丹", "回复 60 内力"),
    Skill("shatter", "破势剑", "相邻击退一格 · 撞墙失衡破防 · 18 内力", 18, 1.24, True),
    Skill("pierce", "惊鸿刺", "直线三格 · 穿身绕后必打背击 · 24 内力", 24, 1.36, True),
)
SKILL_BY_KEY = {s.key: s for s in SKILLS}
ADJACENT = ((1, 0), (0, 1), (-1, 0), (0, -1))
MAX_QI = 110


def add(cell, direction, steps=1):
    return cell[0] + direction[0] * steps, cell[1] + direction[1] * steps


def distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def cardinal_dir(src, dst):
    dx, dz = dst[0] - src[0], dst[1] - src[1]
    if abs(dx) >= abs(dz):
        return (1 if dx >= 0 else -1, 0)
    return (0, 1 if dz >= 0 else -1)


@dataclass
class Supplies:
    hp: int = 300
    qi: int = MAX_QI
    spirit: int = 0
    heals: int = 3
    pills: int = 2
    learned: bool = False
    xinfa: str = "bamboo"
    xinfa_unlocked: set = field(default_factory=lambda: {"bamboo"})
    skills_unlocked: set = field(default_factory=set)
    clues: set = field(default_factory=set)

    def copy(self):
        return Supplies(
            hp=self.hp, qi=self.qi, spirit=self.spirit,
            heals=self.heals, pills=self.pills, learned=self.learned,
            xinfa=self.xinfa,
            xinfa_unlocked=set(self.xinfa_unlocked),
            skills_unlocked=set(self.skills_unlocked),
            clues=set(self.clues),
        )

    def cycle_xinfa(self):
        order = [x.key for x in XINFAS if x.key in self.xinfa_unlocked]
        if len(order) <= 1:
            return self.xinfa
        idx = order.index(self.xinfa) if self.xinfa in order else 0
        self.xinfa = order[(idx + 1) % len(order)]
        return self.xinfa


@dataclass
class Unit:
    key: str
    kind: str
    cell: tuple
    hp: int
    ct: int = 0
    facing: tuple = (1, 0)
    stunned: int = 0
    broken: int = 0
    guarded: bool = False
    charging: str = ""
    rallied: int = 0

    @property
    def profile(self):
        return PROFILES[self.kind]


@dataclass
class Hit:
    key: str
    cell: tuple
    damage: int
    dead: bool = False
    tags: tuple = ()
    pushed_to: tuple = None


@dataclass
class Action:
    kind: str
    actor: str
    origin: tuple
    target: tuple
    path: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    caption: str = ""
    impact_area: set = field(default_factory=set)


class Battle:
    width = 9
    height = 7

    def __init__(self, world, encounter, supplies, player_pos, ambush=False):
        self.world = world
        self.encounter = encounter
        self.origin = encounter.x - 4, encounter.z - 3
        x, z = self.origin
        self.cells = tuple((i, j) for j in range(z, z + self.height)
                           for i in range(x, x + self.width) if world.walkable((i, j)))
        self.tile_set = set(self.cells)
        self.supplies = supplies
        self.ambush = ambush
        self.rng = random.Random(sum(ord(c) for c in encounter.key) + 204)
        self.turns = 0
        self.boss_moves = 0
        self.burns = {}
        self.telegraph = set()
        self.charge_lines = {}  # unit_key -> (direction, [cells...])
        self.guard = False
        self.moved = False
        self.active = None
        center = (encounter.x, encounter.z)
        player_cell = (int(player_pos[0]), int(player_pos[1]))
        desired = (encounter.x - 2, encounter.z + (1 if player_cell[1] > encounter.z else 0))
        spawn = min(self.cells, key=lambda p: (distance(p, desired), distance(p, player_cell)))
        if ambush:
            self.supplies.spirit = min(100, self.supplies.spirit + 25)
        self.hero = Unit("hero", "hero", spawn, supplies.hp, 100, facing=(1, 0))
        self.units = [self.hero]
        accessible = self.paths(spawn, 20)
        for i, kind in enumerate(encounter.enemies):
            spot = add(center, (1, 0), 2 if i == 0 else 0)
            if i:
                spot = add(spot, (0, -1), 2)
            used = self.blocked()
            available = [cell for cell in accessible if cell not in used] or [c for c in self.cells if c not in used]
            place = min(available, key=lambda p: (distance(p, spot), -distance(p, spawn)))
            init_ct = max(0, (18 + i * 9) - (18 if ambush else 0))
            u = Unit(str(i), kind, place, PROFILES[kind].hp, init_ct, facing=cardinal_dir(place, spawn))
            if kind in ("cult", "guest") and i == 0 and encounter.key in ("guard", "alley_spy", "inn_spar"):
                u.guarded = True
            self.units.append(u)
        self.start_turn()

    def blocked(self, exclude=None):
        return {u.cell for u in self.units if u.hp > 0 and u.key != exclude}

    def enemy(self, p):
        return next((u for u in self.units[1:] if u.hp > 0 and u.cell == p), None)

    @property
    def over(self):
        if self.hero.hp <= 0:
            return "defeat"
        if not any(u.hp > 0 for u in self.units[1:]):
            return "win"
        return ""

    def all_telegraphs(self):
        tiles = set(self.telegraph)
        for _, line in self.charge_lines.values():
            tiles.update(line)
        return tiles

    def paths(self, origin, budget, exclude=None):
        occupied = self.blocked(exclude)
        visited = {origin: (0, [])}
        heap = [(0, origin)]
        while heap:
            cost, cell = heapq.heappop(heap)
            if cost != visited[cell][0]:
                continue
            a = self.world.cell(*cell).y
            for step in ADJACENT:
                nxt = add(cell, step)
                if nxt in occupied or nxt not in self.tile_set:
                    continue
                change = abs(self.world.cell(*nxt).y - a)
                if change > .62:
                    continue
                price = cost + (2 if change > .24 else 1)
                if price <= budget and (nxt not in visited or price < visited[nxt][0]):
                    visited[nxt] = price, visited[cell][1] + [nxt]
                    heapq.heappush(heap, (price, nxt))
        return visited

    @staticmethod
    def next_index(units, charge):
        ticks = min(max(0, math.ceil((100 - charge[i]) / u.profile.speed))
                    for i, u in enumerate(units))
        for i, u in enumerate(units):
            charge[i] += ticks * u.profile.speed
        return max(range(len(units)), key=lambda i: (charge[i], units[i].profile.speed))

    def timeline(self, count=6):
        live = [u for u in self.units if u.hp > 0]
        if not live or self.over:
            return []
        charge = [u.ct for u in live]
        result = [self.active] if self.active in live else []
        for _ in range(count - len(result)):
            i = self.next_index(live, charge)
            result.append(live[i])
            charge[i] -= 100
        return result

    def start_turn(self):
        if self.over:
            self.active = None
            return
        live = [u for u in self.units if u.hp > 0]
        charge = [u.ct for u in live]
        i = self.next_index(live, charge)
        charge[i] -= 100
        for u, ct in zip(live, charge):
            u.ct = ct
        self.active = live[i]
        if self.active.broken > 0:
            self.active.broken -= 1
        if self.active.rallied > 0:
            self.active.rallied -= 1
        if self.active is self.hero:
            self.moved = False
            self.turns += 1
            self.burns = {p: n - 1 for p, n in self.burns.items() if n > 1}
            if self.supplies.xinfa == "bamboo":
                self.supplies.qi = min(MAX_QI, self.supplies.qi + 6)

    def reachable(self):
        return self.paths(self.hero.cell, self.hero.profile.movement, "hero") if not self.moved else {}

    def move(self, p):
        paths = self.reachable()
        if p not in paths or p == self.hero.cell:
            return None
        start = self.hero.cell
        if paths[p][1]:
            prev = paths[p][1][-2] if len(paths[p][1]) > 1 else start
            self.hero.facing = cardinal_dir(prev, p)
        self.hero.cell = p
        self.moved = True
        hits = [Hit("hero", p, 14, tags=("灼烧",))] if p in self.burns else []
        return Action("move", "hero", start, p, paths[p][1], hits=hits)

    def visible_skills(self):
        return [s for s in SKILLS if not s.unlockable or s.key in self.supplies.skills_unlocked]

    def available(self, key):
        skill = SKILL_BY_KEY[key]
        if skill.unlockable and key not in self.supplies.skills_unlocked:
            return False
        if key == "ultimate":
            return self.supplies.learned and self.supplies.spirit >= skill.cost
        if key == "heal":
            return self.supplies.heals > 0 and self.supplies.hp < self.hero.profile.hp
        if key == "qi":
            return self.supplies.pills > 0 and self.supplies.qi < MAX_QI
        return self.supplies.qi >= skill.cost

    def lines(self, amount, stop_on_unit=False):
        p = self.hero.cell
        result = []
        for d in ADJACENT:
            cells = []
            for i in range(1, amount + 1):
                tile = add(p, d, i)
                if tile not in self.tile_set:
                    break
                cells.append(tile)
                if stop_on_unit and self.enemy(tile):
                    break
            result.append(cells)
        return result

    def scope(self, key):
        p = self.hero.cell
        if key in ("strike", "shatter"):
            return {add(p, d) for d in ADJACENT} & self.tile_set
        if key == "wave":
            return {c for row in self.lines(3) for c in row}
        if key == "dash":
            return {c for row in self.lines(4, True) for c in row}
        if key == "pierce":
            return {c for row in self.lines(3, True) for c in row}
        if key == "sweep":
            return {c for c in self.cells if c != p and max(abs(c[0] - p[0]), abs(c[1] - p[1])) <= 1}
        if key == "ultimate":
            return {c for c in self.cells if distance(p, c) <= 4}
        return {p}

    def area(self, key, target):
        if target not in self.scope(key):
            return set()
        if key in ("strike", "dash", "shatter", "pierce"):
            return {target}
        if key == "wave":
            return set(next(row for row in self.lines(3) if target in row))
        if key == "sweep":
            return self.scope(key)
        if key == "ultimate":
            return {p for p in self.cells if distance(p, target) <= 2}
        return {self.hero.cell}

    def legal_targets(self, key):
        if key in ("rest", "heal", "qi"):
            return {self.hero.cell}
        return {tile for tile in self.scope(key) if any(self.enemy(p) for p in self.area(key, tile))}

    def attack_angle(self, attacker_cell, defender):
        """Return 'back', 'flank', or 'front' based on defender facing."""
        vx = attacker_cell[0] - defender.cell[0]
        vz = attacker_cell[1] - defender.cell[1]
        fx, fz = defender.facing
        dot = vx * fx + vz * fz
        if dot < 0:
            return "back"
        if dot == 0:
            return "flank"
        return "front"

    def preview_tags(self, skill_key, target_cell):
        """Return tactical labels ('背击', '侧击', '居高', '撞墙') for HUD preview."""
        enemy = self.enemy(target_cell)
        if not enemy:
            return []
        tags = []
        if skill_key == "pierce":
            tags.append("必背击")
        else:
            ang = self.attack_angle(self.hero.cell, enemy)
            if ang == "back":
                tags.append("背击")
            elif ang == "flank":
                tags.append("侧击")
        if self.world.cell(*self.hero.cell).y > self.world.cell(*enemy.cell).y + .18:
            tags.append("居高")
        if enemy.guarded and "背击" not in tags and "必背击" not in tags and "侧击" not in tags:
            tags.append("破架" if skill_key == "shatter" else "敌架招")
        if skill_key == "shatter":
            push_dir = cardinal_dir(self.hero.cell, enemy.cell)
            dest = add(enemy.cell, push_dir)
            if dest not in self.tile_set or dest in self.blocked(enemy.key):
                tags.append("撞墙失衡")
            else:
                tags.append("击退")
        return tags

    def resolve_hits(self, action, part=0, parts=1):
        landed = []
        for hit in action.hits:
            target = next(u for u in self.units if u.key == hit.key)
            if target.hp == 0:
                continue
            tags = list(hit.tags)
            if part == 0 and target is self.hero and self.guard:
                self.guard = False
                hit.damage = max(1, round(hit.damage * .58))
                if "护体" not in tags:
                    tags.append("护体")
            amount = (part + 1) * hit.damage // parts - part * hit.damage // parts
            if part == 0 and action.kind != "ultimate":
                gain = 12 if target is self.hero else 20
                if self.supplies.xinfa == "moon" and target is self.hero:
                    gain += 8
                if target is not self.hero and ("背击" in tags or "必背击" in tags):
                    gain += 10
                self.supplies.spirit = min(100, self.supplies.spirit + gain)
            if not amount:
                continue
            target.hp = max(0, target.hp - amount)
            hit.dead = target.hp == 0
            if hit.dead:
                self.charge_lines.pop(target.key, None)
            if target is self.hero:
                self.supplies.hp = target.hp
            landed.append(Hit(hit.key, hit.cell, amount, hit.dead, tuple(tags) if part == 0 else (), hit.pushed_to))
        return landed

    def attack_value(self, source, target, multiplier, ignore_defense=False, force_back=False, wall_crash=False):
        defense = 0 if ignore_defense else max(0, target.profile.defense - (5 if target.broken else 0))
        atk = source.profile.attack * (1.25 if source.rallied else 1.0)
        high = self.world.cell(*source.cell).y > self.world.cell(*target.cell).y + .18
        angle = "back" if force_back else self.attack_angle(source.cell, target)
        mult = 1.0
        tags = []
        if angle == "back":
            mult *= 1.30
            if source is self.hero and self.supplies.xinfa == "peak":
                mult *= 1.20
            tags.append("背击")
        elif angle == "flank":
            mult *= 1.15
            if source is self.hero and self.supplies.xinfa == "bamboo":
                mult *= 1.10
            tags.append("侧击")
        if high:
            mult *= 1.15
            tags.append("居高")
        if target.broken:
            mult *= 1.35
            tags.append("破防")
        if target.guarded and angle == "front" and not ignore_defense:
            mult *= 0.70
            tags.append("格挡")
        if target is self.hero and self.supplies.xinfa == "moon" and angle == "front":
            mult *= 0.82
        if wall_crash:
            mult *= (1.20 if source is self.hero and self.supplies.xinfa == "peak" else 1.0)
            tags.append("撞墙失衡")
        val = max(1, round((atk * multiplier - defense) * mult * self.rng.uniform(.96, 1.04)))
        if wall_crash:
            val += 22
        return val, tuple(tags)

    def cast(self, key, target):
        if not self.available(key) or target not in self.legal_targets(key):
            return None
        source, start = self.hero, self.hero.cell
        skill = SKILL_BY_KEY[key]
        action = Action(key, "hero", start, target, caption=skill.name)
        if key == "rest":
            self.supplies.qi = min(MAX_QI, self.supplies.qi + 28)
            if self.supplies.xinfa == "moon":
                self.supplies.spirit = min(100, self.supplies.spirit + 8)
            self.guard = True
        elif key == "heal":
            self.supplies.heals -= 1
            self.hero.hp = self.supplies.hp = min(self.hero.profile.hp, self.supplies.hp + 120)
        elif key == "qi":
            self.supplies.pills -= 1
            self.supplies.qi = min(MAX_QI, self.supplies.qi + 60)
        else:
            area = self.area(key, target)
            source.facing = cardinal_dir(start, target)
            if key == "ultimate":
                self.supplies.spirit = 0
                action.impact_area = area
            else:
                self.supplies.qi -= skill.cost
            if key == "dash":
                row = next(row for row in self.lines(4, True) if target in row)
                action.path = row[:row.index(target)]
                if action.path:
                    self.hero.cell = action.path[-1]
            elif key == "pierce":
                # Piercing dash passes behind the target cell if open, guaranteeing a backstab!
                row = next(row for row in self.lines(3, True) if target in row)
                d = cardinal_dir(start, target)
                behind = add(target, d)
                if behind in self.tile_set and behind not in self.blocked("hero"):
                    action.path = row + [behind]
                    self.hero.cell = behind
                    source.facing = (-d[0], -d[1])
                else:
                    action.path = row[:row.index(target)]
                    if action.path:
                        self.hero.cell = action.path[-1]
            for u in self.units[1:]:
                if u.hp > 0 and u.cell in area:
                    wall_crash = False
                    pushed_to = None
                    extra_tags = []
                    if key == "shatter":
                        # Breaks frontal guard & interrupts enemy charging/horn!
                        if u.guarded:
                            u.guarded = False
                            extra_tags.append("破架")
                        if u.charging:
                            u.charging = ""
                            self.charge_lines.pop(u.key, None)
                            extra_tags.append("打断")
                        if self.supplies.xinfa == "peak":
                            u.broken = max(u.broken, 2)
                        push_dir = cardinal_dir(start, u.cell)
                        dest = add(u.cell, push_dir)
                        if dest in self.tile_set and dest not in self.blocked(u.key):
                            u.cell = dest
                            pushed_to = dest
                        else:
                            wall_crash = True
                            u.stunned = max(u.stunned, 1)
                            u.broken = max(u.broken, 2)
                    elif key in ("dash", "pierce") and u.charging == "horn":
                        u.charging = ""
                        extra_tags.append("打断")
                    value, tags = self.attack_value(
                        source, u, skill.multiplier,
                        ignore_defense=(key == "ultimate"),
                        force_back=(key == "pierce"),
                        wall_crash=wall_crash,
                    )
                    merged = tuple(dict.fromkeys([*extra_tags, *tags]))
                    action.hits.append(Hit(u.key, u.cell, value, tags=merged, pushed_to=pushed_to))
        return action

    def can_attack(self, unit, tile):
        target = self.hero.cell
        dx, dz = abs(tile[0] - target[0]), abs(tile[1] - target[1])
        if unit.kind == "cult" and (dx == 0 or dz == 0) and 0 < dx + dz <= 2:
            return True
        return dx + dz == 1

    def _boar_line(self, origin, direction):
        line = []
        for step in range(1, 5):
            nxt = add(origin, direction, step)
            if nxt not in self.tile_set:
                break
            line.append(nxt)
        return line

    def run_enemy(self):
        u = self.active
        source = u.cell
        target = self.hero.cell
        # Stunned (e.g. crashed into a rock wall!) skips action and recovers balance
        if u.stunned > 0:
            u.stunned -= 1
            u.charging = ""
            self.charge_lines.pop(u.key, None)
            return Action("stun", u.key, source, source, caption=f"{u.profile.name} · 失衡眩晕")

        # 1. Wild Boar resolving telegraphed straight charge!
        if u.kind == "boar" and u.charging == "boar" and u.key in self.charge_lines:
            direction, line = self.charge_lines.pop(u.key)
            u.charging = ""
            u.facing = direction
            travel = []
            hit_hero = False
            crashed = False
            cur = source
            for step in range(1, 5):
                nxt = add(source, direction, step)
                if nxt == target:
                    hit_hero = True
                    break
                if nxt not in self.tile_set or (nxt in self.blocked(u.key) and nxt != target):
                    crashed = True
                    break
                travel.append(nxt)
                cur = nxt
            u.cell = cur
            hits = []
            if hit_hero:
                val, tags = self.attack_value(u, self.hero, 1.48)
                hits.append(Hit("hero", target, val, tags=tags))
                return Action("charge_hit", u.key, source, target, travel, hits, "野猪冲撞")
            if crashed:
                u.stunned = 1
                u.broken = 2
                hits.append(Hit(u.key, cur, 18, tags=("撞墙失衡", "破防")))
                return Action("crash", u.key, source, cur, travel, hits, "撞击石壁 · 失衡破防！")
            return Action("move", u.key, source, cur, travel, caption="野猪扑空")

        # 2. Bandit Scout resolving horn signal!
        if u.kind == "scout" and u.charging == "horn":
            u.charging = ""
            for ally in self.units[1:]:
                if ally.hp > 0:
                    ally.ct = min(98, ally.ct + 35)
                    ally.rallied = 2
            return Action("horn", u.key, source, source, caption="哨声示警 · 匪众提速增势！")

        is_boss = u.kind == "boss"
        enraged = is_boss and u.hp <= u.profile.hp / 2
        if is_boss:
            self.boss_moves += 1
        if is_boss and self.telegraph:
            action = Action("inferno", u.key, source, target, caption="烈焰斩")
            action.impact_area = self.telegraph.copy()
            for p in sorted(self.telegraph):
                if (p[0] + p[1]) % 2 == 0:
                    self.burns[p] = 3
            if target in self.telegraph:
                val, tags = self.attack_value(u, self.hero, 1.56)
                action.hits.append(Hit("hero", target, val, tags=tags))
            self.telegraph.clear()
            return action

        choices = self.paths(source, u.profile.movement, u.key)

        # Wild Boar winds up linear charge if aligned or close enough to align!
        if u.kind == "boar":
            aligned = [c for c in choices if (c[0] == target[0] or c[1] == target[1]) and 1 < distance(c, target) <= 4]
            if aligned:
                aim = min(aligned, key=lambda c: abs(distance(c, target) - 3))
                d = cardinal_dir(aim, target)
                line = self._boar_line(aim, d)
                u.cell = aim
                u.facing = d
                u.charging = "boar"
                self.charge_lines[u.key] = (d, line)
                act = Action("omen", u.key, source, target, choices[aim][1], caption="野猪刨地蓄力 · 侧移可诱其撞壁")
                act.impact_area = set(line)
                return act

        # Bandit Scout blows alarm horn on first open turn when allies are alive
        if u.kind == "scout" and self.turns <= 2 and not u.rallied and sum(a.hp > 0 for a in self.units[1:]) >= 2:
            # Step back to a vantage tile and prepare horn
            aim = max(choices, key=lambda c: (distance(c, target) <= 4, distance(c, target), self.world.cell(*c).y))
            u.cell = aim
            u.facing = cardinal_dir(aim, target)
            u.charging = "horn"
            return Action("omen", u.key, source, target, choices[aim][1], caption="哨探举哨示警 · 可先手打断")

        def evaluate(cell):
            cost, _ = choices[cell]
            return (14 * int(self.can_attack(u, cell)) - 1.9 * distance(cell, target)
                    + .65 * self.world.cell(*cell).y - .16 * cost - .4 * (cell in self.burns))

        aim = max(choices, key=evaluate)
        if is_boss and (self.boss_moves % (2 if enraged else 3) == 1):
            self.telegraph = {p for p in self.cells if max(abs(p[0] - target[0]),
                                                           abs(p[1] - target[1])) <= 1}
            if enraged:
                self.telegraph |= {p for p in self.cells if p[0] == target[0] and distance(p, target) == 2}
            u.cell = aim
            u.facing = cardinal_dir(aim, target)
            return Action("omen", u.key, source, target, choices[aim][1], caption="烈焰斩 · 下次行动释放")
        u.cell = aim
        u.facing = cardinal_dir(aim, target)
        if not self.can_attack(u, aim):
            return Action("move", u.key, source, aim, choices[aim][1])
        key = {
            "boss": "cleave", "cult": "palm", "wolf": "bite", "bandit": "cleave",
            "scout": "cleave", "boar": "bite", "merchant": "palm", "guest": "cleave",
        }[u.kind]
        title = {
            "boss": "劈山", "cult": "赤焰掌", "wolf": "扑咬", "bandit": "横刀",
            "scout": "疾刺", "boar": "獠牙顶撞", "merchant": "折扇点穴", "guest": "青萍一剑",
        }[u.kind]
        if u.kind == "cult":
            self.burns[target] = 2
        if u.kind in ("cult", "guest"):
            u.guarded = True
        gain = 1.2 if enraged else 1.
        val, tags = self.attack_value(u, self.hero, gain)
        hit = Hit("hero", target, val, tags=tags)
        return Action(key, u.key, source, target, choices[aim][1], [hit], title)
