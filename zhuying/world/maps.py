"""World layout, collision, named anchors, authored scenery and encounter positions.

Consolidated 4-scene HD-2D architecture (3 wide-water outdoor dioramas + 1 indoor hall):
- Map 0: 听竹栖霞 (72x46, water_y=-0.52) — wide bamboo lake + Qixia Temple + Rain Bell Court
- Map 3: 芦汀旧渡 (78x48, water_y=-0.32) — wide river bay + ferry + night lantern market
- Map 6: 五柳客舍·堂内 (22x16, indoor=True) — warm candlelit inn & official ledger alcove
- Map 4: 雁回残月 (70x44, water_y=-0.18, night=True) — suspension pass + side valley + moonlit cold pool
"""
from dataclasses import dataclass
from math import floor, hypot, sin, cos, pi
import random

MOSS, EARTH, PAVING, WOOD, ROOF, PLASTER, CLIFF, SOLID = range(8)
# Landings and the passenger's clear deck position share one X coordinate.
FERRY_DECK_X = 1.83
FERRY_SOUTH = (10.5 - FERRY_DECK_X, 35.15)
FERRY_NORTH = (26.5 - FERRY_DECK_X, 32.87)
MOORED_SCALE = .59
SOUTH_APRON_Z = 37.55
NORTH_APRON_Z = 30.84
APRON_LENGTH = .84
PLANK_LENGTH = 1.12
PLANK_THICKNESS = .035
PLANK_DECK_Y = .445
PLANK_TIP_Y = .043


def apron_tip(north):
    return NORTH_APRON_Z + APRON_LENGTH if north else SOUTH_APRON_Z - APRON_LENGTH


def ferry_position(t):
    """Ease sideways into each berth; the long traverse stays out in the channel."""
    t = max(0., min(1., t))
    along = t * t * (3. - 2. * t)
    across = .12 * (1. - (1. - t) ** 3) + .88 * t ** 7
    return (FERRY_SOUTH[0] + (FERRY_NORTH[0] - FERRY_SOUTH[0]) * along,
            FERRY_SOUTH[1] + (FERRY_NORTH[1] - FERRY_SOUTH[1]) * across)


REGION_ORDER = (0, 3, 4)

ALTAR_SWORDS = ((-4.65, -3.7, 1.7), (4.17, -3.04, 1.22), (-4.53, 3.86, .94), (3.53, 4.02, 1.44))


@dataclass(frozen=True)
class Surface:
    y: float
    kind: int
    walk: bool = True


@dataclass(frozen=True)
class Prop:
    kind: str
    x: float
    z: float
    size: float
    yaw: float = 0.0


@dataclass(frozen=True)
class Encounter:
    key: str
    x: int
    z: int
    enemies: tuple
    intro: str = ""
    facing: tuple = (-1., 0.)
    sight: float = 4.2
    night_only: bool = False
    optional: bool = False

    def scenery_position(self, i):
        if self.key in ("temple", "boss"):
            return self.x + 2.05 + i * 1.26, self.z - .57 - i * .66
        if self.key == "boar_valley":
            return self.x + .5 + i * 1.4, self.z + .5
        return self.x + .55 + i * 1.62, self.z + .35 - i * .40


# Size across the actual eaves. Footing-only clearance misses overhanging branches.
ROOF_WIDTH = {"house": 5.0, "inn": 6.1, "records": 6.1, "ropeshop": 4.9, "gate": 5.35, "pavilion": 5.15,
              "bell": 4.65, "watchtower": 4.65, "temple": 7.8, "teahouse": 1.45, "moon_entry": 2.2,
              "herbshop": 1.62, "quay_shed": 5.75, "stall": 3.15, "kiln": 1.65, "watchshed": 3.2}


def crown_clearance(tree, building):
    w = ROOF_WIDTH[building.kind] * building.size
    dx, dz = tree.x - building.x, tree.z - building.z
    u = dx * cos(building.yaw) + dz * sin(building.yaw)
    v = -dx * sin(building.yaw) + dz * cos(building.yaw) + .07 * w
    radius = (.72 if tree.kind.startswith("cherry") else .38 if tree.kind == "bamboo" else .58) * tree.size
    return hypot(max(0., abs(u) - .53 * w), max(0., abs(v) - .33 * w)) - radius


class World:
    def __init__(self, index):
        self.index = index
        self.indoor = index == 6
        self.night = index == 4
        dims = {
            0: (72, 46),
            3: (78, 48),
            4: (70, 44),
            6: (22, 16),
        }
        waters = {0: -.52, 3: -.32, 4: -.18, 6: -8.}
        bottoms = {0: -1.6, 3: -2.0, 4: -2.6, 6: -8.}
        self.width, self.depth = dims[index]
        self.water_y = waters[index]
        self.bottom_y = bottoms[index]
        self.rng = random.Random(8021 + index)
        self.props = []
        self.deck_cells = set()
        self.residents = []
        self.cells = {}
        self.events = {}
        self.encounters = []
        self.anchors = {}
        builders = {
            0: self._lake_qixia,
            3: self._crossing,
            4: self._pass_mooncliff,
            6: self._inn_interior,
        }
        builders[index]()
        self._layout_gardens()
        self._grade_building_lots()
        self.blossoms = [p for p in self.props if p.kind in ("cherry", "cherry_young")]
        self._make_colliders()
        for key, (_, pos, _) in self.events.items():
            if not any(self.walkable((pos[0] + dx, pos[1] + dz))
                       for dx, dz in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))):
                raise ValueError(f"Event {key} in {self.name} lies outside interaction reach at {pos}")
        for encounter in self.encounters:
            if not self.walkable((encounter.x, encounter.z)):
                raise ValueError(f"Encounter {encounter.key} in {self.name} lies outside walking ground at {(encounter.x, encounter.z)}")

    def cell(self, x, z):
        return self.cells.get((x, z))

    def height(self, x, z):
        if self.index == 3 and (floor(x), floor(z)) in self.deck_cells:
            return self.stair_height(z)
        tile = self.cell(int(x // 1), int(z // 1))
        return tile.y if tile else self.water_y

    def walkable(self, cell):
        tile = self.cells.get(cell)
        return bool(tile and tile.walk and not self.collides(cell[0] + .5, cell[1] + .5, .11))

    def point_walkable(self, x, z, pad=.14):
        if self.collides(x, z, pad):
            return False
        return all(
            (tile := self.cell(floor(x + dx), floor(z + dz))) is not None and tile.walk
            for dx, dz in ((pad, 0), (-pad, 0), (0, pad), (0, -pad))
        )

    def collides(self, x, z, pad):
        matches = self.colliders.get((floor(x), floor(z)), ())
        return any((max(left - x, 0., x - right) ** 2 + max(near - z, 0., z - far) ** 2) <
                   (radius + pad) ** 2 for left, near, right, far, radius in matches)

    def _layout_gardens(self):
        """Courtyard and field plantings belong to a place, with open paths between them."""
        def garden(kind, x, z, w, d, gap, low, high):
            count_x, count_z = max(1, round(w / gap)), max(1, round(d / gap))
            for i in range(count_x):
                for j in range(count_z):
                    px = x + (i + .5) * w / count_x + self.rng.uniform(-.13, .13)
                    pz = z + (j + .5) * d / count_z + self.rng.uniform(-.13, .13)
                    if self.cell(floor(px), floor(pz)):
                        self._put(kind, px, pz, self.rng.uniform(low, high), self.rng.uniform(-.4, .4))

        if self.index == 0:
            self._put("dye_rack", 29.0, 18.35, 1.35)
            garden("tea_bush", 26.2, 11.4, 4.4, 1.2, .86, .48, .68)
            garden("aster", 15.5, 14.4, 1.8, .88, .73, .32, .54)
            garden("fernlog", 3.5, 21.8, 3.8, 1.3, 1.25, .43, .82)
            garden("fernlog", 10.5, 32.8, 4.5, 1.2, 1.35, .46, .78)
            garden("chrysanthemum", 34.0, 16.5, 2.1, .8, .69, .39, .68)
            garden("petalrock", 53.0, 26.5, 2.0, 1.2, .98, .36, .53)
            garden("silverreed", 57.5, 19.5, 1.5, 2.1, .74, .66, .96)
        elif self.index == 3:
            # West cherry garden, open walk, east residence: tree crowns keep a clean bay.
            self._fill(27, 4, 38, 14, 1.72, MOSS)
            self._fill(38, 4, 53, 15, 1.82, PAVING)
            self._fill(29, 11, 46, 13, 1.72, EARTH)
            self._fill(45, 13, 49, 17, 1.64, PAVING)
            self._put("garden_walk", 35.4, 10.75, 1.)
            self._put("moon_entry", 47.5, 14.05, 1.85)
            self._put("court_wall", 35.9, 14.05, 18.9)
            self._put("court_wall", 51.2, 14.05, 3.40)
            self._put("cherry", 32.35, 7.9, 4.50)
            self._put("cherry_young", 27.8, 5.6, 2.88)
            self._put("kiln", 56.6, 11.7, 1.58)
            self._put("herbshop", 56.8, 7.0, 2.0)
            self._put("dye_rack", 7.7, 43.0, 1.30)
            self._put("portload", 13.55, 41.15, 1.05)
            for x, z in ((15.2, 25.4), (40.9, 24.4), (49.4, 13.0), (65.2, 18.6), (71.5, 21.8), (66.4, 26.8)):
                self._put("cargo", x, z, .86)
            self._put("gardenbed", 59.8, 12.6, 1.0)
            garden("petalrock", 31.4, 7.7, 2.3, 1.4, 1.16, .43, .74)
            garden("chrysanthemum", 32.5, 13.65, 2.7, .7, .79, .39, .62)
            garden("silverreed", 6.4, 36.2, 2.4, 2.1, .80, .81, 1.18)
            garden("silverreed", 73.2, 27.5, 2.0, 1.8, .82, .78, 1.12)
            garden("aster", 15.5, 42.0, 3.2, 1.6, .79, .39, .64)
            self._put("cherry_young", 5.0, 45.2, 3.1)
        elif self.index == 4:
            garden("fernlog", 5.8, 22.8, 3.0, 1.4, 1.13, .51, .87)
            garden("fernlog", 21.0, 39.2, 3.8, 1.2, 1.25, .50, .82)
            garden("silverreed", 45.5, 17.8, 2.2, 1.6, .72, .62, .85)

    def _grade_building_lots(self):
        if self.indoor:
            return
        sizes = {"house": (2.12, 1.20), "inn": (2.59, 1.47), "ropeshop": (2.10, 1.19),
                 "records": (2.59, 1.47), "watchtower": (1.96, 1.12), "temple": (3.86, 2.34),
                 "teahouse": (.60, .35), "bell": (1.98, 1.13)}
        lots = []
        for prop in self.props:
            if prop.kind not in sizes:
                continue
            sx, sz = (v * prop.size for v in sizes[prop.kind])
            rx = abs(cos(prop.yaw)) * sx + abs(sin(prop.yaw)) * sz
            rz = abs(sin(prop.yaw)) * sx + abs(cos(prop.yaw)) * sz
            cell = self.cell(floor(prop.x), floor(prop.z))
            y = cell.y if cell else .16
            self._fill(floor(prop.x - rx), floor(prop.z - rz), floor(prop.x + rx) + 1,
                       floor(prop.z + rz) + 1, y, PAVING)
            lots.append((prop.x, prop.z, rx, rz))
        vegetation = {"grass", "shrub", "tuft", "ginkgo", "bamboo", "old_pine", "camphor", "tea_bush",
                      "cherry", "cherry_young", "petalrock", "fernlog", "chrysanthemum", "aster"}
        self.props = [p for p in self.props if p.kind not in vegetation or (
            self.cell(floor(p.x), floor(p.z)) and self.height(p.x, p.z) > self.water_y and
            not any(abs(p.x - x) < rx + .18 and abs(p.z - z) < rz + .19 for x, z, rx, rz in lots))]

        roofs = [p for p in self.props if p.kind in ROOF_WIDTH]
        trees = {"cherry", "cherry_young", "bamboo", "camphor", "old_pine", "willowtree", "pine", "ginkgo"}
        cleared = []
        for prop in self.props:
            if prop.kind in trees and any(crown_clearance(prop, b) < .65 for b in roofs):
                if prop.kind.startswith("cherry"):
                    raise ValueError(f"Cherry canopy overlaps the roof margin at {self.name} {(prop.x, prop.z)}")
                continue
            floor_plants = {"grass", "shrub", "tuft"}
            if prop.kind in floor_plants and self.cell(floor(prop.x), floor(prop.z)).kind in (EARTH, PAVING):
                continue
            cleared.append(prop)
        retained = []
        for tree in sorted((p for p in cleared if p.kind in trees),
                           key=lambda p: (not p.kind.startswith("cherry"), p.kind == "bamboo")):
            spacing = .21 if tree.kind == "bamboo" else .28
            if all(hypot(tree.x - q.x, tree.z - q.z) >= spacing * (tree.size + q.size) for q in retained):
                retained.append(tree)
        planted = set(retained)
        self.props = [p for p in cleared if p.kind not in trees or p in planted]

    def _make_colliders(self):
        self.colliders = {}

        def add(left, near, right, far, radius):
            shape = left, near, right, far, radius
            for i in range(floor(left - radius - .2), floor(right + radius + .2) + 1):
                for j in range(floor(near - radius - .2), floor(far + radius + .2) + 1):
                    self.colliders.setdefault((i, j), []).append(shape)

        def oriented_box(x, z, sx, sz, yaw, pad=.10):
            dx = abs(cos(yaw)) * sx + abs(sin(yaw)) * sz
            dz = abs(sin(yaw)) * sx + abs(cos(yaw)) * sz
            add(x - dx, z - dz, x + dx, z + dz, pad)

        def cylinder(x, z, r):
            add(x, z, x, z, r)

        rocks = {"stone": .42, "bamboo": .33, "ginkgo": .32, "pine": .22, "willowtree": .09, "old_pine": .09,
                 "lantern": .21, "ghost_lamp": .21, "chest": .42, "stele": .39,
                 "incense": .51, "monk": .25, "sword": .11, "bell": 1.05, "ferryman": .26, "warden": .26,
                 "cherry": .065, "cherry_young": .058}
        for p in self.props:
            x, z, s = p.x, p.z, p.size
            if p.kind in rocks:
                radius = rocks[p.kind] * s if p.kind not in ("bamboo", "ginkgo", "pine") else min(.48, .15 + s * .064)
                cylinder(x, z, radius)
            elif p.kind == "bridge":
                for side in (-1, 1):
                    xx = x + side * 1.37
                    add(xx, z - 3.8, xx, z + 3.8, .13)
            elif p.kind in ("dock", "landing"):
                for dx in (-1.09, 1.09):
                    for dz in (-1.1, .87):
                        cylinder(x + dx, z + dz, .12)
            elif p.kind == "ropebridge":
                for dz in (-1.19, 1.19):
                    add(x - 4.85, z + dz, x + 4.85, z + dz, .105)
            elif p.kind == "causeway":
                for side in (-1, 1):
                    zz = z + side * 1.35
                    add(x - 3.6, zz, x + 3.6, zz, .13)
            elif p.kind == "pavilion":
                add(x - 1.84, z - 1.49, x + 1.84, z + 1.51, .13)
            elif p.kind == "gate":
                width = 5.35 * s
                for u, v in ((-.19, .167), (.19, .167), (-.19, -.208), (.19, -.208), (-.43, .147), (.43, .147)):
                    dx, dz = u * width, v * width
                    cylinder(x + dx * cos(p.yaw) - dz * sin(p.yaw), z + dx * sin(p.yaw) + dz * cos(p.yaw), .13 * s)
            elif p.kind == "temple":
                add(x - 3.6 * s, z - 2.18 * s, x + 3.6 * s, z + 2.61 * s, .12)
            elif p.kind in ("wall", "teahouse", "fishrack"):
                width = s * (.79 if p.kind == "wall" else .58)
                add(x - width, z - .24, x + width, z + .22, .12)
            elif p.kind in ("house", "inn", "ropeshop", "watchtower"):
                half = {"house": 2.02, "inn": 2.48, "ropeshop": 1.99, "watchtower": 1.72}[p.kind] * s
                offset = -.165 * half
                oriented_box(x - offset * sin(p.yaw), z + offset * cos(p.yaw), half, half * .565, p.yaw, .12)
            elif p.kind == "stall":
                add(x - 1.08, z - .48, x + 1.08, z + .48, .1)
            elif p.kind == "records":
                add(x - 2.73 * s, z - 1.86 * s, x + 2.73 * s, z + 1.86 * s, .12)
            elif p.kind == "quay_shed":
                add(x - 2.2 * s, z - .77 * s, x + 2.2 * s, z + .68 * s, .08)
                add(x - 1.84 * s, z + .67 * s, x + 1.84 * s, z + 1.39 * s, .08)
            elif p.kind == "parasol":
                cylinder(x, z, .70 * s)
            elif p.kind == "moon_entry":
                width = 2.2 * s
                add(x - .50 * width, z - .13 * s, x - .14 * width, z + .13 * s, .05)
                add(x + .16 * width, z - .13 * s, x + .50 * width, z + .13 * s, .05)
            elif p.kind in ("cargo", "portload"):
                oriented_box(x, z, s * .70, s * .53, p.yaw)
            elif p.kind in ("dye_rack", "herbshop", "kiln", "gardenbed"):
                oriented_box(x, z, s * .47, s * .26, p.yaw)
            elif p.kind in ("teatable", "archives"):
                oriented_box(x, z, s * .72, s * .40, p.yaw, .08)
            elif p.kind == "watchshed":
                oriented_box(x, z, s * .34, s * .20, p.yaw, .08)
            elif p.kind in ("court_wall", "quay_wall"):
                add(x - s / 2, z - .12, x + s / 2, z + .12, .07)
            elif p.kind == "festoon":
                for dx in (-2.65, 2.65):
                    cylinder(x + dx, z, .10)
            elif p.kind == "altar":
                for dx in (-3.66, 3.66):
                    cylinder(x + dx, z - 1.83, .26)
                    cylinder(x + dx * .83, z - 2.96, .36)
                for dx, dz, _ in ALTAR_SWORDS:
                    cylinder(x + dx, z + dz, .21)

    def _fill(self, x1, z1, x2, z2, height, kind, walk=True):
        for z in range(z1, z2):
            for x in range(x1, x2):
                if 0 <= x < self.width and 0 <= z < self.depth:
                    self.cells[x, z] = Surface(height, kind, walk)

    def _put(self, kind, x, z, size, yaw=0.):
        self.props.append(Prop(kind, x, z, size, yaw))

    def _plant(self, rx, rz, n, kinds, height, skip):
        for _ in range(n):
            x, z = self.rng.uniform(*rx), self.rng.uniform(*rz)
            if not self.cell(int(x), int(z)) or skip(x, z):
                continue
            self._put(self.rng.choice(kinds), x, z, self.rng.uniform(*height),
                      self.rng.uniform(-.8, .8))

    def _lake_qixia(self):
        """Map 0 · 听竹栖霞 (72x46): >=42% open emerald lake + bamboo trail + Qixia Temple + Rain Bell Court."""
        self.start = (7.5, 25.5)
        self.name = "听竹栖霞"
        self.anchors = {
            "tea_stall": (25.2, 21.0), "ford": (6.5, 22.0),
            "bridge": (11.5, 19.4), "temple": (39.5, 13.5), "back_trail": (12.0, 31.5),
            "bell": (61.5, 11.5), "stele": (55.2, 22.5), "canal_bridge": (61.5, 17.5),
        }
        # Wide open western lake (x=3..28, z=4..24) & broad southern lake bay (z=35..45 & east z=30..45)
        for x in range(1, 52):
            bank = 24 + round(1.5 * sin(x * .29) + .6 * sin(x * .91))
            south_shore = 34 + round(1.2 * sin(x * .22))
            for z in range(2, 37):
                upland = x > 28 + sin(z * .4) * 1.8 and z < 30
                west = x < 3.4 + sin(z * .44) * 1.3 and z < 34
                far = z < 4.0 + sin(x * .34) * 1.2 and x < 48
                south_band = bank <= z <= south_shore and x < 28
                if south_band or upland or west or far:
                    h = .0
                    if x >= 28:
                        h = .22 * min(3, max(0, (x - 28) // 2))
                    if z > 30 or far:
                        h += .18
                    self.cells[x, z] = Surface(h, MOSS, z < 35 and x > 1 and x < 51)
        # Main lakeside road + shallow ford + bridge + bamboo forest back-trail
        self._fill(3, 24, 28, 28, 0.0, EARTH)
        self._fill(8, 21, 15, 26, 0.0, MOSS)
        self._fill(8, 22, 14, 26, .01, EARTH)
        self._fill(10, 15, 13, 23, .14, PAVING)
        self._fill(9, 14, 16, 18, .13, PAVING)
        self._fill(11, 11, 19, 17, .23, MOSS)
        self._fill(11, 12, 16, 16, .33, PAVING)
        # Bamboo forest back-trail looping behind the south ridge with hidden stone coffer
        self._fill(6, 28, 25, 34, .12, MOSS)
        self._fill(7, 30, 23, 33, .12, EARTH)
        self._fill(20, 27, 24, 32, .08, EARTH)
        # Shallow stepping-stone ford
        self._fill(5, 23, 8, 25, -.26, EARTH)
        self._fill(5, 21, 8, 23, self.water_y - .11, PAVING)
        self._put("bridge", 11.5, 19.4, 1.0)
        self._put("pavilion", 13.9, 13.95, 1.0)
        self._fill(22, 18, 29, 25, .05, MOSS)
        self._fill(23, 13, 30, 20, .12, MOSS)
        self._fill(22, 22, 29, 26, .06, EARTH)
        self._fill(24, 17, 31, 20, .12, EARTH)
        # Moored lake ferry with wide clear open water surrounding it
        self._put("ferry", 18.05, 19.55, 1.39)
        self._fill(19, 22, 21, 25, .06, EARTH)
        self._put("dock", 19.9, 23.5, 1.0)
        self._put("teahouse", 25.2, 21.0, 2.85)
        self._put("fishrack", 16.85, 25.3, 1.10)
        self._put("ferryman", 19.4, 24.4, 1.57)
        self._put("house", 25.4, 15.2, 1.00)
        self._put("ropeshop", 30.8, 16.8, .88)
        self._put("lantern", 8.85, 24.35, .75)
        self._put("lantern", 13.6, 22.5, .66)
        self._put("lantern", 18.2, 30.4, .76)

        # Qixia Temple high terrace (x=33..50, z=11..28)
        for x in range(26, 33):
            self._fill(x, 20, x + 1, 28, .11 * max(0, x - 26), PAVING)
        self._fill(33, 17, 46, 28, .66, PAVING)
        self._fill(35, 13, 44, 18, .66, PAVING, False)
        self._fill(43, 18, 52, 24, .66, PAVING)
        self._fill(36, 20, 43, 26, .66, PAVING)
        self._put("temple", 39.5, 13.5, 1.0)
        self._put("wall", 33.45, 15.1, 2.48)
        self._put("wall", 45.6, 14.6, 2.32)
        self._fill(32, 26, 43, 29, .66, PAVING)
        self._put("gate", 31.5, 24.0, .91, pi / 2)
        self._put("cherry", 48.2, 13.2, 4.35)
        self._put("camphor", 30.55, 18.4, 5.1)
        self._put("incense", 43.9, 24.25, .85)
        self._put("monk", 43.7, 21.65, 1.25)
        for x, z in [(33.2, 19.2), (39.8, 19.3), (33.35, 27.4), (44.65, 26.8),
                     (28.9, 23.4), (45.8, 18.35), (47.7, 20.15), (48.5, 21.75)]:
            self._put("lantern", x, z, 1.1)
        self._put("stele", 4.6, 24.4, .72)
        self._put("chest", 15.17, 16.65, .69)
        self._put("chest", 26.2, 28.2, .69)
        self._put("chest", 19.5, 32.4, .74)
        self._put("stone", 7.35, 21.65, 1.1)
        self._put("stone", 16.7, 18.2, .97)
        self._put("stone", 15.32, 23.65, 1.43)
        self._put("stone", 5.8, 27.9, .93)
        self._put("stone", 23.25, 22.6, 1.2)

        # East Archive Cloister + Rain Bell Court (x=49..69, z=7..28), overlooking open south lake & rain canal!
        for z in range(7, 28):
            for x in range(50, 70):
                # Rain canal runs open water across z=15..19, x=51..66 (bridged at x=60..63)
                canal = 15 <= z <= 19 and 51 <= x <= 66 and not (60 <= x <= 63)
                if not canal:
                    h = .66 if x < 54 else .48
                    self.cells[x, z] = Surface(h, MOSS)
        # Paved archive corridor connecting Temple -> Stele -> Bell Court -> East Watergate
        self._fill(48, 20, 56, 25, .66, PAVING)
        self._fill(54, 20, 68, 25, .48, PAVING)
        self._fill(60, 13, 63, 22, .48, PAVING)
        self._fill(58, 9, 65, 14, .52, PAVING)
        self._fill(65, 18, 69, 25, .48, PAVING)
        self._put("archives", 51.8, 19.4, 1.12)
        self._put("stele", 55.2, 22.5, .92)
        self._put("bell", 61.5, 11.5, 1.24)
        self._put("wall", 55.8, 10.6, 2.35)
        self._put("wall", 66.8, 10.6, 2.15)
        self._put("gate", 67.5, 21.5, .90, pi / 2)
        self._put("cherry", 53.5, 26.8, 4.0)
        self._put("old_pine", 56.8, 9.2, 4.5)
        self._put("old_pine", 66.2, 9.0, 4.6)
        self._put("forelantern", 58.2, 25.4, 1.32)
        self._put("forelantern", 64.8, 25.4, 1.32)
        for x, z in ((52.5, 24.4), (58.0, 21.0), (64.4, 21.0), (59.2, 13.8), (63.8, 13.8), (66.0, 19.2)):
            self._put("lantern", x, z, .98)

        rx, rz = (1, 33), (4, 34)
        self._plant(rx, rz, 140, ("bamboo",) * 3 + ("ginkgo",), (2.5, 6.4),
                    lambda x, z: (
                        14 < x < 27 and 17 < z or
                        4.8 < x < 18.3 and 11 < z < 29.5 or
                        6.0 < x < 24.5 and 28.5 < z < 34.2 or
                        18 < x < 34 and 22.0 < z < 28.5 or
                        x > 26 and 16 < z < 28.5))
        for x, z, h in [(4, 21, 6.0), (5.3, 22.0, 5.0), (8.8, 22.35, 3.73),
                        (7.9, 23.4, 3.18), (15.25, 21.9, 4.5), (15.5, 27.6, 3.65),
                        (4.4, 28.9, 4.65), (5.85, 33.4, 5.2),
                        (11.9, 33.8, 4.4), (27.9, 19.9, 5.4)]:
            self._put("bamboo", x, z, h, .2)
        self._plant((1.5, 69), (6, 34), 420, ("grass", "grass", "shrub", "tuft"),
                    (.25, .82), lambda x, z: self.cell(int(x), int(z)).kind in (PAVING, EARTH))
        self._plant((29, 51), (3, 29), 60, ("bamboo", "bamboo", "ginkgo"), (2.5, 5.8),
                    lambda x, z: 30 < x and 10 < z)
        for x in range(-18, 84, 4):
            z = self.rng.uniform(-22, -5)
            self._put("peak", x, z, self.rng.uniform(5, 16), self.rng.random() * 7)
        for x, z in [(28, 21), (29, 22), (30, 22), (31, 21), (29, 28)]:
            self._put("stone", x, z, self.rng.uniform(.8, 1.25))
        self.residents = [("vendor", 25.5, 22.65), ("traveller", 27.15, 24.1)]
        self.events = {
            "boatman": ("船家", (19, 25), "听船家说旧桥"),
            "lake_boat": ("听竹埠", (20, 23), "乘船去芦汀旧渡"),
            "pavilion": ("湖心亭", (13, 16), "眺望听竹湖"),
            "chest_lake": ("亭边木箱", (15, 16), "打开木箱"),
            "chest_path": ("竹径木箱", (26, 28), "打开木箱"),
            "xinfa_moon": ("竹林石匣", (19, 32), "翻阅寒潭映月残卷"),
            "temple": ("栖霞寺", (37, 23), "上前问话"),
            "monk": ("了尘", (43, 21), "递交师父的信"),
            "incense": ("香炉", (44, 24), "静坐调息"),
            "archive": ("东廊经柜", (51, 21), "核对旧寺簿"),
            "rubbing": ("旧功德碑", (55, 23), "拓下缺失的名字"),
            "bell": ("雨院铜钟", (61, 13), "试叩铜钟"),
            "pass": ("临溪水门", (67, 21), "下石阶去芦汀旧渡"),
        }
        self.encounters = [
            Encounter("wolves", 12, 31, ("wolf", "wolf"), facing=(-1., 0.), sight=3.8, optional=True),
            Encounter("bandits", 22, 25, ("bandit", "bandit"), "bandit", facing=(0., 1.), sight=2.4),
            Encounter("temple", 37, 23, ("cult", "bandit"), "temple", facing=(-1., 0.)),
        ]

    def _crossing(self):
        """Map 3 · 芦汀旧渡 (78x48): >=37% wide river bay + ferry + cherry courtyard + night lantern market."""
        self.name = "芦汀旧渡"
        self.start = (5.5, 42.5)
        self.anchors = {
            "sun_opening": (29.5, 23.2),
            "tea_stall": (19.8, 24.6),
            "stairs": (29.5, 23.5),
            "inn_door": (19.0, 15.0),
            "back_alley": (67.0, 22.0),
            "riverbend": (70.0, 28.0),
            "ferry_south": (10.5, 38.55),
            "ferry_north": (26.5, 29.5),
        }
        # Compact 78x48 wide river bay: south bank stops at x=33 so x=34..77 south of north shore is broad open water!
        for x in range(2, 75):
            if 13 <= x <= 45:
                north = 30
            elif x <= 62:
                north = 30 + round(.50 * sin(x * .24))
            else:
                north = 30 - min(2, (x - 62) // 6)
            south = 39 + round(1.1 * sin(x * .18))
            for z in range(2, 47):
                if z <= north:
                    h = .22 if z >= 22 else 1.58 if z >= 12 else 1.88
                    self.cells[x, z] = Surface(h, MOSS)
                elif z >= south and x <= 32:
                    self.cells[x, z] = Surface(.15, MOSS)
        # South bank working yard, ropeshop, dock
        self._fill(4, 41, 29, 45, .17, EARTH)
        self._fill(8, 38, 13, 44, .17, PAVING)
        self._fill(4, 38, 10, 42, .17, EARTH)
        for x in range(4, 14):
            for z in range(36, 40):
                tile = self.cell(x, z)
                if tile:
                    self.cells[x, z] = Surface(tile.y, PAVING, tile.walk)
        self._put("ropeshop", 4.05, 40.0, .92)
        self._put("house", 22.4, 44.0, .98)
        self._put("fishrack", 13.7, 39.1, 1.12)
        self._put("landing", 10.5, 38.55, 1.0)
        self._put("gangplank", 10.5, SOUTH_APRON_Z, 1.0, pi)
        self._put("lantern", 8.9, 38.8, .8)
        # North bank lower street (waterfront quay) + east riverfront promenade
        self._fill(13, 25, 45, 31, .22, PAVING)
        self._fill(19, 30, 34, 31, .22, PAVING)
        self._fill(8, 22, 45, 26, .22, PAVING)
        self._fill(45, 26, 73, 30, .22, PAVING)
        # North bank upper street + east back-alley freight lane
        self._fill(6, 12, 73, 22, 1.58, PAVING)
        for x0, x1 in ((25, 34), (43, 46), (63, 67)):
            for z in range(22, 26):
                h = self.stair_height(z + .5)
                self._fill(x0, z, x1, z + 1, h, PAVING)
                self.deck_cells.update((x, z) for x in range(x0, x1))
            self._put("quay_stairs", (x0 + x1) / 2, 23., x1 - x0)
        self._put("quayflower", 24.6, 21.7, 1.05)
        self._put("quayflower", 34.5, 21.7, 1.05)
        self._put("quay_wall", 16.5, 22.05, 17.)
        self._put("quay_wall", 38.5, 22.05, 9.)
        self._put("quay_wall", 54.5, 22.05, 17.)
        self._put("wall", 25., 13.4, 1.24)
        self._put("wall", 32., 13.3, 1.25)
        self._put("quay_edge", 29., 30.88, 32.)
        self._put("gangplank", 26.5, NORTH_APRON_Z, 1.)
        self._put("ferry", 15.40, 32.65, 1.40)
        self._put("ferry", 38.8, 32.94, 1.56)
        # Lower street stalls & upper street Jiangnan market frontage
        for kind, x, z, size in (
            ("quay_shed", 19.8, 24.6, 1.16), ("quay_shed", 36.95, 24.6, .96),
            ("parasol", 19.1, 18.6, 1.18), ("parasol", 15.3, 19.0, 1.04), ("parasol", 38.7, 18.2, 1.06),
            ("inn", 19.0, 12.5, 1.10), ("house", 43.0, 4.8, 1.13), ("teahouse", 10.4, 13., 2.50),
            ("gate", 61.5, 10.6, 1.08), ("watchtower", 67.8, 8.6, 1.00),
            ("ropeshop", 71.8, 12.4, .96), ("watchshed", 72.2, 20.6, 2.45),
            ("stall", 53.5, 18.2, .92), ("stall", 59.5, 18.5, .92),
        ):
            self._put(kind, x, z, size)
        self._put("house", 50.0, 7.95, .96, pi / 2)
        self._fill(58, 7, 65, 19, 1.58, PAVING)
        # Hidden alley martial chest (《破势剑》残页) & riverbend lookout stele
        self._put("chest", 71.4, 17.6, .72)
        self._put("stele", 70.2, 28.2, .82)
        for x, z, size in ((23.25, 20.35, 4.35), (35.3, 20.38, 4.5)):
            self._put("willowtree", x, z, size)
        for x, z in ((4.5, 11.), (13.0, 6.1), (25.1, 3.3), (57.8, 3.6), (72.5, 6.4),
                     (5., 45.2), (30.4, 42.4)):
            self._put("old_pine", x, z, 4.1)
        # Rich lantern pools along waterfront & upper market for night chiaroscuro + river reflections
        for x, z in ((15.7, 28.4), (38.9, 28.3), (24.2, 19.6), (34.8, 19.6),
                     (46.5, 15.2), (56.0, 13.5), (61.5, 13.4), (67.0, 16.4),
                     (70.5, 17.2), (55.0, 27.8), (64.0, 27.6), (71.0, 27.6)):
            self._put("lantern", x, z, .92)
        for x, z in ((46.3, 14.9), (56.4, 15.1)):
            self._put("festoon", x, z, 1.)
        for x, z in ((17.4, 30.2), (35.8, 30.2), (51.0, 20.8), (61.5, 20.8), (66.5, 29.2)):
            self._put("forelantern", x, z, 1.48)
        self._put("stele", 32.9, 27.1, .77)
        for x in (45., 48., 51., 54.):
            self._put("ruin_pier", x, 34.4, .91)
        for x in (46.5, 52.5):
            self._put("broken_arch", x, 34.4, 1.)
        for x, z in ((4.3, 32.6), (30.6, 35.8), (43.1, 36.5), (61.0, 35.0)):
            self._put("reeds", x, z, .94)
        self._plant((2, 74), (3, 45), 260, ("grass", "tuft", "shrub"), (.25, .68),
                    lambda x, z: self.cell(int(x), int(z)).kind != MOSS)
        self.residents = [
            ("weaver", 6.7, 41.1), ("vendor", 18.7, 27.0), ("scribe", 58.6, 13.0),
            ("vendor", 36.4, 27.0), ("weaver", 16.4, 17.4), ("scribe", 41., 15.6),
            ("traveller", 21.9, 28.3), ("scribe", 34.9, 27.75),
            ("traveller", 54.0, 19.6),
        ]
        self.events = {
            "ferry": ("南岸木埠", (10, 39), "解缆渡河"),
            "ropes": ("蔡家绳铺", (5, 41), "查看旧渡绳结"),
            "back_lake": ("下水客船", (4, 43), "乘船回听竹栖霞"),
            "ferry_back": ("北岸木埠", (26, 29), "渡回南岸"),
            "floodmark": ("水则碑", (33, 28), "查看当年水痕"),
            "enter_inn": ("五柳客舍", (19, 15), "推门入五柳客舍"),
            "skill_break": ("货巷暗箱", (71, 18), "翻看旧剑谱残页"),
            "smuggle_clue": ("河湾暗碑", (70, 28), "查勘河湾私货记号"),
            "upland": ("北岸驿门", (61, 10), "沿旧驿道上雁回残月"),
        }
        self.encounters = [
            Encounter("alley_spy", 67, 27, ("cult", "scout"), "alley_spy",
                      facing=(-1., 0.), sight=4.3, night_only=True, optional=True),
        ]

    @staticmethod
    def stair_height(z):
        return .22 + min(1., max(0., (26. - z) / 4.)) * 1.36

    def _pass_mooncliff(self):
        """Map 4 · 雁回残月 (70x44, night=True, water_y=-0.18): suspension pass + SE side valley + >=35% moonlit cold pool."""
        self.name = "雁回残月"
        self.start = (5.5, 25.5)
        self.anchors = {
            "bridge": (16.5, 24.5), "gate": (26.5, 17.5),
            "side_valley": (25.0, 36.0), "outpost": (38.0, 35.0),
            "pool": (46.0, 18.5), "stele": (44.0, 10.5),
            "altar": (55.5, 10.5), "broken_bridge": (61.5, 27.5),
        }
        # South-West entry cliff & pass terrace (z=15..29, x=1..33)
        for z in range(14, 30):
            for x in range(1, 34):
                west = ((x - 7) / 6.5) ** 2 + ((z - 25) / 6.0) ** 2 < 1. + .08 * sin(x + z)
                east = ((x - 27) / 7.5) ** 2 + ((z - 21) / 6.8) ** 2 < 1. + .08 * sin(z * 1.3)
                if west or east:
                    self.cells[x, z] = Surface(.25 if west else .75, CLIFF)
        self._fill(4, 23, 13, 27, .25, EARTH)
        for x in range(12, 22):
            height = .26 + (x - 12) * .052 - .23 * sin((x - 12) * pi / 9)
            self._fill(x, 23, x + 1, 26, height, PAVING)
            self.deck_cells.update((x, z) for z in range(23, 26))
        self._fill(21, 18, 28, 26, .75, EARTH)
        self._fill(23, 15, 31, 23, .81, PAVING)
        self._put("ropebridge", 16.5, 24.5, 1.0)
        self._put("gate", 26.5, 17.5, .96)
        self._put("watchtower", 32.0, 16.2, .84)
        self._put("warden", 24.8, 21.6, 1.65)
        for x in (23.2, 29.8):
            self._put("wall", x, 16.8, 1.75)

        # South-East Side Valley (侧谷绕道): west spur -> boar mud clearing -> watchshed outpost -> back switchback
        for z in range(27, 42):
            for x in range(7, 46):
                west_spur = 8 <= x <= 14 and 27 <= z <= 38
                boar_bowl = ((x - 24) / 10.0) ** 2 + ((z - 36) / 5.8) ** 2 < 1. + .07 * sin(x * .7 + z)
                outpost_ledge = ((x - 38) / 8.0) ** 2 + ((z - 35) / 5.8) ** 2 < 1. + .06 * cos(x + z)
                if west_spur or boar_bowl or outpost_ledge:
                    h = .30 if x < 15 else (.55 if x < 32 else .86)
                    self.cells[x, z] = Surface(h, CLIFF)
        self._fill(9, 26, 12, 37, .28, EARTH)
        self._fill(11, 34, 19, 38, .42, EARTH)
        self._fill(18, 33, 31, 40, .55, EARTH)
        self._fill(30, 33, 35, 38, .72, EARTH)
        self._fill(34, 32, 43, 39, .86, PAVING)
        for bz in (34.2, 35.8, 37.4, 38.8):
            self._put("stone", 29.6, bz, 1.0, bz)
        self._put("watchshed", 38.2, 33.4, 2.55)
        self._put("chest", 41.2, 34.4, .72)
        self._put("stele", 35.6, 33.8, .82)
        for z in range(19, 34):
            self._fill(40, z, 43, z + 1, .86, CLIFF)
            self._fill(41, z, 42, z + 1, .86, EARTH)
        self._fill(30, 19, 43, 22, .81, EARTH)

        # North-East Moonlit Cold Pool (寒潭映月) + Stone Causeway + Sword Stele + Ancient Sword Altar + Broken Bridge Ruin
        # Leave huge open moon pool water across x=31..68, z=15..25 and north/west borders!
        self._fill(25, 11, 33, 17, .76, PAVING)
        self._fill(32, 11, 40, 14, .48, PAVING)
        # Stone causeway spanning the wide moonlit cold pool (x=33..41, z=12.5)
        self._put("causeway", 36.5, 12.55, 1.0)
        # North cliff island holding Sword Stele & Ancient Sword Altar
        for z in range(4, 17):
            for x in range(39, 64):
                island = ((x - 51.5) / 12.5) ** 2 + ((z - 10.5) / 6.2) ** 2 + sin(x * .8 + z * .7) * .08 < 1.0
                if island:
                    self.cells[x, z] = Surface(.46 if x < 48 else .58, MOSS)
        self._fill(39, 10, 48, 15, .44, PAVING)
        self._fill(47, 7, 61, 15, .58, CLIFF)
        self._fill(49, 13, 56, 16, .48, PAVING)
        # East cliff walkway & Broken Bridge Ruin spur overlooking the wide cold pool
        self._fill(59, 12, 63, 25, .48, EARTH)
        self._fill(56, 24, 66, 31, .34, PAVING)
        self._put("ruin_pier", 65.8, 27.5, .92)
        self._put("broken_arch", 64.2, 27.5, .94)
        self._put("chest", 61.6, 26.8, .72)
        self._put("ghost_lamp", 59.0, 26.0, .94)
        self._put("ghost_lamp", 62.5, 29.0, .94)

        # Stele & Ancient Sword Altar
        self._put("stele", 44.0, 10.5, 1.35)
        self._put("altar", 55.5, 10.5, 1.0)
        self._put("chest", 9.6, 27.8, .66)
        # Warm camp/gate lanterns (south) vs cold cyan ghost lamps (north moon pool)
        for x, z in ((11.0, 24.0), (22.0, 23.8), (24.0, 19.6), (29.5, 19.6),
                     (11.0, 35.5), (21.5, 35.5), (35.5, 35.5), (41.0, 35.5)):
            self._put("lantern", x, z, 1.10)
        self._put("forelantern", 20.8, 26.2, 1.42)
        for x, z in ((31.5, 10.6), (34.0, 11.2), (38.5, 11.2), (41.5, 12.6),
                     (47.2, 8.8), (50.5, 14.4), (58.8, 8.8), (60.2, 14.4)):
            self._put("ghost_lamp", x, z, .95)
        for x, z, s in ((6.0, 21.8, 4.3), (22.0, 20.5, 4.1), (24.5, 13.0, 4.4),
                        (14.5, 32.5, 4.2), (23.5, 40.2, 4.5), (42.5, 38.2, 4.3),
                        (41.0, 7.2, 4.6), (61.5, 7.5, 5.2), (63.5, 17.5, 4.1)):
            self._put("old_pine", x, z, s)
        for _ in range(42):
            x, z = self.rng.uniform(41, 61), self.rng.uniform(6, 15)
            tile = self.cell(int(x), int(z))
            if not tile or (tile.kind is PAVING and x > 48):
                continue
            if tile.walk and tile.kind == MOSS:
                self._put("sword", x, z, self.rng.uniform(.52, 1.5), self.rng.random() * 6.3)
        self._plant((2, 65), (5, 40), 210, ("grass", "tuft", "shrub"), (.26, .70),
                    lambda x, z: self.cell(int(x), int(z)).kind != MOSS)
        for x in range(-12, 78, 5):
            self._put("peak", x, -4, self.rng.uniform(6., 16.))
        for x, z, s in [(-4, 18, 7), (16, 14, 5), (48, 24, 5), (52, 27, 4)]:
            self._put("spire", x, z, s)

        self.encounters = [
            Encounter("guard", 27, 21, ("cult", "bandit"), facing=(-1., 0.)),
            Encounter("boar_valley", 24, 36, ("boar",), "boar_intro", facing=(-1., 0.), sight=4.6, optional=True),
            Encounter("scout_ridge", 37, 36, ("scout", "bandit"), "scout_intro", facing=(-1., 0.), sight=4.8, optional=True),
            Encounter("scouts", 31, 13, ("cult", "scout"), "", facing=(-1., 0.), sight=3.8, optional=True),
            Encounter("boss", 54, 11, ("boss", "cult"), "boss", facing=(-1., 0.)),
        ]
        self.events = {
            "back_market": ("山脚驿道", (5, 25), "下山回芦汀旧渡"),
            "chest_cliff": ("破损木箱", (10, 27), "打开木箱"),
            "guard": ("守隘弟子", (26, 22), "请守隘人开关"),
            "roster_clue": ("旧哨棚桌案", (36, 34), "拾取守军换防排班表"),
            "skill_pierce": ("峭壁暗匣", (41, 34), "研读惊鸿刺剑谱"),
            "stele": ("寒潭剑碑", (44, 11), "读碑文悟剑"),
            "relic_seven": ("断桥遗匣", (61, 27), "拾取断桥旧物"),
            "boss": ("古剑台", (54, 11), "迎战厉千秋"),
        }

    def _inn_interior(self):
        """Map 6 · 五柳客舍·堂内 (22x16, indoor=True): merges Inn Hall + Official Ledger Alcove."""
        self.name = "五柳客舍·堂内"
        self.start = (11.5, 12.5)
        self.anchors = {"door": (11.0, 13.0), "counter": (11.0, 4.5), "desk": (16.0, 4.6)}
        self._fill(3, 3, 19, 14, .10, WOOD)
        self._fill(9, 12, 13, 14, .10, PAVING)
        self._fill(13, 4, 18, 8, .12, PAVING)
        # Candlelit wooden tea tables, central counter + east official archive alcove, warm hanging lamps
        self._put("teatable", 6.8, 8.4, 1.30)
        self._put("teatable", 14.6, 8.8, 1.28)
        self._put("archives", 10.6, 4.4, 1.18)
        self._put("archives", 16.4, 4.6, 1.24)
        self._put("chest", 5.2, 5.2, .68)
        self._put("forelantern", 6.2, 13.2, 1.25)
        self._put("forelantern", 15.8, 13.2, 1.25)
        self.residents = [
            ("innkeeper", 9.4, 5.8),
            ("guest", 14.4, 10.2),
            ("traveller", 6.6, 9.8),
            ("scribe", 15.4, 6.2),
        ]
        self.events = {
            "inn_rest": ("茶灶热茶", (9, 6), "饮茶歇脚（回复气血内力）"),
            "inn_time": ("窗畔油灯", (6, 6), "歇息至入夜 / 候至天明"),
            "inn_guest": ("青衫剑客", (14, 10), "与茶客攀谈 / 切磋"),
            "inn_secret": ("厢房暗匣", (5, 6), "查看旧渡船票与账条"),
            "ledger": ("渡册官案", (11, 6), "翻看二十年前渡册"),
            "secret_archive": ("暗格旧档", (16, 6), "细查暗格私货密档"),
            "exit_inn": ("客舍大门", (11, 13), "推门回芦汀旧渡"),
        }


WORLDS = {i: World(i) for i in (0, 3, 4)}
INTERIORS = {6: World(6)}
ALL_WORLDS = {**WORLDS, **INTERIORS}
