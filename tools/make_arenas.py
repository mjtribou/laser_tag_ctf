#!/usr/bin/env python3
"""Build the arenas in configs/maps.

    python tools/make_arenas.py             # all of them
    python tools/make_arenas.py reactor     # just one

Each arena is a function that places blocks on a 1 m grid. Everything is added
twice, the second time turned half way around, so both teams get the same arena.
Red is on the left (negative x). Heights are floor levels: a block from z=0 to
z=1 is stood on at 1. What players can do, for spacing things out:
  - hop up 1 block, and jump gaps of up to 3 empty blocks
  - launch pads reach speed * speed / 19.6 metres up (10 -> 5.1, 13 -> 8.6)
"""
from __future__ import annotations

import json
import math
import random
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.map_gen import load_from_file
from game.surface_nav import SurfaceNav
from tools.nav_graph_builder import build_nav_graph
from world.box_merge import merge_voxels

MAPS = ROOT / "configs" / "maps"
FLOOR, PANEL, TECH, CRATE = 0, 1, 2, 3  # block looks, see "cube_atlas" in configs/defaults.json
MAX_NAV_NODES = 110


class Arena:
    def __init__(self, name: str, about: str, base: Tuple[float, float, float], flag: Tuple[float, float, float]) -> None:
        self.name, self.about, self.base, self.flag = name, about, base, flag
        self.cells: Dict[Tuple[int, int, int], int] = {}
        self.pads: List[dict] = []
        self.portals: List[dict] = []

    # ---------- Blocks ----------
    def _put(self, x: int, y: int, z: int, look) -> None:
        for cell in ((x, y, z), (-1 - x, -1 - y, z)):
            if look is None:
                self.cells.pop(cell, None)
            else:
                self.cells[cell] = look

    def box(self, x0, x1, y0, y1, z0, z1, look=PANEL) -> None:
        """Fill a box. The end coordinates are not included; look None carves air."""
        for x in range(x0, x1):
            for y in range(y0, y1):
                for z in range(z0, z1):
                    self._put(x, y, z, look)

    def where(self, inside: Callable[[float, float], bool], z0, z1, look=PANEL, reach=50) -> None:
        """Fill every column whose middle satisfies ``inside``."""
        for x in range(-reach, reach):
            for y in range(-reach, reach):
                if inside(x + 0.5, y + 0.5):
                    for z in range(z0, z1):
                        self._put(x, y, z, look)

    def disc(self, cx, cy, r0, r1, z0, z1, look=PANEL) -> None:
        self.where(lambda x, y: r0 <= math.hypot(x - cx, y - cy) < r1, z0, z1, look)

    def line(self, ax, ay, bx, by, width, z0, z1, look=PANEL) -> None:
        """A straight wall at any angle."""
        dx, dy = bx - ax, by - ay

        def inside(x, y):
            t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
            return math.hypot(x - ax - dx * t, y - ay - dy * t) < width / 2

        self.where(inside, z0, z1, look)

    def stairs(self, x, y, dx, dy, width, z, steps, look=FLOOR, depth=2) -> None:
        """Steps starting at (x, y) and climbing towards (dx, dy); ``width`` runs across."""
        for i in range(steps * depth):
            for w in range(width):
                cx, cy = x + dx * i + abs(dy) * w, y + dy * i + abs(dx) * w
                self.box(cx, cx + 1, cy, cy + 1, z, z + i // depth + 1, look)

    # ---------- Features ----------
    def pad(self, x: int, y: int, z: int, speed: float) -> None:
        for px, py in ((x + 0.5, y + 0.5), (-x - 0.5, -y - 0.5)):
            self.pads.append({"pos": [px, py, z], "speed": speed})

    def portal(self, a: Tuple[int, int, int], b: Tuple[int, int, int]) -> None:
        ends = [(x + 0.5, y + 0.5, z) for x, y, z in (a, b)]
        turned = [(-x, -y, z) for x, y, z in ends]
        self.portals.append({"a": list(ends[0]), "b": list(ends[1])})
        if set(turned) != set(ends):
            self.portals.append({"a": list(turned[0]), "b": list(turned[1])})

    # ---------- Output ----------
    def to_dict(self) -> dict:
        blocks = []
        for look in sorted(set(self.cells.values())):
            for low, high in merge_voxels(c for c, v in self.cells.items() if v == look):
                size = [h - l for l, h in zip(low, high)]
                blocks.append({"pos": [l + s / 2 for l, s in zip(low, size)], "size": size, "box_type": look})
        reach = [2 * max(max(c[i] + 1, -c[i]) for c in self.cells) for i in (0, 1)]
        bx, by, bz = self.base
        return {
            "version": 1, "name": self.name, "about": self.about, "bounds": reach, "cube_size": 1, "agent_radius": 0.5,
            "red_base": [bx, by, bz], "blue_base": [-bx, -by, bz], "neutral_flag_stand": list(self.flag),
            "pads": self.pads, "portals": self.portals, "blocks": blocks,
        }


# ---------- Arenas ----------
def reactor() -> Arena:
    a = Arena(
        "Reactor",
        "A ring of nothing surrounds the core. Cross a bridge, hop the stepping stones, or drop through the roof.",
        base=(-28, 0, 0), flag=(0, 0, 1),
    )
    a.disc(0, 0, 0, 33, -2, 0, FLOOR)
    a.disc(0, 0, 32, 33, 0, 3, PANEL)  # rim
    a.disc(0, 0, 7, 12, -2, 0, None)  # the drop
    a.box(-13, -6, -2, 2, -1, 0, TECH)  # bridges
    a.box(-1, 1, 6, 13, -1, 0, TECH)
    for sx in (-1, 1):  # stepping stones on the diagonals
        a.disc(6.7 * sx, 6.7, 0, 1.6, -2, 0, CRATE)
    a.disc(0, 0, 0, 3, 0, 1, TECH)  # flag plinth
    for sx in (-1, 1):
        a.box(4 * sx - (sx < 0), 4 * sx + 1 + (sx > 0), 3, 5, 0, 5, TECH)  # core pillars
    a.disc(0, 0, 1.9, 6.2, 4, 5, PANEL)  # roof with a way in
    a.disc(0, 0, 18, 21, 4, 5, FLOOR)  # catwalk, and beams from it to the roof
    a.box(-1, 1, 6, 19, 4, 5, TECH)
    for turn in range(8):
        angle = math.radians(22.5 + 45 * turn)
        a.disc(19.5 * math.cos(angle), 19.5 * math.sin(angle), 0, 1.2, 0, 4, TECH)
    a.stairs(-2, 30, 0, -1, 4, 0, 5, PANEL)
    for x, y in ((-22, 9), (-22, -10)):
        a.pad(x, y, 0, 11.5)
    # Curved cover between the drop and the catwalk, and shields in front of the bases
    a.where(lambda x, y: 14 <= math.hypot(x, y) < 15.2 and abs(math.degrees(math.atan2(y, x)) % 60 - 30) < 11, 0, 2, CRATE)
    a.where(lambda x, y: 23.5 <= math.hypot(x, y) < 24.7 and abs(y) < 6 and x < 0, 0, 3, PANEL)
    a.box(-26, -24, 14, 16, 0, 2, CRATE)
    a.box(-26, -24, -16, -14, 0, 2, CRATE)
    a.box(-14, -12, 23, 25, 0, 2, CRATE)
    a.box(-14, -12, -25, -23, 0, 2, CRATE)
    return a


def skyline() -> Arena:
    a = Arena(
        "Skyline",
        "Rooftops far above the street. Leap between them, run the planks, and do not look down.",
        base=(-38, 0, 0), flag=(0, 0, 4),
    )

    def roof(x0, x1, y0, y1, top, look=PANEL):
        a.box(x0, x1, y0, y1, -10, top - 1, look)
        a.box(x0, x1, y0, y1, top - 1, top, FLOOR)

    roof(-45, -30, -9, 9, 0)  # base
    a.box(-31, -30, -6, -2, 0, 2, CRATE)
    a.box(-31, -30, 2, 6, 0, 2, CRATE)
    a.box(-45, -44, -9, 9, 0, 2, PANEL)
    a.box(-31, -25, -1, 1, -1, 0, TECH)  # plank to the middle roof
    roof(-26, -16, -6, 6, 1, TECH)
    a.box(-22, -20, -4, 1, 1, 4, CRATE)
    a.box(-19, -17, 3, 5, 1, 2, CRATE)
    roof(-14, -8, -4, 4, 2, CRATE)  # a jump away
    a.pad(-10, 2, 2, 9.5)
    a.box(-8, -5, -4, -2, 2, 3, TECH)  # step up to the tower
    a.box(-12, -11, -3, 0, 2, 4, PANEL)
    roof(-5, 5, -5, 5, 4, TECH)  # flag tower
    a.box(-4, -3, -2, 1, 4, 6, CRATE)
    a.box(-4, -2, 3, 4, 4, 6, CRATE)
    # High road: up a pad and along the top
    a.box(-36, -34, 8, 13, -1, 0, TECH)
    roof(-38, -24, 12, 22, 1)
    a.disc(-34, 18, 0, 1.8, 1, 5, TECH)  # water tank
    a.box(-30, -28, 13, 16, 1, 3, CRATE)
    a.pad(-26, 16, 1, 10.5)
    roof(-20, -2, 12, 20, 3)
    a.box(-16, -14, 14, 18, 3, 5, CRATE)
    a.box(-9, -6, 17, 18, 3, 5, CRATE)
    a.box(-4, -2, 4, 13, 2, 3, TECH)  # beam to the tower
    # Low road: jumps, with a pad at the end
    a.box(-34, -32, -13, -8, -1, 0, TECH)
    roof(-36, -23, -21, -12, 0)
    a.box(-31, -29, -18, -15, 0, 2, CRATE)
    roof(-20, -7, -20, -11, 1)
    a.box(-16, -13, -17, -16, 1, 3, CRATE)
    a.box(-10, -8, -14, -12, 1, 2, CRATE)
    a.box(-9, -7, -11, -8, 0, 1, TECH)
    roof(-10, -5, -9, -7, 1, CRATE)
    a.pad(-7, -8, 1, 10.5)
    return a


def ziggurat() -> Arena:
    a = Arena(
        "Ziggurat",
        "The flag lies deep inside the pyramid. Storm the tunnels, climb the steps and drop in, then ride the pad out.",
        base=(-32, 0, 0), flag=(0, 0, 0),
    )
    a.box(-38, 38, -24, 24, -2, 0, FLOOR)
    a.where(lambda x, y: (abs(x) > 37 or abs(y) > 23) and abs(x) < 38 and abs(y) < 24, 0, 3, PANEL)
    for level, half in enumerate((15, 13, 11, 9, 7, 5)):
        a.box(-half, half, -half, half, level, level + 1, TECH if level % 2 else PANEL)
    a.box(-15, 15, -2, 2, 0, 3, None)  # tunnels
    a.box(-2, 2, -15, 15, 0, 3, None)
    a.box(-6, 6, -6, 6, 0, 4, None)  # chamber
    a.box(-2, 2, -2, 2, 4, 6, None)  # chimney
    a.pad(1, 1, 0, 12.5)
    a.pad(-2, 1, 0, 12.5)
    for x, y in ((-5, 3), (-5, -5)):
        a.box(x, x + 2, y, y + 2, 0, 1, CRATE)
    for y in (-14, 12):  # obelisks
        a.box(-22, -20, y, y + 2, 0, 6, TECH)
    a.portal((-21, 20, 0), (20, -21, 0))
    a.portal((-21, -21, 0), (20, 20, 0))
    a.box(-28, -27, -7, -2, 0, 2, CRATE)
    a.box(-28, -27, 2, 7, 0, 2, CRATE)
    a.box(-22, -21, -4, 4, 0, 2, PANEL)
    for y in (-19, 17):
        a.box(-31, -28, y, y + 2, 0, 2, CRATE)
        a.box(-13, -9, y, y + 1, 0, 2, CRATE)
    return a


def pinball() -> Arena:
    a = Arena(
        "Pinball",
        "Weave between the bumpers, or take a kicker to the upper deck and jump along it. Side lanes shoot you across the table.",
        base=(-34, 0, 0), flag=(0, 0, 0),
    )
    a.box(-40, 40, -21, 21, -2, 0, FLOOR)
    a.where(lambda x, y: (abs(x) > 39 or abs(y) > 20) and abs(x) < 40 and abs(y) < 21, 0, 7, PANEL)
    for x, y, r in ((-9, 6, 2.3), (-9, -6, 2.3), (-15, 0, 2.7), (-21, 9, 2.3), (-21, -9, 2.3), (0, 9, 1.8)):
        a.disc(x, y, 0, r, 0, 3, TECH)
        a.disc(x, y, 0, r - 1, 3, 4, CRATE)
    for sy in (-1, 1):  # flippers guarding each base
        a.line(-29, 11 * sy, -25, 4 * sy, 1.6, 0, 2, CRATE)
        a.line(-4, 3.5 * sy, -2.5, 5 * sy, 1.4, 0, 1, CRATE)
    for x0, x1 in ((-14, -6), (-3, 3), (6, 14)):  # upper deck, with jumps between its parts
        a.box(x0, x1, 14, 20, 3, 4, PANEL)
        a.box(x0 + 1, x0 + 2, 15, 16, 0, 3, TECH)
        a.box(x1 - 2, x1 - 1, 18, 19, 0, 3, TECH)
    a.box(-11, -9, 17, 18, 4, 6, CRATE)
    a.box(9, 11, 16, 17, 4, 6, CRATE)
    a.pad(-18, 16, 0, 11)
    a.pad(17, 16, 0, 11)
    a.pad(-5, -1, 0, 11)
    a.portal((-37, 17, 0), (8, 17, 4))
    a.portal((-37, -18, 0), (24, -2, 0))
    a.box(-33, -32, 14, 20, 0, 3, PANEL)  # lane walls
    a.box(-33, -32, -20, -14, 0, 3, PANEL)
    a.box(23, 24, -5, 1, 0, 2, CRATE)
    return a


def trench() -> Arena:
    a = Arena(
        "Trench",
        "The flag sits at the bottom of a canyon. Dropping in is easy; getting out takes a pad, the stairs or a friend.",
        base=(-34, 0, 0), flag=(0, 0, -6),
    )
    a.box(-40, 40, -24, 24, -8, -6, FLOOR)
    a.box(-40, -13, -24, 24, -6, -1, PANEL)
    a.box(-40, -13, -24, 24, -1, 0, FLOOR)
    a.where(lambda x, y: abs(x) > 39 and abs(x) < 40 and abs(y) < 24, 0, 3, PANEL)
    a.where(lambda x, y: abs(y) > 23 and abs(y) < 24 and abs(x) < 40, -6, 3, PANEL)
    a.box(-13, 13, 15, 18, -1, 0, TECH)  # side bridges
    a.box(-13, 0, -1, 1, -1, 0, TECH)  # the middle one, with a roof over the flag
    a.disc(0, 0, 0, 5, -1, 0, TECH)
    a.box(-1, 1, -1, 1, -1, 0, None)  # and a way to drop in
    a.box(-9, -7, -1, 1, -6, -1, TECH)
    a.stairs(-13, 0, 0, 1, 3, -6, 6, FLOOR)  # stairs along each wall
    a.pad(-11, -20, -6, 13)
    a.box(-27, -13, -13, -10, -6, -3, None)  # tunnel to a shaft behind the lines
    a.box(-27, -24, -13, -10, -3, 0, None)
    a.pad(-26, -12, -6, 11.7)
    a.box(-23, -22, -15, -8, 0, 3, PANEL)  # shields whoever comes out
    a.box(-6, -5, -3, 3, -6, -4, CRATE)  # cover by the flag
    for x, y, h in ((-5, 9, 4), (-6, -9, 5), (2, 12, 2), (-3, -19, 3)):  # rocks
        a.box(x, x + 3, y, y + 3, -6, -6 + h, CRATE)
    a.box(-4, -2, 4, 6, -6, -5, CRATE)
    for y in (-9, 6):  # cover on the plateaus
        a.box(-29, -28, y, y + 4, 0, 2, CRATE)
        a.box(-19, -16, y - 1, y + 1, 0, 2, CRATE)
    a.box(-24, -22, -4, 4, 0, 3, TECH)
    a.box(-24, -20, 17, 19, 0, 2, PANEL)
    a.box(-24, -20, -19, -17, 0, 2, PANEL)
    a.box(-14, -13, 4, 10, 0, 1, CRATE)  # parapets
    a.box(-14, -13, -10, -5, 0, 1, CRATE)
    a.box(-3, 0, 17, 18, 0, 1, CRATE)
    return a


def warp_works() -> Arena:
    a = Arena(
        "Warp Works",
        "Sealed halls joined by portals. You can see into the core through the slits, but the quick way in is to warp.",
        base=(-29, 0, 0), flag=(0, 0, 1),
    )
    a.box(-35, 35, -23, 23, -2, 0, FLOOR)
    a.where(lambda x, y: (abs(x) > 34 or abs(y) > 22) and abs(x) < 35 and abs(y) < 23, 0, 7, PANEL)
    a.box(-21, -20, -22, 22, 0, 5, PANEL)  # base room wall and its doors
    a.box(-21, -20, -3, 1, 0, 3, None)
    a.box(-21, -20, 15, 19, 0, 3, None)
    a.box(-21, -20, -19, -15, 0, 3, None)
    for y in (11, -12):  # walls between the core and the side halls, with firing slits
        a.box(-21, 21, y, y + 1, 0, 5, TECH)
        a.box(-10, -5, y, y + 1, 1, 2, None)
        a.box(5, 10, y, y + 1, 1, 2, None)
    a.box(-13, -12, -11, 11, 0, 5, PANEL)  # core walls
    a.box(-13, -12, -9, -5, 0, 3, None)
    a.box(-13, -12, 5, 9, 0, 3, None)
    a.box(-17, -16, -5, 3, 0, 3, CRATE)  # makes you turn left or right
    a.disc(0, 0, 0, 2.5, 0, 1, TECH)
    for sx in (-1, 1):
        a.box(4 * sx - (sx < 0), 4 * sx + 1 + (sx > 0), 3, 5, 0, 4, TECH)
    a.box(-8, 8, 8, 11, 3, 4, FLOOR)  # balconies over the core
    a.box(-8, -7, 8, 9, 0, 3, TECH)
    a.box(7, 8, 8, 9, 0, 3, TECH)
    a.box(-2, 2, 8, 9, 4, 5, CRATE)
    a.portal((-32, 19, 0), (-6, 9, 4))  # base to the balcony on your left
    a.portal((-32, -20, 0), (14, 18, 0))  # base to the far side hall
    a.portal((-1, 20, 0), (-10, -1, 0))  # side hall into the core
    for y in (12, 17):
        a.box(-12, -10, y, y + 3, 0, 2, CRATE)
        a.box(8, 9, y, y + 3, 0, 2, CRATE)
    a.box(-4, -2, 15, 17, 0, 3, TECH)
    a.box(-26, -25, -5, 5, 0, 2, CRATE)
    a.box(-28, -26, 10, 12, 0, 2, CRATE)
    a.box(-28, -26, -13, -11, 0, 2, CRATE)
    return a


ARENAS = {f.__name__: f for f in (reactor, skyline, ziggurat, pinball, trench, warp_works)}


OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E", "north": "south", "south": "north", "east": "west", "west": "east",
            "red_area": "blue_area", "blue_area": "red_area"}


def turned(node: dict) -> dict:
    """Return the matching tactical point half way round the arena."""
    tags = []
    for tag in node["tags"]:
        kind, _, value = tag.partition(":")
        if kind == "corner":
            value = "".join(OPPOSITE[c] for c in value)
        tags.append(f"{kind}:{OPPOSITE.get(value, value)}" if value else kind)
    x, y, z = node["pos"]
    fx, fy, fz = node["facing"]
    return {**node, "id": node["id"] + "_turned", "pos": [-x, -y, z], "facing": [-fx, -fy, fz], "tags": tags}


def add_tactical_points(path: Path) -> None:
    """Add cover positions for the bots, spread out and only where they can get to."""
    data = json.loads(path.read_text())
    mapdata = load_from_file(str(path))
    solid = {tuple(round(p - 0.5) for p in block.pos) for block in mapdata.blocks}
    nav = SurfaceNav(solid, 1.0, mapdata.pads, mapdata.portals)
    nav.limit_to((mapdata.red_base, mapdata.blue_base))
    nodes = [
        n for n in build_nav_graph(path)["nodes"]
        if (nav.cell_at((n["pos"][0], n["pos"][1], math.floor(n["pos"][2])))) in nav.reachable
    ]
    # Choose them on the red side and turn a copy for blue, so neither side has better ones.
    nodes = [n for n in nodes if n["pos"][0] < 0]
    random.Random(1).shuffle(nodes)
    nodes.sort(key=lambda n: "cover" not in n["tags"])
    nodes = sorted(nodes[: MAX_NAV_NODES // 2], key=lambda n: n["id"])
    data["nav"] = {"nodes": nodes + [turned(n) for n in nodes]}
    path.write_text(json.dumps(data, separators=(",", ":")).replace("},{", "},\n{") + "\n")


def main() -> None:
    MAPS.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ARENAS:
        with tempfile.TemporaryDirectory() as folder:
            draft = Path(folder) / f"{name}.json"
            draft.write_text(json.dumps(ARENAS[name]().to_dict()))
            add_tactical_points(draft)
            (MAPS / f"{name}.json").write_text(draft.read_text())
        print(f"configs/maps/{name}.json: {(MAPS / f'{name}.json').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
