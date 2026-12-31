#!/usr/bin/env python3
"""Build the arenas in configs/maps.

    python tools/make_arenas.py             # all of them
    python tools/make_arenas.py reactor     # just one

Each arena is a function that places blocks on a 1 m grid. Everything is added
twice, so both teams get the same arena: the second time turned half way around,
or as a mirror image if it has capture points, which both teams share. The towns
at the end are for one team to attack and the other to defend, and not doubled.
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
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.map_gen import load_from_file
from game.surface_nav import SurfaceNav
from tools.nav_graph_builder import build_nav_graph
from world.box_merge import merge_voxels

MAPS = ROOT / "configs" / "maps"
FLOOR, PANEL, TECH, CRATE = 0, 1, 2, 3  # block looks, see "cube_atlas" in configs/defaults.json
NAV_NODES = 110  # tactical points for the bots


class Arena:
    doubled = True  # everything is added twice, once for each team
    look = ""  # what the blocks look like; see "looks" in configs/defaults.json

    def __init__(self, name: str, about: str, base: Tuple[float, float, float], flag: Tuple[float, float, float] = (0, 0, 0), reach: int = 50, nav_nodes: int = NAV_NODES,
                 path: Sequence[Tuple[float, float]] = (), path_width: float = 0.0,
                 flags: Sequence[Tuple[float, float, float]] = (), points: Sequence[Tuple[float, float, float]] = ()) -> None:
        self.name, self.about, self.base, self.flag = name, about, base, flags[0] if flags else flag
        self.reach, self.across = reach, 70 if points else 50  # how far from the middle ``where`` looks
        self.nav_nodes = nav_nodes
        self.path, self.path_width = list(path), path_width  # for an arena that bends; the width is half of it
        self.flags, self.points = list(flags), list(points)  # in an arena for rounds
        if points:
            self.path = [p[:2] for p in points]  # so that the side ways are round our side and round theirs
        self.flip = 1 if points else -1  # what happens to y on the other side
        self.up = 1  # or -1 while drawing something upside down
        self.inside: Set[Tuple[int, int]] = set()  # columns with a floor, for ``walls``
        self.cells: Dict[Tuple[int, int, int], int] = {}
        self.pads: List[dict] = []
        self.portals: List[dict] = []

    def _other(self, x: int, y: int) -> Tuple[int, int]:
        """Return the matching column on the other team's side, or the same if the sides are not alike."""
        if not self.doubled:
            return x, y
        return -1 - x, y if self.points else -1 - y

    @contextmanager
    def drawn(self, up: int) -> Iterator[None]:
        """While this lasts, everything is placed as given if ``up`` is 1, or with north and south swapped if it is -1."""
        before, self.up = self.up, up
        try:
            yield
        finally:
            self.up = before

    # ---------- Blocks ----------
    def _put(self, x: int, y: int, z: int, look) -> None:
        y = y if self.up > 0 else -1 - y
        for cell in ((x, y, z), (*self._other(x, y), z)):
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

    def where(self, inside: Callable[[float, float], bool], z0, z1, look=PANEL) -> None:
        """Fill every column whose middle satisfies ``inside``."""
        for x in range(-self.reach, self.reach):
            for y in range(-self.across, self.across):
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

    def rooms(self, areas: Sequence[Tuple[int, int, int, int]], height: int, look=PANEL) -> None:
        """Lay a floor over rectangles (x0, x1, y0, y1) that run into each other, with a wall around them all."""
        self.floor(areas)
        self.walls(height, look)

    def floor(self, areas: Sequence[Tuple[int, int, int, int]], also: Optional[Callable[[float, float], bool]] = None) -> None:
        """Add rectangles to the floor. ``also`` tells of any other column whether its middle is part of it."""
        inside = {(x, y) for x0, x1, y0, y1 in areas for x in range(x0, x1) for y in range(y0, y1)}
        if also:
            inside |= {(x, y) for x in range(-self.reach, self.reach) for y in range(-self.across, self.across) if also(x + 0.5, y + 0.5)}
        inside = {(x, y if self.up > 0 else -1 - y) for x, y in inside}
        self.inside |= inside | {self._other(x, y) for x, y in inside}

    def walls(self, height: int, look=PANEL) -> None:
        """Lay the floor, and put a wall around it all."""
        inside = self.inside
        for x, y in inside:
            for z in (-2, -1):
                self._put(x, y, z, FLOOR)
            if any((x + dx, y + dy) not in inside for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                for z in range(height):
                    self._put(x, y, z, look)

    def ground(self, height: Callable[[float, float], Optional[int]], wall: int = 6) -> None:
        """Build the ground from how high it is at each place, or None where there is none, and a wall round it all."""
        levels = {}
        for x in range(-self.reach, 0):
            for y in range(-self.across, self.across):
                h = height(-x - 0.5, y + 0.5)  # metres from the line between the halves, which are alike
                if h is not None:
                    levels[x, y] = h

        def around(x: int, y: int) -> List[int]:
            near = (levels.get((x + dx if x + dx < 0 else -1 - x - dx, y + dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            return [h for h in near if h is not None]

        for x in range(-self.reach - 1, 0):
            for y in range(-self.across - 1, self.across + 1):
                near = around(x, y)
                if (x, y) in levels:
                    h = levels[x, y]
                    self.box(x, x + 1, y, y + 1, min(near) - 2, h - 1, PANEL)
                    self.box(x, x + 1, y, y + 1, h - 1, h, FLOOR)
                elif near:
                    self.box(x, x + 1, y, y + 1, min(near) - 2, max(near) + wall, PANEL)

    # ---------- Features ----------
    def pad(self, x: int, y: int, z: int, speed: float) -> None:
        y = y if self.up > 0 else -1 - y
        for px, py in {(x + 0.5, y + 0.5): None, **({(-x - 0.5, self.flip * (y + 0.5)): None} if self.doubled else {})}:
            self.pads.append({"pos": [px, py, z], "speed": speed})

    def portal(self, a: Tuple[int, int, int], b: Tuple[int, int, int]) -> None:
        ends = [(x + 0.5, y + 0.5, z) for x, y, z in (a, b)]
        turned = [(-x, self.flip * y, z) for x, y, z in ends]
        self.portals.append({"a": list(ends[0]), "b": list(ends[1])})
        if self.doubled and set(turned) != set(ends):
            self.portals.append({"a": list(turned[0]), "b": list(turned[1])})

    # ---------- Output ----------
    def other_base(self) -> List[float]:
        return [-self.base[0], self.flip * self.base[1], self.base[2]]

    def to_dict(self) -> dict:
        blocks = []
        for look in sorted(set(self.cells.values())):
            for low, high in merge_voxels(c for c, v in self.cells.items() if v == look):
                size = [h - l for l, h in zip(low, high)]
                blocks.append({"pos": [l + s / 2 for l, s in zip(low, size)], "size": size, "box_type": look})
        reach = [2 * max(max(c[i] + 1, -c[i]) for c in self.cells) for i in (0, 1)]
        bx, by, bz = self.base
        return {
            "version": 1, "name": self.name, "about": self.about, **({"look": self.look} if self.look else {}), "bounds": reach, "cube_size": 1, "agent_radius": 0.5,
            "red_base": [bx, by, bz], "blue_base": self.other_base(), "neutral_flag_stand": list(self.flag),
            "pads": self.pads, "portals": self.portals, "blocks": blocks,
            **({"flag_stands": [list(p) for p in self.flags], "capture_points": [list(p) for p in self.points]} if self.points else {}),
            **({"path": {"points": [list(p) for p in self.path], "half_width": self.path_width}} if self.path else {}),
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


def frontier() -> Arena:
    a = Arena(
        "Frontier",
        "Two strongholds, a long run apart. Take the road, the canal or the ridge, and look before you leap: it is a long way back.",
        base=(-102, 0, 0), flag=(0, 0, 1), reach=110, nav_nodes=240,
    )
    a.box(-110, 110, -32, 32, -2, 0, FLOOR)
    a.where(lambda x, y: abs(x) > 109 or 31 < abs(y) < 32, 0, 6, PANEL)
    for x in (-110, 109):  # ``where`` also fills beyond the ends of the side walls
        a.box(x, x + 1, -50, -32, 0, 6, None)
        a.box(x, x + 1, 32, 50, 0, 6, None)
    # Stronghold, with a gate for each way out
    a.box(-90, -89, -31, 31, 0, 5, TECH)
    for y0, y1 in ((-3, 3), (17, 23), (-26, -20)):
        a.box(-90, -89, y0, y1, 0, 4, None)
    a.box(-96, -95, -5, 5, 0, 3, PANEL)
    for y in (-14, 12):
        a.box(-96, -94, y, y + 2, 0, 2, CRATE)
    # Canal, on red's left: out of sight, but closed in
    a.box(-82, -34, 14, 32, -5, -2, PANEL)
    a.box(-80, -36, 16, 30, -3, 0, None)
    a.stairs(-75, 20, -1, 0, 6, -3, 3)
    a.stairs(-41, 19, 1, 0, 6, -3, 3)
    a.stairs(-60, 21, 0, -1, 4, -3, 3)  # half way, up to the road
    a.box(-70, -62, 16, 30, -1, 0, TECH)  # a bridge to pass under
    a.box(-72, -71, 16, 24, -3, 0, CRATE)
    a.box(-54, -53, 22, 30, -3, 0, CRATE)
    a.box(-47, -46, 16, 23, -3, 0, CRATE)
    a.box(-80, -36, 12, 16, 0, 4, PANEL)  # wall between the canal and the road
    a.box(-80, -36, 30, 31, 0, 4, PANEL)
    a.box(-77, -72, 12, 16, 0, 4, None)  # drop in here
    a.box(-61, -55, 12, 16, 0, 4, None)
    # Ridge, on red's right: overlooks the road through gaps in its parapet
    a.box(-78, -34, -31, -16, 0, 2, PANEL)
    a.box(-78, -34, -31, -16, 2, 3, FLOOR)
    a.stairs(-84, -26, 1, 0, 6, 0, 3)
    a.stairs(-29, -26, -1, 0, 6, 0, 3)
    for x in (-76, -66, -56, -46):
        a.box(x, x + 6, -17, -16, 3, 5, PANEL)
    a.box(-70, -69, -31, -24, 3, 6, CRATE)
    a.box(-60, -59, -25, -17, 3, 6, CRATE)
    a.box(-48, -47, -31, -23, 3, 6, CRATE)
    # Road: the shortest way, with staggered walls so nobody sees far along it
    a.box(-78, -77, -16, 0, 0, 4, PANEL)
    a.box(-66, -65, -4, 12, 0, 4, PANEL)
    a.box(-54, -53, -9, 6, 0, 4, TECH)
    a.box(-43, -42, -16, -8, 0, 4, PANEL)
    a.box(-43, -42, 0, 12, 0, 4, PANEL)
    for x, y in ((-73, 6), (-71, -9), (-60, -12), (-59, 3), (-48, -3), (-49, 9)):
        a.box(x, x + 2, y, y + 2, 0, 2, CRATE)
    # Ruins between the ways out and the fort
    a.box(-25, -24, -7, 7, 0, 4, PANEL)
    a.box(-31, -30, 7, 15, 0, 3, PANEL)
    a.box(-31, -30, -15, -9, 0, 3, PANEL)
    a.box(-21, -19, 17, 25, 0, 3, CRATE)
    a.box(-21, -19, -24, -17, 0, 3, CRATE)
    a.box(-9, -3, 19, 21, 0, 2, CRATE)
    a.disc(-14, 28, 0, 1.9, 0, 6, TECH)
    a.box(2, 3, 23, 31, 0, 4, PANEL)
    # Fort: doors out of line with each other, and a gallery on top
    a.where(lambda x, y: 11 < max(abs(x), abs(y)) < 12, 0, 4, TECH)
    a.where(lambda x, y: 8 < max(abs(x), abs(y)) < 12, 4, 5, FLOOR)
    a.box(-12, -11, 4, 8, 0, 3, None)
    a.box(-12, -11, -9, -5, 0, 3, None)
    a.box(-6, -2, 11, 12, 0, 3, None)
    a.box(-6, -5, -3, 3, 0, 2, CRATE)
    a.disc(0, 0, 0, 2.5, 0, 1, TECH)
    a.box(-12, -11, -8, -2, 5, 6, CRATE)
    a.box(-12, -11, 3, 9, 5, 6, CRATE)
    a.pad(-15, -11, 0, 12)
    return a


def switchback() -> Arena:
    a = Arena(
        "Switchback",
        "Down one street, round the corner, and back the other way. Nobody sees far, except from the top of the corner posts.",
        base=(-82, 33, 0), flag=(0, 0, 1), reach=95, nav_nodes=240,
        path=((-82, 33), (0, 33), (0, -33), (82, -33)), path_width=15,
    )
    a.rooms([(-92, 15, 18, 48), (-15, 15, -20, 20), (-48, -42, 1, 20), (-48, -13, 1, 7)], 6)
    # The street from the base, with its gate
    a.box(-68, -67, 19, 47, 0, 5, TECH)
    for y0, y1 in ((20, 25), (30, 35), (41, 46)):
        a.box(-68, -67, y0, y1, 0, 4, None)
    a.box(-76, -75, 28, 38, 0, 3, PANEL)
    a.box(-57, -56, 25, 38, 0, 4, PANEL)
    a.box(-38, -37, 19, 31, 0, 4, PANEL)
    a.box(-27, -26, 29, 42, 0, 4, TECH)
    a.stairs(-65, 43, 1, 0, 4, 0, 4)  # a walkway along the outer wall, open underneath
    a.box(-57, -18, 43, 47, 3, 4, FLOOR)
    for x in (-50, -42, -31, -20):
        a.box(x, x + 1, 43, 44, 0, 3, TECH)
    for x in (-47, -29):
        a.box(x, x + 5, 43, 44, 4, 5, CRATE)
    for x, y in ((-62, 28), (-61, 38), (-50, 22), (-46, 33), (-33, 36), (-32, 23), (-20, 22), (-19, 34)):
        a.box(x, x + 2, y, y + 2, 0, 2, CRATE)
    # The corner, and its post
    a.box(-3, 3, 30, 36, 0, 5, TECH)
    a.pad(8, 32, 0, 12)
    a.box(-9, -8, 21, 27, 0, 3, PANEL)
    a.box(6, 11, 42, 43, 0, 3, PANEL)
    a.box(8, 10, 23, 25, 0, 2, CRATE)
    # The cross street, with the flag in the middle of it
    a.box(-14, -4, 13, 14, 0, 4, PANEL)
    a.box(5, 14, 10, 11, 0, 3, TECH)
    a.box(-11, -8, 2, 6, 0, 2, CRATE)  # in front of the back alley
    a.box(3, 5, 4, 6, 0, 2, CRATE)
    a.disc(0, 0, 0, 2.5, 0, 1, TECH)
    return a


def canyon() -> Arena:
    a = Arena(
        "Canyon",
        "The flag stands on a rock in a canyon. The bridge to it is short and very public. The far bridges are neither.",
        base=(-106, 0, 0), flag=(0, 0, 0), reach=115, nav_nodes=240,
    )
    a.box(-115, -13, -35, 35, -6, 0, PANEL)
    a.box(-115, -13, -35, 35, -1, 0, FLOOR)
    a.where(lambda x, y: x < -13 and (x < -114 or abs(y) > 34) and abs(y) < 35, 0, 5, PANEL)
    # The rock, the bridges and the stepping stones
    a.disc(0, 0, 0, 8, -6, 0, FLOOR)
    a.box(-14, -6, -2, 2, -1, 0, TECH)
    a.box(-14, 14, 22, 26, -1, 0, TECH)
    a.disc(0, 18, 0, 1.6, -4, 0, CRATE)
    a.disc(0, 12.5, 0, 1.6, -4, 0, CRATE)
    a.box(-5, -4, -4, 1, 0, 3, CRATE)
    a.box(-3, 1, 5, 6, 0, 2, CRATE)
    a.box(-2, 3, 22, 23, 0, 1, CRATE)
    # A dry gully across the plateau, with bridges and a way through below
    a.box(-68, -57, -34, 34, -4, 0, None)
    a.box(-68, -57, -34, 34, -5, -4, FLOOR)
    for y in (-24, -2, 19):
        a.box(-68, -57, y, y + 4, -1, 0, TECH)
    a.stairs(-62, -12, -1, 0, 4, -4, 4)
    a.stairs(-63, 9, 1, 0, 4, -4, 4)
    a.box(-64, -61, -31, -28, -4, -2, CRATE)
    a.box(-64, -61, 28, 31, -4, -2, CRATE)
    # Strongholds
    a.box(-96, -95, -34, 34, 0, 5, TECH)
    for y0, y1 in ((-3, 3), (-26, -20), (19, 25)):
        a.box(-96, -95, y0, y1, 0, 4, None)
    a.box(-101, -100, -5, 5, 0, 3, PANEL)
    # Cover on the plateau, near and far
    for x, y0, y1, h in ((-86, -14, 0, 4), (-78, 4, 18, 4), (-84, 22, 30, 3), (-76, -30, -20, 3), (-50, -8, 8, 4), (-42, 12, 24, 4),
                         (-42, -26, -14, 4), (-30, -6, 2, 3), (-32, 26, 33, 3), (-33, -33, -27, 3)):
        a.box(x, x + 1, y0, y1, 0, h, PANEL)
    for x, y in ((-88, 10), (-82, -10), (-73, -4), (-53, 18), (-53, -22), (-46, -30), (-38, 4), (-36, -20), (-25, 14), (-24, -14)):
        a.box(x, x + 2, y, y + 2, 0, 2, CRATE)
    for y0, y1 in ((-14, -6), (6, 14), (-32, -28)):  # parapet on the rim
        a.box(-16, -15, y0, y1, 0, 2, CRATE)
    a.box(-28, -22, -4 + 24, 28, 0, 3, TECH)  # a rock to climb, looking out over the bridges
    a.stairs(-34, 21, 1, 0, 4, 0, 3)
    return a


def dockyard() -> Arena:
    a = Arena(
        "Dockyard",
        "Rows and rows of containers, and more ways through than anyone can watch. Climb on top to see over them, and to be seen.",
        base=(-92, 0, 0), flag=(0, 0, 0), reach=102, nav_nodes=240,
    )
    a.box(-102, 102, -45, 45, -2, 0, FLOOR)
    a.where(lambda x, y: (abs(x) > 101 or abs(y) > 44) and abs(x) < 102 and abs(y) < 45, 0, 6, PANEL)
    looks = (PANEL, TECH, CRATE)
    for i, x in enumerate(range(-80, -15, 13)):
        for j, y in enumerate(range(-40, 36, 12)):
            kind, look = (i * 2 + j * 3) % 5, looks[(i + j) % 3]
            if kind == 0:  # along the arena
                a.box(x, x + 8, y + 2, y + 5, 0, 3, look)
            elif kind == 1:  # across it
                a.box(x + 2, x + 5, y, y + 8, 0, 3, look)
            elif kind == 2:  # one to climb
                a.box(x + 1, x + 9, y + 3, y + 6, 0, 3, look)
                a.box(x, x + 1, y + 3, y + 6, 0, 2, CRATE)
                a.box(x - 1, x, y + 3, y + 6, 0, 1, CRATE)
            elif kind == 3:  # two high
                a.box(x + 2, x + 5, y + 1, y + 9, 0, 6, look)
            else:  # loose crates
                a.box(x + 1, x + 3, y + 2, y + 4, 0, 2, CRATE)
                a.box(x + 5, x + 7, y + 5, y + 7, 0, 1, CRATE)
    # The square in the middle
    a.box(-11, -10, -7, 3, 0, 3, PANEL)
    a.box(-6, 1, 9, 10, 0, 2, CRATE)
    a.box(-4, -2, 3, 5, 0, 1, CRATE)
    for y in (20, 34):
        a.box(-6, 2, y, y + 3, 0, 3, TECH)
    a.disc(0, 0, 0, 1.6, -1, 0, TECH)
    return a


# ---------- Arenas for rounds ----------
# The teams start at the west and east ends of a street. North and south of its middle are the two flags,
# and beyond each a hall with a capture point. A hall is drawn as the one in the south.
Hall = Callable[[Arena], Iterator[None]]  # lays its floor, and once the walls are up puts things in it
POINT_Y, FLAG_Y = 48, 17  # metres from the middle of the arena


def round_arena(name: str, about: str, middle: Hall, north: Hall, south: Hall) -> Arena:
    a = Arena(name, about, base=(-46, 0, 0), flags=[(0, FLAG_Y, 1), (0, -FLAG_Y, 1)], points=[(0, POINT_Y, 1), (0, -POINT_Y, 1)],
              reach=60, nav_nodes=280, path_width=44)
    parts = []
    for hall, side in ((middle, 1), (north, -1), (south, 1)):
        with a.drawn(side):
            parts.append((hall(a), side))
            next(parts[-1][0])
    a.walls(6)
    for part, side in parts:
        with a.drawn(side):
            next(part, None)
    return a


def _streets(a: Arena) -> None:
    """Lay the street from a base, the square in the middle, and the ways from both to a hall at each end."""
    a.floor([
        (-54, -8, -10, 10), (-14, 14, -25, 25),
        (-37, -29, -36, 36), (-25, -18, -30, 30),  # round our side, and between that and the square
        (-8, 8, -36, 36),  # straight on from the flags
    ])


def _gate(a: Arena) -> None:
    """Things to hide behind in front of a base, and the two ways round.

    The outer one is a straight avenue with hardly any cover, where whoever sees
    furthest wins. In the alley inside it nobody sees more than a few metres.
    """
    a.box(-42, -41, -9, 9, 0, 4, TECH)
    for y0, y1 in ((-8, -5), (-1, 1), (5, 8)):
        a.box(-42, -41, y0, y1, 0, 3, None)
    for side in (1, -1):
        with a.drawn(side):
            a.disc(0, -FLAG_Y, 0, 2.5, 0, 1, TECH)
            for x, y in ((-36, -18), (-32, -25), (-35, -33)):
                a.box(x, x + 2, y, y + 1, 0, 1, CRATE)
            for i, y in enumerate((-13, -18, -23, -28)):
                a.box(*((-25, -21) if i % 2 == 0 else (-22, -18)), y, y + 1, 0, 6, PANEL)
            a.box(-1, 0, -13, -5, 0, 6, TECH)  # nobody sees across the square before they get to a flag


def square_block(a: Arena) -> Iterator[None]:
    """A tower to look down from, reached by pads that everyone can see."""
    _streets(a)
    yield
    _gate(a)
    a.box(-6, 6, -6, 6, 0, 5, TECH)
    a.box(-6, -5, -6, 6, 5, 6, CRATE)
    a.box(-6, -5, -2, 2, 5, 6, None)
    a.pad(-9, 0, 0, 13)
    for side in (1, -1):
        with a.drawn(side):
            a.box(-14, -9, -11, -10, 0, 3, PANEL)
            a.box(-4, 4, -24, -23, 0, 6, PANEL)
            a.box(-7, -5, -19, -16, 0, 2, CRATE)
    a.box(-30, -29, -4, 4, 0, 4, PANEL)
    a.box(-21, -20, 1, 9, 0, 3, TECH)
    a.box(-18, -17, -9, -2, 0, 3, PANEL)
    a.box(-36, -34, 3, 5, 0, 2, CRATE)


def square_drum(a: Arena) -> Iterator[None]:
    """A great drum with a way through it."""
    _streets(a)
    yield
    _gate(a)
    a.disc(0, 0, 0, 7.3, 0, 5, TECH)
    a.box(-8, 0, -1, 1, 0, 3, None)
    a.box(-3, 0, -3, 3, 0, 3, None)
    a.box(-1, 0, -1, 1, 0, 3, PANEL)
    for side in (1, -1):
        with a.drawn(side):
            a.disc(-10.5, -10.5, 0, 1.6, 0, 3, CRATE)
            a.where(lambda x, y: 6.2 <= math.hypot(x, y + FLAG_Y) < 7.3 and abs(x) < 4.6 and y < -FLAG_Y, 0, 5, PANEL)
            a.box(-7, -6, -19, -15, 0, 2, CRATE)
    a.box(-28, -27, -9, 1, 0, 3, PANEL)
    a.box(-22, -21, -1, 9, 0, 3, TECH)
    a.box(-16, -15, -6, -2, 0, 3, CRATE)
    a.box(-36, -34, -5, -3, 0, 2, CRATE)


def square_terrace(a: Arena) -> Iterator[None]:
    """A terrace over the square: walk up, and choose a side to jump down on."""
    _streets(a)
    yield
    _gate(a)
    a.box(-13, 0, -5, 5, 0, 3, PANEL)
    a.stairs(-19, -3, 1, 0, 6, 0, 3)
    for side in (1, -1):
        with a.drawn(side):
            a.box(-9, -4, -5, -4, 3, 4, CRATE)
            a.box(-14, -8, -12, -11, 0, 3, PANEL)
            a.box(-4, 0, -24, -23, 0, 6, PANEL)
            a.box(-7, -5, -18, -15, 0, 2, CRATE)
    a.box(-1, 0, -5, 5, 3, 6, TECH)
    a.box(-3, -1, -2, 2, 3, 5, TECH)
    a.box(-29, -28, -5, 5, 0, 4, TECH)
    a.box(-24, -22, 6, 9, 0, 3, CRATE)
    a.box(-24, -22, -9, -6, 0, 3, CRATE)


def square_stacks(a: Arena) -> Iterator[None]:
    """Containers, with gaps between them that never line up."""
    _streets(a)
    yield
    _gate(a)
    for x0, x1, y0, y1, look in (
        (-3, 3, -2, 2, TECH), (-12, -5, 3, 6, CRATE), (-12, -5, -6, -3, PANEL), (-3, 3, 8, 10, PANEL), (-3, 3, -10, -8, CRATE),
        (-35, -24, 0, 1, PANEL), (-28, -26, 4, 10, CRATE), (-28, -26, -10, -5, TECH), (-20, -17, -7, -1, CRATE), (-20, -17, 2, 8, TECH),
    ):
        a.box(x0, x1, y0, y1, 0, 3, look)
    for side in (1, -1):
        with a.drawn(side):
            a.box(-9, -6, -20, -14, 0, 3, CRATE)
            a.box(-4, 4, -25, -23, 0, 6, TECH)
            a.box(-14, -11, -13, -11, 0, 3, PANEL)


def square_gates(a: Arena) -> Iterator[None]:
    """Not much to hide behind, and a portal in each corner. It takes you to the hall at the other end."""
    _streets(a)
    yield
    _gate(a)
    a.disc(0, 0, 0, 4.2, 0, 2, TECH)
    a.disc(0, 0, 0, 2.4, 2, 6, PANEL)
    for side in (1, -1):
        with a.drawn(side):
            a.box(-14, -13, -21, -20, 0, 5, TECH)  # a gate of two posts and a beam around the portal
            a.box(-14, -13, -25, -24, 0, 5, TECH)
            a.box(-14, -13, -25, -20, 5, 6, TECH)
            a.box(-4, 4, -25, -24, 0, 6, PANEL)
            a.box(-8, -6, -13, -10, 0, 2, CRATE)
    a.box(-29, -28, -4, 4, 0, 4, PANEL)
    a.box(-21, -20, 1, 9, 0, 3, TECH)
    a.box(-18, -17, -9, -2, 0, 3, PANEL)
    a.box(-12, -10, -2, 2, 0, 2, CRATE)
    a.box(-36, -34, 4, 6, 0, 2, CRATE)


def gallery(a: Arena) -> Iterator[None]:
    """Open in front, a door on each side, and a gallery at the back."""
    a.floor([(-17, 17, -59, -35), (-37, -13, -47, -40), (-37, -29, -47, -30), (-25, -10, -36, -29)])
    yield
    a.box(-16, -5, -38, -37, 0, 4, PANEL)  # the front way in is between these
    a.disc(0, -48, 0, 3.6, 0, 1, TECH)
    a.box(-5, -4, -51, -47, 0, 4, PANEL)  # shields close around the point
    a.box(-2, 2, -44, -43, 0, 3, PANEL)
    a.box(-9, -7, -46, -43, 0, 2, CRATE)
    a.box(-6, -4, -42, -40, 0, 2, CRATE)
    a.box(-12, -8, -53, -52, 0, 3, PANEL)
    a.box(-16, 0, -58, -55, 2, 3, FLOOR)
    a.box(-11, -10, -56, -55, 0, 2, TECH)
    a.box(-5, -4, -56, -55, 0, 2, TECH)
    a.box(-8, -6, -56, -55, 3, 4, CRATE)
    a.box(-3, 0, -56, -55, 3, 4, CRATE)
    a.stairs(-16, -51, 0, -1, 3, 0, 2)
    a.box(-28, -26, -45, -43, 0, 2, CRATE)


def rotunda(a: Arena) -> Iterator[None]:
    """A round hall with six doors, a corridor all the way round it, and the point around a pillar in the middle."""
    def away(x: float, y: float) -> float:
        return math.hypot(x, y + 48)

    def direction(turn: float) -> Tuple[float, float]:
        return math.cos(math.radians(turn)), math.sin(math.radians(turn))

    a.floor([(-37, -29, -64, -30), (-37, -12, -64, -57), (-25, -15, -44, -29)], also=lambda x, y: away(x, y) < 20)
    yield
    a.where(lambda x, y: 11 <= away(x, y) < 12.2, 0, 5, PANEL)
    for turn in (90, 150, 210, 270):  # its doors, and those opposite
        x, y = direction(turn)
        a.where(lambda u, v: abs(u * y - (v + 48) * x) < 2.1 and u * x + (v + 48) * y > 5 and away(u, v) < 13, 0, 4, None)
    for turn, r0, r1 in ((120, 12, 15.6), (180, 15.4, 19.5), (240, 12, 15.6)):  # nobody sees far along the corridor
        x, y = direction(turn)
        a.line(x * r0, y * r0 - 48, x * r1, y * r1 - 48, 1.6, 0, 4, TECH)
    a.disc(0, -48, 0, 3.8, 0, 1, TECH)
    a.box(-1, 1, -49, -47, 0, 6, PANEL)
    for turn, height in ((120, 3), (240, 3), (180, 2)):
        x, y = direction(turn)
        a.disc(7.4 * x, 7.4 * y - 48, 0, 1.3, 0, height, CRATE)
    a.box(-36, -34, -44, -43, 0, 1, CRATE)
    a.box(-32, -30, -53, -52, 0, 1, CRATE)


def pit(a: Arena) -> Iterator[None]:
    """A balcony all round, with tunnels under it to the point at the bottom."""
    a.floor([(-20, 20, -67, -29), (-25, -18, -38, -28), (-39, -29, -60, -30), (-39, -18, -60, -52)])
    yield
    a.box(-19, 0, -35, -30, 0, 4, PANEL)
    a.box(-19, -13, -66, -30, 0, 4, PANEL)
    a.box(-19, 0, -66, -61, 0, 4, PANEL)
    a.box(-3, 0, -35, -29, 0, 3, None)  # from the flag
    a.box(-20, -13, -58, -54, 0, 3, None)  # from the side
    a.box(-20, -19, -37, -32, 4, 6, None)  # the doors at the top
    a.box(-20, -19, -37, -32, 0, 4, PANEL)
    a.stairs(-24, -31, 0, -1, 4, 0, 4, depth=1)  # steps up to them
    a.box(-24, -20, -37, -35, 0, 4, FLOOR)
    for y0, y1 in ((-43, -41), (-51, -48)):
        a.box(-14, -13, y0, y1, 4, 5, CRATE)  # a parapet in places
    a.box(-9, -5, -36, -35, 4, 5, CRATE)
    a.box(-9, -5, -61, -60, 4, 5, CRATE)
    a.box(-17, -15, -47, -44, 4, 6, CRATE)
    a.box(-4, 0, -65, -63, 4, 6, CRATE)
    # A roof over the point on four legs, so that it takes more than a look over the edge
    a.disc(0, -48, 0, 3.8, 0, 1, TECH)
    a.disc(0, -48, 0, 4.7, 5, 6, PANEL)
    a.box(-4, -3, -46, -45, 0, 5, PANEL)
    a.box(-4, -3, -52, -51, 0, 5, PANEL)
    a.box(-6, -5, -50, -46, 0, 4, PANEL)
    a.box(-10, -8, -44, -42, 0, 2, CRATE)
    a.box(-3, 0, -43, -42, 0, 3, PANEL)
    a.box(-7, -4, -57, -56, 0, 3, PANEL)
    a.pad(-11, -38, 0, 11)  # back up
    a.box(-36, -34, -43, -42, 0, 1, CRATE)


def yard(a: Arena) -> Iterator[None]:
    """The point is somewhere among tall containers."""
    a.floor([(-26, 26, -68, -29), (-39, -25, -46, -39), (-39, -25, -64, -57), (-39, -31, -64, -30)])
    yield
    for x0, x1, y0, y1, look in (
        (-22, -15, -36, -33, CRATE), (-11, -4, -36, -33, TECH), (-2, 2, -41, -38, CRATE),
        (-21, -18, -52, -44, TECH), (-15, -8, -42, -39, PANEL), (-14, -11, -54, -46, CRATE),
        (-7, -4, -48, -42, TECH), (-8, -2, -55, -52, PANEL),
        (-20, -13, -62, -59, PANEL), (-9, -6, -65, -58, CRATE), (-3, 3, -63, -60, TECH),
    ):
        a.box(x0, x1, y0, y1, 0, 3, look)
    a.disc(0, -48, 0, 3.1, 0, 1, TECH)
    a.box(-36, -34, -51, -50, 0, 1, CRATE)


def terminal(a: Arena) -> Iterator[None]:
    """The point is inside a ring of columns, with a stage on either side at the back to look down from."""
    a.floor([(-24, 24, -67, -29), (-39, -22, -50, -43), (-39, -29, -50, -30)])
    yield
    a.box(-24, -5, -37, -36, 0, 4, PANEL)
    a.box(-18, -14, -37, -36, 0, 4, None)  # a second way in from the front
    a.disc(0, -48, 0, 3.6, 0, 1, TECH)
    for turn in (112, 157, 202, 247):
        a.disc(6.6 * math.cos(math.radians(turn)), -48 + 6.6 * math.sin(math.radians(turn)), 0, 1.25, 0, 5, PANEL)
    a.box(-23, -17, -65, -59, 0, 1, TECH)
    a.box(-23, -22, -65, -59, 1, 4, PANEL)  # its back
    a.box(-16, -13, -57, -55, 0, 2, CRATE)
    a.box(-9, -6, -62, -61, 0, 3, PANEL)
    a.box(-2, 0, -59, -57, 0, 3, TECH)
    a.box(-17, -16, -52, -46, 0, 3, PANEL)
    a.box(-13, -10, -42, -40, 0, 2, CRATE)
    a.box(-36, -34, -41, -40, 0, 1, CRATE)


def square_plaza(a: Arena) -> Iterator[None]:
    """A wall on a low stage, to run around or along, and screens around the flags so that running straight for one is a risk."""
    _streets(a)
    yield
    _gate(a)
    a.box(-4, 4, -4, 4, 0, 1, TECH)
    a.box(-1, 0, -5, 5, 1, 5, PANEL)
    for side in (1, -1):
        with a.drawn(side):
            a.box(-14, -9, -11, -10, 0, 3, PANEL)
            a.box(-4, 4, -24, -23, 0, 6, PANEL)
            a.box(-10, -8, -20, -17, 0, 3, CRATE)
            a.box(-7, -5, -14, -13, 0, 2, CRATE)
    a.box(-30, -29, -4, 4, 0, 4, PANEL)
    a.box(-21, -20, 1, 9, 0, 3, TECH)
    a.box(-18, -17, -9, -2, 0, 3, PANEL)


def cellar(a: Arena) -> Iterator[None]:
    """Small rooms, with doors that never line up. The point is in the one in the middle."""
    a.floor([(-26, 26, -67, -29), (-39, -25, -46, -40), (-39, -25, -62, -56), (-39, -29, -62, -30)])
    yield
    for x in (-26, -18, -9):  # walls that go north, and their doors
        a.box(x, x + 1, -67, -34, 0, 5, PANEL)
    for y in (-35, -43, -54, -61):  # and east
        a.box(-26, 0, y, y + 1, 0, 5, PANEL)
    for x, y0, y1 in ((-26, -46, -43), (-26, -60, -57), (-18, -41, -38), (-18, -52, -49), (-18, -66, -63), (-9, -38, -35), (-9, -47, -44), (-9, -59, -56)):
        a.box(x, x + 1, y0, y1, 0, 4, None)
    for y, x0, x1 in ((-35, -23, -20), (-35, -15, -12), (-35, -2, 0), (-43, -24, -21), (-43, -12, -9), (-43, -5, -2), (-54, -21, -18), (-54, -6, -3), (-61, -25, -22), (-61, -13, -10), (-61, -2, 0)):
        a.box(x0, x1, y, y + 1, 0, 4, None)
    a.disc(0, -48, 0, 3.1, 0, 1, TECH)
    for x0, x1, y0, y1 in ((-16, -14, -50, -48), (-23, -21, -50, -48), (-14, -12, -58, -56), (-6, -4, -39, -37), (-6, -4, -65, -63)):
        a.box(x0, x1, y0, y1, 0, 2, CRATE)


def expanse(a: Arena) -> Iterator[None]:
    """One great hall with nowhere to hide around the point, and a stand in each corner to watch it from."""
    a.floor([(-39, 39, -68, -29)])
    yield
    a.disc(0, -48, 0, 3.6, 0, 1, TECH)
    for turn in (112, 180, 248):  # just enough to hold it behind
        a.disc(5.4 * math.cos(math.radians(turn)), -48 + 5.4 * math.sin(math.radians(turn)), 0, 1.3, 0, 2, CRATE)
    a.box(-39, -33, -68, -62, 0, 3, TECH)  # a stand, and the steps up to it
    for i in range(3):
        a.box(-33 + i, -32 + i, -68, -65, 0, 3 - i, FLOOR)
    a.box(-34, -33, -65, -62, 3, 4, CRATE)
    for x0, x1, y0, y1, up, look in (
        (-28, -23, -37, -36, 3, PANEL), (-16, -14, -41, -36, 3, PANEL), (-30, -28, -51, -45, 3, TECH), (-20, -18, -51, -46, 2, CRATE),
        (-25, -20, -60, -59, 3, PANEL), (-13, -11, -61, -56, 3, PANEL), (-3, 0, -65, -64, 3, PANEL), (-8, -4, -36, -34, 3, CRATE), (-36, -34, -55, -54, 1, CRATE),
        (-23, -21, -44, -42, 2, CRATE), (-12, -10, -48, -45, 2, CRATE), (-6, -3, -59, -57, 2, CRATE),
    ):
        a.box(x0, x1, y0, y1, 0, up, look)


def crossroads() -> Arena:
    return round_arena("Crossroads", "Two streets and a tower where they meet. A hall with a gallery at one end, and a yard full of containers at the other.",
                       square_block, gallery, yard)


def carousel() -> Arena:
    return round_arena("Carousel", "Six doors lead into the round hall, and whoever holds the flag there had better keep the pillar between them and the guns. Or take it to the gallery.",
                       square_drum, rotunda, gallery)


def bearpit() -> Arena:
    return round_arena("Bearpit", "One point is at the bottom of a pit, a single jump from the balcony around it. The other is in a round hall with six doors.",
                       square_terrace, pit, rotunda)


def stockyard() -> Arena:
    return round_arena("Stockyard", "One point is in there somewhere, behind the containers. So is somebody else. The other is at the bottom of a pit.",
                       square_stacks, yard, pit)


def wormhole() -> Arena:
    a = round_arena("Wormhole", "Beside each flag is a portal to the other end. It saves you the walk, and drops you in a corridor where somebody may be waiting.",
                    square_gates, terminal, gallery)
    # They come out beside the halls rather than in them. Otherwise everyone gets to both points in no time, and nobody can hold one.
    a.portal((-12, 22, 0), (-35, -46, 0))  # from the northern flag to the southern hall
    a.portal((-12, -23, 0), (-36, 46, 0))  # and the other way
    return a


def longreach() -> Arena:
    return round_arena("Longreach", "One point is out in the open, with fifty metres to look across on every side. The other is in a cellar full of small rooms. What have you brought?",
                       square_plaza, cellar, expanse)


def _front(a: Arena) -> None:
    """The wall with three doors between a base and its flag, in the larger arenas."""
    a.box(-70, -69, -11, 11, 0, 4, TECH)
    for y0, y1 in ((-9, -6), (-1, 1), (6, 9)):
        a.box(-70, -69, y0, y1, 0, 3, None)


def _warren(a: Arena) -> None:
    """Small rooms with doors that never line up, and the point in the one in the middle. Nobody sees further than across a room."""
    for x in (-20, -10):  # walls that go north, and their doors
        a.box(x, x + 1, -85, -37, 0, 5, PANEL)
    for y in (-45, -54, -67, -76):  # and east
        a.box(-29, 0, y, y + 1, 0, 5, PANEL)
    for x, *doors in ((-20, -42, -52, -58, -71, -83), (-10, -44, -49, -66, -75, -80)):
        for y in doors:
            a.box(x, x + 1, y, y + 3, 0, 4, None)
    for y, *doors in ((-45, -27, -14, -6), (-54, -24, -19, -9), (-67, -28, -14, -6), (-76, -24, -19, -3)):
        for x in doors:
            a.box(x, x + 3, y, y + 1, 0, 4, None)
    a.disc(0, -60, 0, 3.1, 0, 1, TECH)
    for x0, x1, y0, y1 in ((-16, -14, -61, -59), (-26, -24, -62, -60), (-15, -13, -73, -71), (-6, -4, -42, -40), (-26, -24, -81, -79), (-5, -3, -82, -80), (-15, -13, -51, -49)):
        a.box(x0, x1, y0, y1, 0, 2, CRATE)


def _range(a: Arena) -> None:
    """One great hall with little to hide behind, and stands in the corners to watch the point from."""
    a.disc(0, -60, 0, 3.6, 0, 1, TECH)
    for turn in (112, 180, 248):  # just enough to hold it behind
        a.disc(5.4 * math.cos(math.radians(turn)), -60 + 5.4 * math.sin(math.radians(turn)), 0, 1.3, 0, 2, CRATE)
    a.box(-37, -30, -87, -80, 0, 3, TECH)  # a stand, and the steps up to it
    for i in range(3):
        a.box(-30 + i, -29 + i, -87, -84, 0, 3 - i, FLOOR)
    a.box(-31, -30, -83, -80, 3, 4, CRATE)
    for x0, x1, y0, y1, up, look in (
        (-27, -21, -45, -44, 3, PANEL), (-15, -13, -52, -46, 3, PANEL), (-30, -28, -63, -56, 3, TECH), (-20, -18, -63, -58, 2, CRATE),
        (-26, -20, -74, -73, 3, PANEL), (-14, -12, -77, -71, 3, PANEL), (-4, 0, -82, -81, 3, PANEL), (-9, -4, -43, -41, 3, CRATE), (-35, -33, -70, -69, 1, CRATE),
        (-23, -21, -54, -52, 2, CRATE), (-12, -10, -61, -58, 2, CRATE), (-7, -4, -72, -70, 2, CRATE),
    ):
        a.box(x0, x1, y0, y1, 0, up, look)


def homestretch() -> Arena:
    """The one arena with a flag beside each base, and larger than the others. In the middle nobody is far from cover, nor from an enemy."""
    a = Arena("Homestretch", "Your flag is right outside your door, and nobody will stop you taking it. It is a long way from there. Go through the small rooms in the north, or across the open hall in the south?",
              base=(-77, 0, 0), flags=[(-61, 0, 1), (61, 0, 1)], points=[(0, 60, 1), (0, -60, 1)], reach=90, nav_nodes=400, path_width=56)
    a.across = 92
    a.floor([(-84, -69, -12, 12), (-71, -52, -17, 17), (-54, -28, -9, 9), (-30, 30, -26, 26), (-8, 8, -40, 40), (-30, 30, 36, 86), (-38, 38, -88, -36)])
    for side in (1, -1):
        with a.drawn(side):
            a.floor([
                (-69, -60, -76, -15), (-62, -28, -76, -67),  # an avenue round the outside
                (-50, -34, -52, -7), (-36, -28, -51, -43), (-36, -28, -23, -15),  # an alley full of corners, and its ways out
                (-62, -48, -45, -37),  # and between the two
            ])
    a.walls(6)
    _front(a)
    a.disc(-61, 0, 0, 2.5, 0, 1, TECH)
    a.box(-46, -45, -8, -1, 0, 4, PANEL)
    a.box(-38, -37, 1, 8, 0, 4, PANEL)
    for side in (1, -1):
        with a.drawn(side):
            a.box(-56, -54, -13, -11, 0, 2, CRATE)
            for i, y in enumerate((-13, -18, -24, -30, -36, -46)):  # the alley
                a.box(-49, -35, y, y + 1, 0, 6, PANEL)
                x = -46 if i % 2 else -41
                a.box(x, x + 3, y, y + 1, 0, 4, None)
            a.box(-43, -42, -24, -19, 0, 5, PANEL)
            a.box(-42, -41, -36, -31, 0, 5, PANEL)
            for y in (-24, -30):  # a second door, so that one way cannot be watched
                a.box(-49 if y == -24 else -38, -47 if y == -24 else -36, y, y + 1, 0, 4, None)
            a.box(-46, -44, -73, -72, 0, 1, CRATE)
            a.box(-4, 4, -32, -31, 0, 6, PANEL)  # nobody sees a point from the square
            a.box(-64, -61, -20, -19, 0, 6, PANEL)  # nor from one end of the avenue to the other
            a.box(-68, -64, -27, -26, 0, 6, PANEL)
            # The square: houses with streets between them that do not go straight on
            a.box(-26, -19, -19, -9, 0, 6, TECH)
            a.box(-13, -6, -13, -5, 0, 6, PANEL)
            a.box(-14, -7, -25, -19, 0, 6, PANEL)
            a.box(-3, 0, -20, -17, 0, 3, CRATE)
            a.box(-21, -19, -23, -21, 0, 2, CRATE)
            a.box(-16, -14, -5, -3, 0, 2, CRATE)
            a.box(-29, -27, -7, -5, 0, 1, CRATE)
    a.box(-19, -18, -4, 5, 0, 4, PANEL)
    a.box(-4, 4, -4, 4, 0, 1, TECH)
    a.box(-1, 0, -6, 6, 0, 5, PANEL)
    for x, y in ((-66, -32), (-64, -40), (-67, -50), (-64, -62)):  # the avenue in the south is open
        a.box(x, x + 2, y, y + 1, 0, 1, CRATE)
    _range(a)
    with a.drawn(-1):  # and the one in the north has bends
        for i, y in enumerate((-34, -50, -57, -64)):
            a.box(*((-68, -64) if i % 2 else (-65, -61)), y, y + 1, 0, 6, PANEL)
        for i, x in enumerate((-56, -47, -38)):
            a.box(x, x + 1, *((-75, -71) if i % 2 else (-72, -68)), 0, 6, PANEL)
        _warren(a)
    return a


def orbit() -> Arena:
    a = Arena("Orbit", "Everything goes round here. Follow the ring, cut through the middle, or let a portal change your mind for you about where you were going.",
              base=(-77, 0, 0), flags=[(-65, 0, 1), (65, 0, 1)], points=[(0, 54, 1), (0, -52, 1)], reach=86, nav_nodes=400, path_width=52)
    a.across = 86

    def height(x, y):
        r, u = math.hypot(x, y), math.degrees(math.atan2(abs(y), x))  # u is 0 towards a base and 90 towards a point
        if 68 <= x < 84 and abs(y) < 11 or 10 <= r < 21 or 29 <= r < 39 or 60 <= r < 73 and u < 60:
            return 0
        if 21 <= r < 29 and (abs(u - 45) < 7 or u > 82):
            return 0
        if 38 <= r < 61 and (r < 50 and 32 <= u < 41 or 47 <= r < 53 and 14 <= u < 41 or r >= 50 and 14 <= u < 22):  # an alley with corners
            return 0
        if y > 0 and u >= 56 and 38 <= r < 75:
            return 0
        if y < 0 and u >= 54 and 38 <= r < 74:
            return max(0, min(3, int((r - 60) // 3)))  # rows of seats
        return None
    a.ground(height)
    _front(a)
    a.disc(0, 0, 0, 10.5, -2, 7, TECH)
    a.disc(-65, 0, 0, 2.5, 0, 1, TECH)
    def polar(r0, r1, u0, u1, z0, z1, look=PANEL, south=False):
        def inside(x, y):
            r, u = math.hypot(x, y), math.degrees(math.atan2(abs(y), -x))
            return x < 0 and (y < 0) == south and r0 <= r < r1 and u0 <= u < u1
        a.where(inside, z0, z1, look)
    for south in (False, True):
        for r0, r1, u in ((60, 67, 16), (66, 73, 27), (60, 66, 40), (67, 73, 52)):  # the ring road
            polar(r0, r1, u, u + 1.6, 0, 6 if u in (27, 52) else 3, south=south)
        for r0, r1, u in ((29, 34, 8), (34, 39, 34), (29, 34, 62)):  # the inner ring
            polar(r0, r1, u, u + 3, 0, 4, TECH, south)
        for r0, r1, u in ((10, 16, 20), (15, 21, 66)):
            polar(r0, r1, u, u + 6, 0, 3, CRATE, south)
        for u, r0, r1 in ((23, 47, 50.5), (28, 49.5, 53), (33, 47, 50.5)):  # the alley
            polar(r0, r1, u, u + 1.8, 0, 5, south=south)
    # Rooms like a honeycomb in the north
    for r in (45, 61, 68):
        polar(r, r + 1.5, 56, 90.1, 0, 5)
    for u, doors in ((62, (50, 63, 70)), (69, (40, 56, 70)), (76, (46.5, 63)), (83, (39, 53, 69))):
        polar(38, 75, u, u + 1.5, 0, 5)
        for r in doors:
            polar(r, r + 3.2, u - 1, u + 2.6, 0, 4, None)
    for r, doors in ((45, (58, 71.5, 86)), (61, (64.5, 78, 86)), (68, (58, 72, 79))):
        for u in doors:
            polar(r - 0.5, r + 2, u, u + 190 / r, 0, 4, None)
    a.disc(0, 54, 0, 3.1, 0, 1, TECH)
    for x, y in ((-5, 49), (-5, 58), (-27, 48)):
        a.box(x - 1, x + 1, y - 1, y + 1, 0, 2, CRATE)
    # The south is a theatre, with the point on its stage
    a.disc(0, -52, 0, 3.6, 0, 1, TECH)
    for turn in (100, 180, 260):
        a.disc(5.4 * math.cos(math.radians(turn)), -52 + 5.4 * math.sin(math.radians(turn)), 0, 1.3, 0, 2, CRATE)
    for r, u0, u1, h in ((44, 58, 66, 3), (43, 78, 86, 3), (50, 70, 75, 3), (56, 60, 66, 2), (57, 80, 85, 2), (63, 70, 76, 3), (69, 60, 65, 4), (72, 80, 85, 4)):
        polar(r, r + 1.4, u0, u1, 0, h, south=True)
    a.box(-7, 0, -60, -59, 0, 5, PANEL)  # what is behind the actors
    a.box(-10, -9, -57, -50, 0, 4, PANEL)
    a.box(-4, 0, -44, -43, 0, 4, PANEL)
    a.portal((-46, 42, 0), (-46, -43, 0))
    return a


def undertow() -> Arena:
    a = Arena("Undertow", "A canyon runs between the two of you, with one point in the caves at its end and the other on a rock at the far side. Going down is easy.",
              base=(-77, 0, 0), flags=[(-62, 0, 1), (62, 0, 1)], points=[(0, 60, -5), (0, -62, 4)], reach=86, nav_nodes=400, path_width=52)
    a.across = 88

    def height(x, y):
        if 70 <= x < 84 and abs(y) < 11 or 50 <= x < 72 and abs(y) < 18 or 14 <= x < 52 and abs(y) < 32:
            return 0
        if 62 <= x < 72 and 18 <= y < 72:  # the avenue in the north
            return 0
        if 28 <= x < 62 and 62 <= y < 72:
            return -max(0, min(5, int((60 - x) // 4)))
        if 38 <= x < 48 and 18 <= y < 54 or 28 <= x < 48 and 46 <= y < 54:  # the alley, and the window at its end
            return 0
        if x < 28 and 40 <= y < 82:
            return -5
        if 10 <= x < 14 and 18 <= y < 32:  # steps out of the canyon
            return min(0, -5 + int((y - 18) // 2))
        if x < 14 and -38 <= y < 40:
            return max(-5, min(0, -5 + int((-20 - y) // 3)))
        if y < -36 and x < 44 and y >= -84:
            far = math.hypot(x, y + 62)
            if far < 8:
                return 4
            if abs(y + 62) < 2.6 and x < 15:
                return 4 - int((x - 7) // 2)
            if x < 2.6 and -55 < y < -46:
                return 4 - int((y + 55) // 2)
            if x >= 36 and y < -76:
                return 3
            if x >= 30 and y < -80:
                return 1 + int((x - 30) // 2) if x < 36 else 3
            return 0
        if 62 <= x < 72 and -72 <= y < -18 or 44 <= x < 62 and -72 <= y < -63:  # the avenue in the south
            return 0
        if 46 <= x < 55 and -54 <= y < -18 or 44 <= x < 55 and -54 <= y < -46:
            return 0
        return None
    a.ground(height)
    _front(a)
    a.disc(-62, 0, 0, 2.5, 0, 1, TECH)
    a.box(-7, 0, -11, 11, -5, 7, TECH)  # a tower in the canyon, and a bridge on either side of it
    for y in (12, -16):
        a.box(-14, 0, y, y + 4, -1, 0, TECH)
    a.box(-1, 0, 12, 14, 0, 2, CRATE)
    a.box(-1, 0, -14, -12, 0, 2, CRATE)
    for y0, y1 in ((-31, -23), (-21, -17), (-10, -3), (3, 11), (17, 24)):  # few places to look across from
        a.box(-16, -15, y0, y1, 0, 5, PANEL)
    # The banks
    for side in (1, -1):
        with a.drawn(side):
            a.box(-26, -18, 5, 13, 0, 6, PANEL)
            a.box(-38, -31, 9, 19, 0, 6, TECH)
            a.box(-27, -20, 20, 28, 0, 6, PANEL)
            a.box(-40, -35, 24, 25, 0, 6, PANEL)
            a.box(-49, -45, 13, 18, 0, 6, PANEL)
            a.box(-52, -51, 6, 12, 0, 4, PANEL)
            a.box(-31, -29, 4, 6, 0, 2, CRATE)
            a.box(-17, -15, 17, 19, 0, 1, CRATE)
            a.box(-56, -54, -14, -12, 0, 2, CRATE)
    a.box(-46, -45, -6, 6, 0, 4, PANEL)
    a.box(-40, -38, -2, 2, 0, 2, CRATE)
    a.box(-24, -23, -4, 4, 0, 4, PANEL)
    # The alleys
    for i, y in enumerate((21, 26, 31, 36, 41)):
        a.box(*((-49, -42) if i % 2 else (-45, -38)), y, y + 1, 0, 6, PANEL)
    a.box(-37, -36, 46, 51, 0, 5, PANEL)
    for i, y in enumerate((-22, -27, -32, -37, -42)):
        a.box(*((-55, -49) if i % 2 else (-52, -46)), y, y + 1, 0, 6, PANEL)
    # The avenues
    for i, y in enumerate((28, 40, 52)):
        a.box(*((-68, -64) if i % 2 else (-71, -67)), y, y + 1, 0, 4, PANEL)
    a.box(-66, -62, -20, -19, 0, 6, PANEL)
    a.box(-72, -67, -25, -24, 0, 6, PANEL)
    a.box(-66, -62, -39, -38, 0, 6, PANEL)
    a.box(-72, -67, -50, -49, 0, 6, PANEL)
    a.box(-54, -53, -69, -63, 0, 6, PANEL)
    a.box(-46, -45, -72, -67, 0, 6, PANEL)
    for x, y in ((-70, -34), (-65, -44), (-69, -56)):
        a.box(x, x + 2, y, y + 1, 0, 1, CRATE)
    # In the canyon
    for x0, x1, y in ((-9, 0, 20), (-14, -5, 34), (-14, -6, -19), (-7, 0, -27)):  # nobody sees from one end to the other
        a.box(x0, x1, y, y + 1, -5, 2, PANEL)
    for x, y in ((-12, -2), (-4, 26)):
        a.box(x, x + 2, y, y + 2, -5, -3, CRATE)
    # Caves
    for i, y in enumerate((46, 52, 67, 73, 78)):
        for x in range(-33 + 5 * (i % 2), 0, 10):
            a.box(max(x, -28), min(0, x + 7), y, y + 1, -5, 1, PANEL)
    for x, y0, y1 in ((-21, 40, 46), (-13, 47, 52), (-21, 53, 58), (-11, 55, 63), (-20, 61, 67), (-14, 68, 73), (-22, 74, 78), (-9, 78, 82)):
        a.box(x, x + 1, y0, y1, -5, 1, PANEL)
    a.disc(0, 60, 0, 3.1, -6, -5, TECH)
    a.box(-6, -4, 62, 64, -5, -3, CRATE)
    a.box(-5, -3, 54, 56, -5, -3, CRATE)
    # The rock, and the field around it
    a.box(-6, -4, -66, -65, 4, 6, CRATE)
    a.box(-5, -4, -59, -57, 4, 6, CRATE)
    a.box(-2, 0, -69, -68, 4, 6, CRATE)
    for x0, x1, y0, y1, up in ((-22, -20, -58, -52, 3), (-28, -22, -45, -44, 3), (-27, -25, -70, -65, 3), (-14, -12, -46, -43, 2), (-36, -34, -60, -56, 2), (-3, 0, -80, -79, 3), (-20, -18, -80, -78, 2)):
        a.box(x0, x1, y0, y1, 0, up, PANEL if up == 3 else CRATE)
    for x0, x1, y0, y1 in ((-19, -18, -50, -42), (-33, -32, -56, -47), (-31, -30, -76, -68), (-21, -20, -73, -66), (-12, -5, -42, -41), (-10, -3, -76, -75)):  # rocks too high to look over, or to get onto from the pad
        a.box(x0, x1, y0, y1, 0, 8, TECH)
    a.pad(-10, -72, 0, 11.5)
    a.pad(-13, -9, -5, 11.5)
    return a


def backstreets() -> Arena:
    a = Arena("Backstreets", "No street here goes where you want it to. There is a market in the north where nobody sees past the next stall, a park in the south, and roofs for those who like to watch.",
              base=(-77, 0, 0), flags=[(-61, 0, 1), (61, 0, 1)], points=[(0, 58, 1), (0, -58, 1)], reach=86, nav_nodes=400, path_width=54)
    a.across = 84
    R = math.sqrt(0.5)
    def height(x, y):
        if 68 <= x < 84 and abs(y) < 11:
            return 0
        if x >= 70 or abs(y) >= 80 or x + abs(y) >= 108:
            return None
        if x < 8 and abs(y) < 13:
            return None
        if 50 <= x < 70 and abs(y) < 14 or math.hypot(x, abs(y) - 58) < 10:
            return 0
        if y > 38 and x + y > 52 or y < -36 and x - y > 50:
            return 0
        p, q = (x + y) * R + 200 * 19 - 3, (x - y) * R + 200 * 19 - 3
        if p % 19 >= 7 and q % 19 >= 7:
            i, j = int(p // 19) - 200, int(q // 19) - 200
            return 4 if (i, j) in ROOFS else None
        return 0
    ROOFS = {(0, 2), (2, 0), (1, 1), (0, -1), (1, -1), (-1, 1)}
    a.ground(height, 7)
    _front(a)
    a.disc(-61, 0, 0, 2.5, 0, 1, TECH)
    def corner(x, y):  # walls half way across a street, on one side and then on the other
        if x > 0 or abs(y) > 40 or -x > 50 and abs(y) < 15 or height(-x, y) != 0:
            return False
        p, q = (y - x) * R + 200 * 19 - 3, (-x - y) * R + 200 * 19 - 3
        for along, over in ((p, q), (q, p)):
            if over % 19 < 7 and 12 <= along % 19 < 13.5:
                return over % 19 < 4 if int(along // 19) % 2 else over % 19 >= 3
        return False
    a.where(corner, 0, 5, TECH)
    def clear(x, y, r=5.5):
        return math.hypot(x, abs(y) - 58) > r
    # The market: rows of stalls
    for i, y in enumerate(range(40, 78, 6)):
        for k, x in enumerate(range(-68 + 4 * (i % 2), 0, 9)):
            x1 = min(0, x + 6)
            if height(-x, y + 1) == 0 and height(-x1 + 1, y + 1) == 0 and clear(x1, y + 1, 11 if y == 52 else 5.5) and clear((x + x1) / 2, y + 1):
                a.box(x, x1, y, y + 2, 0, 5 if (i + k) % 3 else 3, PANEL if (i + k) % 3 else CRATE)
                if (i + 2 * k) % 5 in (0, 2) and clear(x1, y + 4, 11):  # and boards between them, so that nobody sees along
                    a.box(x1 - 1, x1, y + 2, min(79, y + 6), 0, 5, PANEL)
    a.disc(0, 58, 0, 3.1, 0, 1, TECH)
    a.box(-6, -4, 60, 62, 0, 2, CRATE)
    a.box(-6, -4, 53, 55, 0, 2, CRATE)
    # The park: trees and hedges
    a.disc(0, -58, 0, 3.6, 0, 1, TECH)
    for turn in (112, 180, 248):
        a.disc(5.4 * math.cos(math.radians(turn)), -58 + 5.4 * math.sin(math.radians(turn)), 0, 1.3, 0, 2, CRATE)
    for x, y in ((-14, -47), (-24, -56), (-16, -68), (-35, -48), (-34, -66), (-46, -56), (-6, -76), (-7, -43)):
        a.disc(x, y, 0, 1.7, 0, 7, TECH)
    for x0, x1, y0, y1 in ((-22, -16, -61, -60), (-29, -28, -52, -46), (-30, -23, -72, -71), (-42, -36, -58, -57), (-13, -12, -75, -70), (-20, -13, -53, -52), (-52, -47, -48, -47)):
        a.box(x0, x1, y0, y1, 0, 3, PANEL)
    # The roofs, each with something to hide behind and a pad to get up there
    side, up = 5.7, 2.8  # metres across a street from the middle of a house, and along it
    for x, y in ((-49, 26), (-49, -27), (-23, 26), (-23, -27)):
        a.disc(x, y, 0, 1.6, 4, 6, CRATE)
        spots = [(x + side * i + up * j * k, y - side * i * j + up * k) for i in (1, -1) for j in (1, -1) for k in (1, -1)]
        free = [(round(px), round(py)) for px, py in spots
                if all((round(px) + dx, round(py) + dy, z) not in a.cells for dx in (-1, 0, 1) for dy in (-1, 0, 1) for z in range(7))]
        a.pad(*free[0], 0, 11.5)
    return a


# ---------- Towns, for one team to attack and the other to defend ----------
# Block looks, see "looks" in configs/defaults.json
STREET, PLASTER, FOOT, EAVES, BOXES, PLANKS, MARK_A, MARK_B, STONE, SQUARE, WINDOW, SHUTTERS = range(12)
Rect = Tuple[int, int, int, int]


class Town(Arena):
    """Streets cut out of houses. The attackers come from the west (red), and the flag is outside their base.

    Point A is the one that defenders reach sooner, and it is in the north. A town that was drawn the other
    way round is turned over with ``turn_over`` at the end.
    """

    doubled, look = False, "town"

    def __init__(self, name: str, about: str, base: Tuple[float, float, float], other: Tuple[float, float, float], flag: Tuple[float, float, float],
                 points: Sequence[Tuple[float, float, float]], middle: Tuple[float, float], path_width: float, houses: int = 6) -> None:
        super().__init__(name, about, base, flags=[flag], points=points, reach=64, nav_nodes=230, path_width=path_width)
        self.path = [base[:2], middle, other[:2]]
        self.other, self.houses = other, houses
        self.levels: Dict[Tuple[int, int], int] = {}
        self.paved: Dict[Tuple[int, int], int] = {}

    def other_base(self) -> List[float]:
        return list(self.other)

    def turn_over(self) -> "Town":
        """Swap north and south of all there is."""
        over = lambda p: (p[0], -p[1], *p[2:])
        self.cells = {(x, -1 - y, z): look for (x, y, z), look in self.cells.items()}
        self.base, self.other, self.flag = over(self.base), over(self.other), over(self.flag)
        self.flags, self.points, self.path = ([over(p) for p in places] for places in (self.flags, self.points, self.path))
        self.pads = [{**pad, "pos": list(over(pad["pos"]))} for pad in self.pads]
        self.portals = [{end: list(over(at)) for end, at in portal.items()} for portal in self.portals]
        return self

    def street(self, x0: int, x1: int, y0: int, y1: int, z: int = 0, look: int = STREET) -> None:
        for x in range(x0, x1):
            for y in range(y0, y1):
                self.levels[x, y], self.paved[x, y] = z, look

    def steps(self, x0: int, x1: int, y0: int, y1: int, low: int, high: int, towards: str, look: int = STONE) -> None:
        """Lay steps over a rectangle, from one height to another. ``towards`` is where the high end is: N, S, E or W."""
        long = x1 - x0 if towards in "EW" else y1 - y0
        for x in range(x0, x1):
            for y in range(y0, y1):
                along = {"E": x - x0, "W": x1 - 1 - x, "N": y - y0, "S": y1 - 1 - y}[towards]
                self.levels[x, y], self.paved[x, y] = low + round((high - low) * (along + 0.5) / long + 0.01), look

    def build(self) -> None:
        """Turn what has been laid into ground, with houses everywhere else."""
        levels = self.levels
        near = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        for (x, y), h in levels.items():
            low = min(levels.get((x + dx, y + dy), h) for dx, dy in near)
            for z in range(min(low, h) - 2, h - 1):
                self._put(x, y, z, STONE)
            self._put(x, y, h - 1, self.paved[x, y])
        rim = {(x + dx, y + dy) for x, y in levels for dx, dy in near} - set(levels)
        deep = {(x + dx, y + dy) for x, y in rim for dx in range(-5, 6) for dy in range(-5, 6)} - set(levels)
        for x, y in sorted(deep):
            around = [levels[c] for c in ((x + dx, y + dy) for dx, dy in near) if c in levels]
            wide = [levels[c] for c in ((x + dx, y + dy) for dx in range(-7, 8, 2) for dy in range(-7, 8, 2)) if c in levels]
            top = max(around + wide) + self.houses + (x // 9 * 7 + y // 8 * 5) % 3
            if not around:
                self._put(x, y, top - 1, EAVES)  # just the roof
                continue
            foot = min(around)
            for z in range(foot - 2, top):
                self._put(x, y, z, self._wall(x, y, z, max(h for h in around if h <= z) if z >= foot else z + 9, top))

    def _wall(self, x: int, y: int, z: int, floor: int, top: int) -> int:
        """Return what a wall is made of at some height. Every house is built the same way."""
        up = z - floor
        if z == top - 1:
            return EAVES
        if up <= 0:
            return FOOT if up == 0 else STONE
        if up == 3:  # which point is this?
            for (px, py, _), mark in zip(self.points, (MARK_A, MARK_B)):
                if math.dist((x, y), (px, py)) < 21.0:
                    return mark
        if up in (2, 5) and z < top - 1 and (x + y) % 4 == 1:
            return (WINDOW, SHUTTERS, SHUTTERS)[(x * 31 + y * 17 + z * 7) % 3]
        return PLASTER

    # ---------- Things in the streets ----------
    def height_at(self, x: float, y: float) -> int:
        return self.levels.get((math.floor(x), math.floor(y)), 0)

    def boxes(self, *spots: Tuple[int, ...]) -> None:
        """Stack crates: x, y, how wide, how deep, how high."""
        for x, y, w, d, h in spots:
            z = self.height_at(x, y)
            self.box(x, x + w, y, y + d, z, z + h, BOXES)

    def screen(self, x0: int, x1: int, y0: int, y1: int, high: int = 4, look: int = PLASTER) -> None:
        """A piece of wall in the open, dressed like the houses."""
        for x in range(x0, x1):
            for y in range(y0, y1):
                z0 = self.height_at(x, y)
                for up in range(high):
                    self._put(x, y, z0 + up, FOOT if up == 0 else EAVES if up == high - 1 and high > 2 else look)

    def arch(self, x0: int, x1: int, y0: int, y1: int, clear: int = 3, thick: int = 2) -> None:
        """Build over a street, so that nobody sees or throws far above it."""
        for x in range(x0, x1):
            for y in range(y0, y1):
                if (x, y) in self.levels:
                    z = self.levels[x, y] + clear
                    for up in range(thick):
                        self._put(x, y, z + up, PLANKS if up == 0 else EAVES if up == thick - 1 else PLASTER)

    def plinth(self, x: float, y: float, r: float, look: int = SQUARE) -> None:
        z = self.height_at(x, y)
        self.disc(x, y, 0, r, z, z + 1, look)


def saltmarket() -> Town:
    a = Town("Saltmarket", "Two squares, and three streets to choose from. The market is in the north, the salt yard in the south, and a fountain in between where everybody meets sooner or later.",
             base=(-47, 0, 0), other=(51, 5, 0), flag=(-41, 0, 1), points=[(15, 31, 1), (14, -31, 1)], middle=(-8, 0), path_width=36)
    for rect in ((-46, -40, 9, 27), (-46, -17, 26, 33), (-22, -14, 31, 41), (-15, 5, 35, 41),  # the long way north
                 (-38, -19, -3, 4), (-9, -3, 6, 25), (-9, 5, 20, 26),  # the middle, and the short way from it
                 (-46, -40, -26, -9), (-46, -13, -33, -26), (-15, 4, -37, -30), (-20, -14, -27, -5),  # the south
                 (-5, 1, -20, -5), (-5, 5, -24, -18),
                 (6, 20, -3, 4), (19, 27, -16, 17), (26, 37, -3, 4), (19, 26, 16, 21), (19, 26, -20, -15),  # behind the points
                 (40, 46, 8, 35), (26, 46, 29, 35), (40, 46, -36, -8), (25, 46, -36, -30)):
        a.street(*rect)
    for rect in ((-52, -37, -9, 10), (-20, 7, -7, 8), (4, 27, 20, 42), (3, 26, -42, -19), (36, 47, -9, 10), (46, 58, -3, 13)):
        a.street(*rect, look=SQUARE)
    a.build()
    a.plinth(-41, 0, 2.5)
    for x, y, _ in a.points:
        a.plinth(x, y, 3.2)
    # The fountain
    a.disc(-7, 0.5, 0, 3.0, 0, 1, STONE)
    a.disc(-7, 0.5, 0, 1.2, 1, 5, STONE)
    a.screen(-1, 1, 3, 8)
    a.screen(-1, 1, -7, -3)
    a.boxes((-17, 5, 3, 2, 2), (-18, -6, 2, 2, 1), (3, 4, 2, 2, 2), (-25, 2, 2, 2, 2), (-34, -3, 2, 2, 1), (9, 2, 2, 2, 1), (16, -3, 2, 2, 1))
    for x, y in ((-30, -3), (12, -3), (30, 0)):  # so that nobody sees from base to base
        a.screen(x, x + 1, y, y + 4)
    a.screen(-37, -36, -7, -3, 3)
    a.screen(-37, -36, 4, 8, 3)
    # The long way, and the short one
    a.boxes((-43, 18, 2, 2, 2), (-33, 26, 2, 3, 2), (-26, 31, 2, 2, 1), (-22, 38, 3, 3, 2), (-8, 35, 2, 2, 2), (-9, 14, 2, 2, 1), (-2, 24, 2, 2, 2))
    a.arch(-46, -40, 12, 15)
    a.arch(1, 4, 35, 41)
    a.arch(2, 4, 20, 26)
    # The market: stalls round the point
    for x, y, w, d in ((8, 24, 4, 2), (8, 37, 2, 3), (18, 36, 4, 2), (21, 25, 2, 4), (13, 25, 2, 1), (10, 30, 1, 3), (18, 31, 1, 2)):
        a.boxes((x, y, w, d, 2))
    a.screen(14, 18, 38, 39)
    a.screen(23, 25, 32, 33, 3)
    # The south
    a.arch(-46, -13, -33, -27, 3, 3)
    a.boxes((-44, -20, 2, 2, 2), (-35, -28, 2, 2, 1), (-26, -33, 2, 3, 2), (-18, -29, 2, 2, 2), (-8, -37, 2, 3, 2), (-19, -14, 2, 2, 2), (-5, -13, 2, 2, 1))
    a.arch(0, 3, -37, -30)
    a.arch(2, 4, -24, -18)
    # The salt yard: heaps, and a shed one can look out of
    a.disc(8, -24, 0, 1.8, 0, 2, SQUARE)
    a.disc(20, -37, 0, 2.2, 0, 3, SQUARE)
    a.disc(7, -38, 0, 1.6, 0, 2, SQUARE)
    a.boxes((17, -28, 2, 3, 2), (10, -34, 2, 2, 2), (18, -33, 1, 2, 2), (11, -28, 3, 1, 1), (22, -25, 2, 2, 2))
    a.screen(12, 16, -39, -38)
    a.screen(11, 17, -25, -24, 3)
    a.screen(20, 21, -35, -30, 3)
    # Behind the points
    a.screen(19, 23, 6, 7)
    a.screen(23, 27, -7, -6)
    a.boxes((22, 10, 2, 2, 2), (23, -12, 2, 2, 2), (33, -3, 2, 2, 1), (43, 20, 2, 2, 2), (34, 29, 2, 2, 2), (43, -22, 2, 2, 2), (33, -32, 2, 2, 2), (39, 4, 2, 2, 2), (39, -6, 2, 2, 2))
    return a


def terraces() -> Town:
    a = Town("Terraces", "A town on a hill. One point is up on the highest terrace, the other down in the garden. The balcony between them sees a little of both, and there is a quick way up for those who do not mind being heard.",
             base=(-47, 0, 0), other=(54, -9, 4), flag=(-41, 0, 1), points=[(16, -29, 1), (11, 28, 7)], middle=(-8, 0), path_width=36, houses=5)
    a.street(-37, -30, -4, 4)
    a.steps(-30, -16, -4, 4, 0, 4, "E")
    a.steps(-12, -6, 9, 14, 4, 6, "N")
    a.street(-12, 3, 14, 21, 6)
    a.street(-46, -40, 9, 29)
    a.street(-46, -20, 28, 35)
    a.steps(-20, -3, 28, 34, 0, 6, "E")
    a.street(-3, 3, 28, 34, 6)
    a.street(-22, -10, 34, 42)  # below the ledge
    a.street(-10, 3, 36, 42, 6, PLANKS)
    a.street(-46, -40, -28, -8)
    a.street(-46, -8, -35, -28)
    a.street(-9, 4, -39, -31)
    a.steps(-13, -7, -18, -9, 0, 4, "N")
    a.street(-13, 4, -25, -18)
    a.street(-1, 19, -3, 4, 4)
    a.street(18, 27, -9, 12, 4)
    a.street(26, 39, -4, 4, 4)
    a.steps(19, 26, 11, 16, 4, 6, "N")
    a.steps(19, 26, -18, -9, 0, 4, "N")
    a.street(40, 46, 8, 34, 4)
    a.steps(34, 40, 28, 34, 4, 6, "W")
    a.street(26, 34, 28, 34, 6)
    a.steps(40, 46, -17, -8, 0, 4, "N")
    a.street(40, 46, -35, -17)
    a.street(25, 46, -35, -29)
    for x0, x1, y0, y1, z in ((-52, -36, -9, 9, 0), (-16, 0, -9, 9, 4), (2, 27, 16, 41, 6), (3, 26, -41, -18, 0), (38, 49, -8, 8, 4), (48, 60, -17, -1, 4)):
        a.street(x0, x1, y0, y1, z, SQUARE)
    a.build()
    a.plinth(-41, 0, 2.5)
    for x, y, _ in a.points:
        a.plinth(x, y, 3.2)
    a.pad(-12, 38, 0, 12.0)
    a.boxes((-19, 35, 2, 2, 2), (-6, 40, 2, 2, 2))
    # The balcony
    a.screen(-9, -5, 0, 1)
    a.screen(-1, 0, 4, 8, 3)
    a.screen(-1, 0, -8, -4, 3)
    a.boxes((-15, 6, 2, 2, 2), (-15, -8, 2, 2, 1), (-4, -7, 2, 2, 2), (-34, 2, 2, 2, 2), (5, 2, 2, 2, 2), (13, -3, 2, 2, 1), (-4, 5, 2, 2, 1))
    for x, y in ((9, -3), (32, 0)):  # so that nobody sees from base to base
        a.screen(x, x + 1, y, y + 4)
    a.arch(-30, -27, -4, 4, 4)
    # Up to the high terrace
    a.boxes((-43, 18, 2, 2, 2), (-33, 28, 2, 3, 2), (-26, 33, 2, 2, 1), (-9, 18, 2, 2, 2), (-2, 14, 2, 2, 1), (-2, 32, 2, 2, 1))
    a.arch(-46, -40, 12, 15)
    a.arch(0, 2, 28, 34, 4)
    a.arch(0, 2, 14, 21, 4)
    a.boxes((7, 21, 3, 2, 2), (6, 34, 2, 3, 2), (18, 33, 3, 2, 2), (20, 23, 2, 3, 2), (6, 28, 1, 3, 2), (13, 22, 2, 1, 1), (23, 37, 2, 2, 2))
    a.screen(12, 16, 36, 37)
    a.screen(4, 6, 26, 27, 3)
    a.screen(20, 21, 27, 32, 3)
    # Down in the garden: beds with a stone edge, and trees
    a.arch(-46, -10, -35, -29, 3, 3)
    a.boxes((-44, -18, 2, 2, 2), (-34, -30, 2, 2, 2), (-24, -35, 2, 3, 2), (-14, -30, 2, 2, 1), (-4, -39, 2, 3, 2), (-9, -24, 2, 2, 2))
    a.arch(1, 3, -39, -31)
    a.arch(1, 3, -25, -18)
    for x0, x1, y0, y1 in ((6, 9, -24, -22), (6, 8, -38, -35), (18, 21, -37, -35), (19, 21, -27, -23), (9, 10, -31, -28), (20, 21, -31, -29)):
        a.box(x0, x1, y0, y1, 0, 2, STONE)
    a.disc(13, -22.5, 0, 1.2, 0, 5, PLANKS)
    a.screen(12, 16, -38, -37)
    # Behind the points
    a.screen(18, 23, 4, 5)
    a.screen(22, 27, -5, -4)
    a.screen(29, 30, -35, -31)
    a.screen(-29, -28, -32, -28, 3)
    a.boxes((24, 6, 2, 2, 2), (18, -7, 2, 2, 2), (35, -4, 2, 2, 1), (43, 18, 2, 2, 2), (30, 28, 2, 2, 2), (43, -26, 2, 2, 2), (34, -31, 2, 2, 2), (41, 4, 2, 2, 2), (41, -6, 2, 2, 2))
    return a.turn_over()


def quayside() -> Town:
    a = Town("Quayside", "They have drained the canal. Cross it by one of three bridges, or go along the bottom and come up where nobody looks. One point is in the boathouse, the other out on the quay.",
             base=(-50, 0, 0), other=(54, -10, 0), flag=(-44, 0, 1), points=[(19, -30, 1), (19, 29, 1)], middle=(-9, 0), path_width=36)
    a.street(-41, -33, -34, 35)
    for y0, y1 in ((24, 31), (-4, 4), (-33, -26)):
        a.street(-34, -20, y0, y1)
    a.street(-21, -14, -37, 38)
    a.street(-14, -4, -37, 38, -4, STONE)
    a.street(-4, 3, -37, 38)
    a.steps(-14, -11, 6, 15, -4, 0, "S")
    a.steps(-14, -11, -14, -5, -4, 0, "N")
    a.steps(-7, -4, 13, 22, -4, 0, "N")
    a.steps(-7, -4, -21, -12, -4, 0, "S")
    a.street(3, 16, -4, 4)
    a.street(15, 23, -13, 13)
    a.street(15, 21, 12, 19)
    a.street(15, 21, -19, -12)
    a.street(22, 38, -4, 4)
    a.street(38, 44, 9, 35)
    a.street(30, 44, 29, 35)
    a.street(38, 44, -36, -9)
    a.street(30, 44, -36, -30)
    a.street(2, 9, 24, 31)
    a.street(2, 9, -33, -26)
    a.street(-56, -40, -9, 9, look=SQUARE)
    a.street(8, 31, 18, 41, look=PLANKS)
    a.street(8, 31, -42, -18, look=SQUARE)
    a.street(36, 49, -9, 9, look=SQUARE)
    a.street(48, 60, -18, -2, look=SQUARE)
    a.build()
    a.plinth(-44, 0, 2.5)
    a.plinth(19, 29, 3.2, STONE)
    a.plinth(19, -30, 3.2, STONE)
    for y0, y1 in ((25, 30), (-3, 3), (-32, -27)):  # bridges
        a.box(-14, -4, y0, y1, -1, 0, PLANKS)
        for y in (y0, y1 - 1):
            for x in (-14, -10, -5):
                a.box(x, x + 1, y, y + 1, 0, 1, STONE)
    a.portal((-37, 32, 0), (-37, -32, 0))
    # Kiosks along the banks, so that nobody sees all the way down
    for y in (14, -15):
        a.screen(-21, -17, y, y + 1)
        a.screen(-1, 3, y - 2, y - 1)
    for y in (20, -21):
        a.screen(-18, -14, y, y + 1)
        a.screen(-4, 0, y + 1, y + 2)
    a.screen(-18, -14, 7, 8, 3)
    a.screen(-4, 0, -9, -8, 3)
    a.boxes((-20, 34, 3, 2, 2), (-20, -36, 3, 2, 2), (-3, 34, 3, 2, 2), (-2, -36, 3, 2, 2), (-3, 5, 2, 2, 2), (-19, -7, 2, 2, 2), (0, -6, 2, 2, 1))
    a.boxes((-12, 33, 3, 2, 2), (-9, 17, 2, 2, 2), (-10, 5, 3, 2, 1), (-9, -9, 2, 3, 2), (-12, -19, 2, 2, 2), (-9, -35, 3, 2, 2))
    a.screen(-39, -37, 12, 13)
    a.screen(-36, -34, 18, 19)
    a.screen(-39, -37, -13, -12)
    a.screen(-36, -34, -19, -18)
    a.boxes((-29, 24, 2, 2, 2), (-23, 2, 2, 2, 2), (-29, -28, 2, 2, 2), (-36, 6, 2, 2, 1), (-36, -8, 2, 2, 1))
    for x, y in ((-25, 27), (-26, -4), (-25, -33), (9, 0), (29, -4)):  # so that nobody sees from street to street
        a.screen(x, x + 1, y, y + 4)
    a.arch(-30, -27, 24, 31)
    a.arch(-30, -27, -4, 4)
    a.arch(-30, -27, -33, -26)
    # The boathouse, with a roof on posts and a boat being mended
    a.arch(4, 7, 24, 31)
    a.arch(15, 21, 15, 18)
    a.where(lambda x, y: 8 <= x < 31 and 18 <= y < 41 and not (15 <= x < 23 and 25 <= y < 33), 6, 7, PLANKS)
    for x in (11, 27):
        for y in (22, 36):
            a.box(x, x + 1, y, y + 1, 0, 6, PLANKS)
    a.box(10, 13, 27, 34, 0, 2, PLANKS)
    a.box(11, 12, 34, 36, 0, 2, PLANKS)
    a.boxes((16, 21, 3, 2, 2), (23, 33, 2, 3, 2), (24, 24, 2, 2, 2), (15, 36, 3, 2, 2), (22, 28, 1, 3, 2), (16, 33, 2, 1, 1), (28, 38, 2, 2, 2))
    # The quay: bollards, nets and a crane
    a.arch(4, 7, -33, -26)
    a.arch(15, 21, -18, -15)
    a.box(10, 12, -40, -38, 0, 9, PLANKS)
    a.box(10, 20, -39, -38, 8, 9, PLANKS)
    a.boxes((11, -26, 2, 3, 2), (15, -36, 3, 2, 2), (23, -28, 2, 3, 2), (22, -33, 1, 2, 2), (15, -31, 1, 3, 2), (26, -39, 3, 3, 2), (26, -22, 2, 2, 2))
    a.screen(18, 22, -38, -37)
    a.screen(14, 21, -24, -23, 3)
    a.screen(25, 26, -34, -28, 3)
    # Behind the points
    a.screen(15, 19, 6, 7)
    a.screen(19, 23, -7, -6)
    a.boxes((18, 9, 2, 2, 2), (19, -10, 2, 2, 2), (33, 2, 2, 2, 1), (41, 20, 2, 2, 2), (34, 29, 2, 2, 2), (41, -22, 2, 2, 2), (34, -32, 2, 2, 2), (39, 4, 2, 2, 2), (39, -6, 2, 2, 2))
    return a.turn_over()


ARENAS = {f.__name__: f for f in (
    reactor, skyline, ziggurat, pinball, trench, warp_works, frontier, switchback, canyon, dockyard,
    crossroads, carousel, bearpit, stockyard, wormhole, longreach, homestretch, orbit, undertow, backstreets,
    saltmarket, terraces, quayside,
)}


OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E", "north": "south", "south": "north", "east": "west", "west": "east",
            "red_area": "blue_area", "blue_area": "red_area"}


def matching(node: dict, mirrored: bool) -> dict:
    """Return the tactical point in the same place on the other team's side."""
    tags, flip = [], 1 if mirrored else -1
    swaps = {k: v for k, v in OPPOSITE.items() if not mirrored or k[0] not in "NSns"}
    for tag in node["tags"]:
        kind, _, value = tag.partition(":")
        if kind == "corner":
            value = "".join(swaps.get(c, c) for c in value)
        tags.append(f"{kind}:{swaps.get(value, value)}" if value else kind)
    x, y, z = node["pos"]
    fx, fy, fz = node["facing"]
    return {**node, "id": node["id"] + "_turned", "pos": [-x, flip * y, z], "facing": [-fx, flip * fy, fz], "tags": tags}


def _spread_out(nodes: List[dict], count: int) -> List[dict]:
    """Choose points that are as far from each other as possible, one at a time."""
    left = {i: math.inf for i in range(len(nodes))}  # to the nearest one chosen
    chosen = []
    while left and len(chosen) < count:
        best = max(left, key=left.get)
        if left.pop(best) <= 0.5:
            break  # only other sides of the same spots remain
        chosen.append(nodes[best])
        for i in left:
            left[i] = min(left[i], math.dist(nodes[i]["pos"], nodes[best]["pos"]))
    return chosen


def add_tactical_points(path: Path, count: int = NAV_NODES) -> None:
    """Add cover positions for the bots, spread out and only where they can get to."""
    data = json.loads(path.read_text())
    mapdata = load_from_file(str(path))
    solid = {tuple(round(p - 0.5) for p in block.pos) for block in mapdata.blocks}
    nav = SurfaceNav(solid, 1.0, mapdata.pads, mapdata.portals, path=mapdata.path)
    nav.limit_to(mapdata.places())
    nodes = [
        n for n in build_nav_graph(path)["nodes"]
        if (nav.cell_at((n["pos"][0], n["pos"][1], math.floor(n["pos"][2])))) in nav.reachable
    ]
    # Choose them on the red side and copy them for blue, so neither side has better ones.
    alike = not mapdata.assault
    nodes = [n for n in nodes if n["pos"][0] < 0 or not alike]
    random.Random(1).shuffle(nodes)
    nodes = sorted(_spread_out([n for n in nodes if "cover" in n["tags"]] or nodes, count // 2 if alike else count), key=lambda n: n["id"])
    data["nav"] = {"nodes": nodes + [matching(n, bool(mapdata.capture_points)) for n in nodes if alike]}
    path.write_text(json.dumps(data, separators=(",", ":")).replace("},{", "},\n{") + "\n")


def main() -> None:
    MAPS.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ARENAS:
        with tempfile.TemporaryDirectory() as folder:
            draft = Path(folder) / f"{name}.json"
            arena = ARENAS[name]()
            draft.write_text(json.dumps(arena.to_dict()))
            add_tactical_points(draft, arena.nav_nodes)
            (MAPS / f"{name}.json").write_text(draft.read_text())
        print(f"configs/maps/{name}.json: {(MAPS / f'{name}.json').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
