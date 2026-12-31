#!/usr/bin/env python3
"""Generate the flag: shape and paint.

Run from the project root after changing it:
    python tools/make_flag.py

Writes models/flag.glb and models/textures/flag_*.jpg. The images work like the
robot's (see make_robot_textures.py): the game adds the colour.

A banner on a steel pole with a light on top. The cloth is cut into upright
strips, each hanging on the one before it, so that the game can make it wave by
turning them a little (see render/flag.py). They are not flat, but follow a
wave of their own, or the light would show every fold as an edge.
Modelled in metres with z up, standing on the floor.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from make_robot_textures import DARK, ROOT, STEEL, WHITE, Chart, MeshRows, Paint, pack_glb, place, save_sheets
from render.flag import STRIPS

TARGET = ROOT / "models" / "flag.glb"
SHEET = 1024
SIDES = 20
LONG, TALL = 1.20, 0.78  # of the cloth, in metres
TOP = 1.78  # its upper edge at the pole
POLE = 0.021
SAG = 0.07  # how much lower the far end hangs
NOTCH = 0.28  # how deep the tail is cut in
THICK = 0.008
ROWS = 8


# ---------- Paint ----------
def paint_cloth(p: Paint) -> None:  # x from the pole, both from the middle of the cloth
    x, y = p.x + LONG / 2, p.y
    p.armour(np.ones_like(x), 0.95)
    p.rough[:] = 0.75
    p.glow[:] = 0.5  # a little, to be seen in the shade as well
    p.height += 0.5 * np.sin(x * 2 * math.pi / 0.006) + 0.5 * np.sin(y * 2 * math.pi / 0.006)  # the weave
    # Distance to the edge, which goes in at the tail.
    tail = (LONG - NOTCH * (1 - 2 * np.abs(y) / TALL) - x) / math.hypot(1, 2 * NOTCH / TALL)
    edge = np.minimum(np.minimum(TALL / 2 - np.abs(y), tail), x)
    p.fill((edge < 0.052).astype(float), DARK, rough=0.7)
    p.light(((edge > 0.026) & (edge < 0.036)).astype(float))
    p.fill((x < 0.03).astype(float), DARK, rough=0.7)  # where it goes round the pole
    for side in (-1, 1):
        for k in range(3):
            p.bolt(-LONG / 2 + 0.015, side * (0.06 + 0.11 * k), 0.007)
    # A target with an arrowhead on either side of it.
    mx, my = (x - 0.47) / 1.18, y / 1.18
    far = np.hypot(mx, my)
    p.fill((far < 0.185).astype(float), DARK, rough=0.6)
    for r0, r1 in ((0.145, 0.168), (0.0, 0.034)):
        p.light(((far >= r0) & (far < r1)).astype(float))
    p.fill(((far >= 0.075) & (far < 0.112)).astype(float), WHITE, rough=0.6)
    gaps = (np.minimum(np.abs(mx), np.abs(my)) < 0.012) & (far > 0.05) & (far < 0.175)
    p.fill(gaps.astype(float), DARK, rough=0.6)
    for way, start in ((-1, 0.135), (1, 0.805)):
        arrow = np.abs((x - start) * way + 0.75 * np.abs(y)) < 0.017
        p.fill((arrow & (np.abs(y) < 0.10)).astype(float), DARK, rough=0.6)


def paint_pole(p: Paint) -> None:  # y is the height
    p.fill(np.ones_like(p.x), STEEL, rough=0.28, metal=0.55)
    for y in (0.30, 0.62, 0.94):
        p.groove(p.band(y, y + 0.006))
        p.fill(p.band(y + 0.03, y + 0.05), DARK, rough=0.4)


def paint_fitting(p: Paint) -> None:
    p.fill(np.ones_like(p.x), DARK, rough=0.42, metal=0.25)
    p.light(p.band(0.022, 0.034))
    p.fill(p.band(0.060, 0.075), STEEL, rough=0.3, metal=0.5)


def paint_top(p: Paint) -> None:
    p.fill(np.ones_like(p.x), DARK, rough=0.4, metal=0.2)
    p.fill(p.ring(0.075, 1), STEEL, rough=0.3, metal=0.5)
    p.light(p.ring(0.095, 0.107))


def paint_lamp(p: Paint) -> None:
    p.light(np.ones_like(p.x))


CHARTS: Dict[str, Chart] = {
    "cloth": Chart((0, 0, 1024, 662), paint_cloth, LONG / 2, (-TALL / 2, TALL / 2), False),
    "pole": Chart((0, 662, 128, 362), paint_pole, POLE, (0.0, 1.9), True),
    "fitting": Chart((128, 662, 384, 128), paint_fitting, 0.06, (0.0, 0.1), True),
    "top": Chart((512, 662, 256, 256), paint_top, 0.15, (-0.15, 0.15), False),
    "lamp": Chart((768, 662, 64, 64), paint_lamp, 0.06, (0.0, 0.2), True),
}


# ---------- Shape ----------
def _flip(v: np.ndarray) -> np.ndarray:
    """glTF has y up."""
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def _quad(rows: MeshRows, part: str, points: Sequence, normals: Sequence, uv: Sequence, up: Sequence[float]) -> None:
    points, normals, uv, up = (np.asarray(v, float) for v in (points, normals, uv, up))
    atlas = place(CHARTS[part], uv[:, 0], uv[:, 1], SHEET)
    for tri in ([0, 1, 2], [0, 2, 3]):
        if np.linalg.norm(np.cross(points[tri][1] - points[tri][0], points[tri][2] - points[tri][0])) > 1e-9:
            rows.add(_flip(points[tri]), _flip(normals[tri]), atlas[tri], _flip(up))


def _turned(rows: MeshRows, part: str, profile: List[Tuple[float, float]], sides: int = SIDES) -> None:
    """Add something round that stands up: heights, each with how thick it is there."""
    begin = profile[0][0]
    for (z0, r0), (z1, r1) in zip(profile, profile[1:]):
        slope = np.array([z1 - z0, r0 - r1])
        out, rise = slope / (np.linalg.norm(slope) or 1.0)
        for i in range(sides):
            (c0, s0), (c1, s1) = ((math.cos(2 * math.pi * k / sides), math.sin(2 * math.pi * k / sides)) for k in (i, i + 1))
            _quad(rows, part, [(c0 * r0, s0 * r0, z0), (c1 * r0, s1 * r0, z0), (c1 * r1, s1 * r1, z1), (c0 * r1, s0 * r1, z1)],
                  [(c * out, s * out, rise) for c, s in ((c0, s0), (c1, s1), (c1, s1), (c0, s0))],
                  [(i / sides, z0 - begin), ((i + 1) / sides, z0 - begin), ((i + 1) / sides, z1 - begin), (i / sides, z1 - begin)], (0, 0, 1))


def _lid(rows: MeshRows, part: str, z: float, r: float, way: int = 1) -> None:
    for i in range(SIDES):
        spots = [(0.0, 0.0), *((r * math.cos(2 * math.pi * k / SIDES), r * math.sin(2 * math.pi * k / SIDES)) for k in (i, i + 1)), (0.0, 0.0)]
        _quad(rows, part, [(x, y, z) for x, y in spots], [(0, 0, way)] * 4, spots, (0, 1, 0))


def pole() -> MeshRows:
    rows = MeshRows()
    _turned(rows, "fitting", [(0.0, 0.125), (0.035, 0.125), (0.055, 0.105)])  # what it stands on
    _lid(rows, "top", 0.055, 0.105)
    _turned(rows, "fitting", [(0.055, 0.045), (0.13, 0.032), (0.14, POLE)])
    _turned(rows, "pole", [(0.13, POLE), (1.84, POLE)], 12)
    for z in (TOP - TALL - 0.055, TOP - 0.02):  # clamps above and below the cloth
        _turned(rows, "fitting", [(z, POLE), (z + 0.004, 0.036), (z + 0.071, 0.036), (z + 0.075, POLE)])
    # The light on top, in a cup and under a cap
    _turned(rows, "fitting", [(1.835, POLE), (1.86, 0.052), (1.875, 0.056)])
    _turned(rows, "lamp", [(1.875 + 0.05 * (1 - math.cos(a)), 0.052 * math.sin(a) + 1e-4) for a in np.linspace(0.35 * math.pi, math.pi, 8)])
    return rows


def _wave(x: float) -> float:
    """How far the cloth stands out to the side, at a distance from the pole."""
    return 0.045 * math.sin(2 * math.pi * x / 0.74) * min(1.0, x / 0.35)


def _end(y: float) -> float:
    """How far from the pole the cloth ends, at a height from its middle."""
    return LONG - NOTCH * (1 - 2 * abs(y) / TALL)


def cloth() -> Tuple[List[MeshRows], List[Tuple[float, float, float]]]:
    """Return the strips, and where each hangs on the one before it."""
    heights = np.linspace(-TALL / 2, TALL / 2, 2 * ROWS + 1)
    cuts = np.linspace(0.0, LONG, STRIPS + 1)
    hinges = [np.array([x, _wave(x), 0.0]) for x in cuts]
    strips = []
    for x0, x1, hinge in zip(cuts, cuts[1:], hinges):
        rows = MeshRows()

        def spot(x: float, y: float, side: int) -> Tuple[np.ndarray, np.ndarray]:
            slope = (_wave(x + 1e-4) - _wave(x - 1e-4)) / 2e-4
            out = np.array([-slope, 1.0, 0.0]) / math.hypot(slope, 1.0) * side
            z = TOP - TALL / 2 + y - SAG * (x / LONG) ** 2
            return np.array([x, _wave(x), z]) + out * THICK / 2 - hinge, out

        for low, high in zip(heights, heights[1:]):
            corners = [(min(x0, _end(low)), low), (min(x1, _end(low)), low), (min(x1, _end(high)), high), (min(x0, _end(high)), high)]
            for side in (-1, 1):
                made = [spot(x, y, side) for x, y in corners]
                _quad(rows, "cloth", [m[0] for m in made], [m[1] for m in made], [(x - LONG / 2, y) for x, y in corners], (0, 0, 1))
        strips.append(rows)
    return strips, [tuple(hinges[0])] + [tuple(b - a) for a, b in zip(hinges, hinges[1:-1])]


def main() -> None:
    save_sheets("flag", CHARTS, SHEET)
    strips, hinges = cloth()
    meshes = [("pole", pole()), *((f"cloth{i}", s) for i, s in enumerate(strips))]
    nodes = [{"name": "Flag", "children": [1, 2]}, {"name": "Pole", "mesh": 0}]
    for i, (x, y, z) in enumerate(hinges):
        nodes.append({"name": f"Cloth{i}", "mesh": i + 1, "translation": [x, z, -y], **({"children": [i + 3]} if i + 1 < STRIPS else {})})
    TARGET.write_bytes(pack_glb("tools/make_flag.py", "Flag", {"scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes}, meshes))
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
