#!/usr/bin/env python3
"""Generate what makes one blaster look different from another: shape and paint.

Run from the project root after changing it:
    python tools/make_blasters.py

Writes models/blasters.glb and models/textures/blasters_*.jpg, which the game
paints in team colours like the robot (see make_robot_textures.py). They go over
the end of the robot's arm: a node for each, and one named "<blaster>-muzzle"
where its shots come out.

Modelled in metres around the robot's Blaster node: y goes forward along the
barrel, whose tip is at 0, and z is up.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from game.blasters import LONGSHOT, PULSE, SCATTER
from make_robot_textures import DARK, ROOT, STEEL, WHITE, Chart, MeshRows, Paint, pack_glb, place, save_sheets, smooth

TARGET = ROOT / "models" / "blasters.glb"
SHEET = 1024
Painter = Callable[[Paint], None]
SIDES = 20
MUZZLES = {PULSE: 0.19, SCATTER: 0.05, LONGSHOT: 0.36}  # how far in front of the arm


# ---------- Paint ----------
def paint_drum(p: Paint) -> None:  # y is the distance along it, from the back
    p.armour(np.ones_like(p.x))
    p.fill(p.band(-1, 0.03) + p.band(0.17, 1), DARK, rough=0.45, metal=0.2)
    step = p.period / 6
    for k in range(6):
        p.vent(k * step - 0.026, 0.055, k * step + 0.026, 0.145, 4)
        p.bolt((k + 0.5) * step, 0.045, 0.006)
        p.bolt((k + 0.5) * step, 0.155, 0.006)
    p.light(p.band(0.182, 0.194))


def paint_barrel(p: Paint) -> None:
    p.fill(np.ones_like(p.x), STEEL, rough=0.3, metal=0.4)
    rings = 0.5 + 0.5 * np.sin(p.y * 2 * np.pi / 0.05)
    p.height += 2 * rings
    p.color *= (0.7 + 0.5 * rings)[..., None]
    p.light(p.band(0.30, 0.315) + p.band(0.42, 0.435))
    p.armour(p.band(0.04, 0.28))


def paint_plain(p: Paint) -> None:
    p.fill(np.ones_like(p.x), DARK, rough=0.4, metal=0.2)
    p.groove(p.band(0.03, 0.034) + p.band(0.10, 0.104))
    p.fill(p.box(-0.012, 0.045, 0.012, 0.09, 0.003), WHITE, rough=0.4)


def paint_bore(p: Paint) -> None:
    p.fill(np.ones_like(p.x), DARK, rough=0.5)
    p.light(p.ring(-1, 0.6 * p.r.max() / math.sqrt(2)))


def paint_front(p: Paint) -> None:
    p.fill(np.ones_like(p.x), DARK, rough=0.5, metal=0.2)
    p.fill(p.ring(0.088, 1), STEEL, rough=0.35, metal=0.4)
    p.light(p.ring(0.012, 0.020))


def paint_body(p: Paint) -> None:  # x goes round it, from the middle of its underside
    top = p.period / 2
    p.armour(np.ones_like(p.x))
    p.fill(p.band(-1, 0.035) + p.band(0.205, 1), DARK, rough=0.45, metal=0.2)
    p.fill(p.box(top - 0.026, 0.05, top + 0.026, 0.19, 0.006), DARK, rough=0.5)
    for k in range(5):  # a row of lights along the top, like something charging
        p.light(p.box(top - 0.018, 0.062 + 0.024 * k, top + 0.018, 0.076 + 0.024 * k, 0.003))
    for side in (-1, 1):
        x = side * p.period / 4
        p.vent(x - 0.03, 0.07, x + 0.03, 0.13, 5)
        p.fill(p.box(x - 0.03, 0.15, x + 0.03, 0.165, 0.003), WHITE, rough=0.4)
        for y in (0.055, 0.185):
            p.bolt(x, y, 0.006)
    p.light(p.band(0.214, 0.224))


def paint_prong(p: Paint) -> None:  # x goes round it: half of the inside, a side, the outside, a side, and the rest of the inside
    p.armour(np.ones_like(p.x))
    p.fill(p.band(0.0, 0.03) + p.band(0.245, 1), DARK, rough=0.4, metal=0.3)
    p.fill(p.band(0.20, 0.215), WHITE, rough=0.4)
    p.light(p.box(0.05 * p.period, 0.04, 0.25 * p.period, 0.24, 0.002))
    p.light(p.box(-0.39 * p.period, 0.05, -0.31 * p.period, 0.19, 0.002))
    p.groove(p.band(0.12, 0.124))


def paint_core(p: Paint) -> None:
    p.light(np.ones_like(p.x))


def paint_coil(p: Paint) -> None:
    p.fill(np.ones_like(p.x), STEEL, rough=0.3, metal=0.5)
    p.fill(p.band(0.007, 0.017), DARK, rough=0.5)


def patterned(painter: Painter) -> Painter:
    """Add where the patterns of game/hats.py go, which players can choose: diagonal stripes, blotches and lightning."""
    def paint(p: Paint) -> None:
        painter(p)
        room = p.team * (1 - p.glow)
        turn = p.x / (p.period or 2 * math.pi * 0.075)
        edge = 0.12
        stripes = smooth(0.5 - edge, 0.5 + edge, 2 * np.abs((3 * turn + p.y / 0.07) % 1 - 0.5))
        rng = np.random.default_rng(7)
        field, width = np.zeros_like(p.x), p.period or float(np.ptp(p.x))
        for _ in range(int(900 * width * float(np.ptp(p.y))) + 3):
            x0, y0 = rng.uniform(-width / 2, width / 2), rng.uniform(p.y.min(), p.y.max())
            field += np.exp(-((p.dx(x0) / rng.uniform(0.02, 0.035)) ** 2) - ((p.y - y0) / rng.uniform(0.010, 0.018)) ** 2)
        zigzag = np.abs((8 * turn) % 2 - 1) * 0.6 + np.abs((4 * turn) % 2 - 1) * 0.25
        lightning = smooth(0.55 - edge, 0.55 + edge, 2 * np.abs((p.y / 0.065 + zigzag) % 1 - 0.5))
        p.own = [room * mask for mask in (stripes, smooth(0.55, 0.65, field), lightning)]
    return paint


CHARTS: Dict[str, Chart] = {
    "drum": Chart((0, 0, 1024, 340), paint_drum, 0.1, (0.0, 0.2), True),
    "barrel": Chart((0, 340, 512, 460), paint_barrel, 0.035, (0.0, 0.5), True),
    "plain": Chart((512, 340, 512, 300), paint_plain, 0.035, (0.0, 0.14), True),
    "bore": Chart((512, 640, 192, 192), paint_bore, 0.03, (-0.03, 0.03), False),
    "front": Chart((704, 640, 320, 320), paint_front, 0.11, (-0.11, 0.11), False),
    "body": Chart((0, 800, 512, 224), paint_body, 0.075, (0.0, 0.24), True),
    "prong": Chart((512, 832, 192, 192), paint_prong, 0.018, (0.0, 0.33), True),
    "core": Chart((704, 960, 64, 64), paint_core, 0.02, (0.0, 0.3), True),
    "coil": Chart((768, 960, 256, 64), paint_coil, 0.036, (0.0, 0.024), True),
}
CHARTS = {name: chart._replace(painter=patterned(chart.painter)) for name, chart in CHARTS.items()}


# ---------- Shape ----------
class Builder:
    def __init__(self) -> None:
        self.rows = MeshRows()

    def quad(self, part: str, points: Sequence, normals: Sequence, uv: Sequence, up: Sequence[float]) -> None:
        points, normals, uv, up = (np.asarray(v, float) for v in (points, normals, uv, up))
        atlas = place(CHARTS[part], uv[:, 0], uv[:, 1], SHEET)

        def flip(v):  # glTF has y up
            return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)

        for tri in ([0, 1, 2], [0, 2, 3]):
            if np.linalg.norm(np.cross(points[tri][1] - points[tri][0], points[tri][2] - points[tri][0])) > 1e-9:
                self.rows.add(flip(points[tri]), flip(normals[tri]), atlas[tri], flip(up))

    def turned(self, part: str, profile: List[Tuple[float, float]], x: float = 0.0, z: float = 0.0) -> None:
        """Add something round, along y. ``profile`` has places along y, each with how thick it is there."""
        begin = profile[0][0]
        for (y0, r0), (y1, r1) in zip(profile, profile[1:]):
            slope = np.array([y1 - y0, r0 - r1])
            out, ahead = slope / (np.linalg.norm(slope) or 1.0)
            for i in range(SIDES):
                (c0, s0), (c1, s1) = ((math.cos(2 * math.pi * k / SIDES), math.sin(2 * math.pi * k / SIDES)) for k in (i, i + 1))
                self.quad(
                    part, [(x + c * r, y, z + s * r) for c, s, y, r in ((c0, s0, y0, r0), (c1, s1, y0, r0), (c1, s1, y1, r1), (c0, s0, y1, r1))],
                    [(c * out, ahead, s * out) for c, s in ((c0, s0), (c1, s1), (c1, s1), (c0, s0))],
                    [(i / SIDES, y0 - begin), ((i + 1) / SIDES, y0 - begin), ((i + 1) / SIDES, y1 - begin), (i / SIDES, y1 - begin)], (0, 1, 0),
                )

    def disc(self, part: str, y: float, r: float, x: float = 0.0, z: float = 0.0, way: int = 1) -> None:
        for i in range(SIDES):
            spots = [(0.0, 0.0), *((r * math.cos(2 * math.pi * k / SIDES), r * math.sin(2 * math.pi * k / SIDES)) for k in (i, i + 1)), (0.0, 0.0)]
            self.quad(part, [(x + a, y, z + b) for a, b in spots], [(0, way, 0)] * 4, spots, (0, 0, 1))


    def loft(self, part: str, sections: Sequence[Tuple[float, Sequence[Tuple[float, float]]]]) -> None:
        """Add something with edges, along y, from places along it with the corners (x, z) that it has there, clockwise as seen from behind."""
        begin, first = sections[0][0], np.asarray(sections[0][1], float)
        steps = np.linalg.norm(np.roll(first, -1, axis=0) - first, axis=1)
        turns = np.concatenate([[0.0], np.cumsum(steps) / steps.sum()])
        n = len(first)
        for (y0, a), (y1, b) in zip(sections, sections[1:]):
            for i in range(n):
                j = (i + 1) % n
                corners = np.array([(a[i][0], y0, a[i][1]), (a[j][0], y0, a[j][1]), (b[j][0], y1, b[j][1]), (b[i][0], y1, b[i][1])])
                out = np.cross(corners[2] - corners[0], corners[3] - corners[1])
                middle = corners.mean(axis=0) - np.array([np.mean([p[0] for p in (*a, *b)]), 0.5 * (y0 + y1), np.mean([p[1] for p in (*a, *b)])])
                out = out / (np.linalg.norm(out) or 1.0) * (1.0 if out @ middle >= 0 else -1.0)
                self.quad(part, corners, [out] * 4, [(turns[i], y0 - begin), (turns[i + 1], y0 - begin), (turns[i + 1], y1 - begin), (turns[i], y1 - begin)], (0, 1, 0))

    def lid(self, part: str, y: float, corners: Sequence[Tuple[float, float]], way: int = 1) -> None:
        """Close the end of something with edges."""
        mx, mz = np.mean(corners, axis=0)
        for (x0, z0), (x1, z1) in zip(corners, [*corners[1:], corners[0]]):
            spots = [(mx, mz), (x0, z0), (x1, z1), (mx, mz)]
            self.quad(part, [(x, y, z) for x, z in spots], [(0, way, 0)] * 4, spots, (0, 0, 1))


def pulse() -> MeshRows:
    """An angular body, and three prongs around a core that glows."""
    b = Builder()

    def body(wide: float, high: float, cut: float) -> List[Tuple[float, float]]:
        # It begins in the middle of the top, as its paint does.
        return [(0.0, high), (wide - cut, high), (wide, high - cut), (wide, cut - high), (wide - cut, -high),
                (cut - wide, -high), (-wide, cut - high), (-wide, high - cut), (cut - wide, high)]

    ends = body(0.054, 0.058, 0.021), body(0.052, 0.054, 0.020)
    b.loft("body", [(-0.32, ends[0]), (-0.29, body(0.070, 0.074, 0.027)), (-0.13, body(0.070, 0.074, 0.027)), (-0.09, ends[1])])
    b.lid("front", -0.32, ends[0], way=-1)
    b.lid("front", -0.09, ends[1])
    b.turned("core", [(-0.10, 0.018), (0.15, 0.018), (0.165, 0.010), (0.168, 1e-4)])
    for y in (-0.055, -0.005, 0.045, 0.095):
        b.disc("plain", y, 0.035, way=-1)
        b.turned("coil", [(y, 0.035), (y + 0.004, 0.039), (y + 0.020, 0.039), (y + 0.024, 0.035)])
        b.disc("plain", y + 0.024, 0.035)
    for turn in (-90, 30, 150):  # none on top, so that one sees the core from there
        c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))

        def prong(half: float, near: float, far: float) -> List[Tuple[float, float]]:
            return [(c * r - s * w, s * r + c * w) for w, r in ((half, far), (-half, far), (-half, near), (half, near))]

        b.loft("prong", [(-0.12, prong(0.020, 0.040, 0.070)), (0.09, prong(0.018, 0.042, 0.068)), (0.15, prong(0.014, 0.036, 0.056)), (0.20, prong(0.007, 0.022, 0.032))])
        b.lid("plain", 0.20, prong(0.007, 0.022, 0.032))
    return b.rows


def scatter() -> MeshRows:
    """A fat drum with a bunch of short, wide barrels."""
    b = Builder()
    b.turned("drum", [(-0.30, 0.062), (-0.28, 0.092), (-0.12, 0.097), (-0.10, 0.104)])
    b.disc("drum", -0.30, 0.062, way=-1)
    b.disc("front", -0.10, 0.104)
    for k in range(5):
        turn = 2 * math.pi * (k + 0.25) / 5
        x, z = 0.064 * math.cos(turn), 0.064 * math.sin(turn)
        b.turned("plain", [(-0.11, 0.028), (0.0, 0.028), (0.03, 0.034)], x, z)
        b.disc("bore", 0.022, 0.030, x, z)
    return b.rows


def longshot() -> MeshRows:
    """A long, thin barrel with a sight on top."""
    b = Builder()
    b.turned("barrel", [(-0.14, 0.055), (-0.10, 0.045), (0.02, 0.030), (0.28, 0.024)])
    b.turned("plain", [(0.26, 0.036), (0.35, 0.036)])
    b.disc("front", 0.26, 0.036, way=-1)
    b.disc("bore", 0.35, 0.036)
    b.turned("plain", [(-0.33, 0.034), (-0.29, 0.024), (-0.17, 0.024), (-0.12, 0.037)], z=0.105)
    b.disc("bore", -0.33, 0.034, z=0.105, way=-1)
    b.disc("bore", -0.121, 0.036, z=0.105)
    for y in (-0.27, -0.18):  # what holds it up
        b.turned("plain", [(y - 0.012, 0.018), (y + 0.012, 0.018)], z=0.067)
        for at, way in ((y - 0.012, -1), (y + 0.012, 1)):
            b.disc("plain", at, 0.018, z=0.067, way=way)
    return b.rows


def main() -> None:
    save_sheets("blasters", CHARTS, SHEET, own=True)
    meshes = [(PULSE, pulse()), (SCATTER, scatter()), (LONGSHOT, longshot())]
    nodes = [{"name": name, "mesh": i} for i, (name, _) in enumerate(meshes)]
    nodes += [{"name": f"{name}-muzzle", "translation": [0.0, 0.0, -MUZZLES[name]]} for name, _ in meshes]
    scene = {"scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes}
    TARGET.write_bytes(pack_glb("tools/make_blasters.py", "Blasters", scene, meshes))
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
