#!/usr/bin/env python3
"""Generate what makes one blaster look different from another: shape and paint.

Run from the project root after changing it:
    python tools/make_blasters.py

Writes models/blasters.glb and models/textures/blasters_*.jpg, which the game
paints in team colours like the robot (see make_robot_textures.py). Every robot
has the usual blaster for an arm. The others go over its muzzle: a node for
each, and one named "<blaster>-muzzle" where its shots come out.

Modelled in metres around the robot's Blaster node: y goes forward along the
barrel, whose tip is at 0, and z is up.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from game.blasters import LONGSHOT, SCATTER
from make_robot_textures import DARK, ROOT, STEEL, WHITE, Chart, MeshRows, Paint, pack_glb, place, save_sheets

TARGET = ROOT / "models" / "blasters.glb"
SHEET = 1024
SIDES = 20
MUZZLES = {SCATTER: 0.05, LONGSHOT: 0.36}  # how far in front of the usual one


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
    p.armour(p.band(0.04, 0.12))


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


CHARTS: Dict[str, Chart] = {
    "drum": Chart((0, 0, 1024, 340), paint_drum, 0.1, (0.0, 0.2), True),
    "barrel": Chart((0, 340, 512, 684), paint_barrel, 0.035, (0.0, 0.5), True),
    "plain": Chart((512, 340, 512, 300), paint_plain, 0.035, (0.0, 0.14), True),
    "bore": Chart((512, 640, 192, 192), paint_bore, 0.03, (-0.03, 0.03), False),
    "front": Chart((704, 640, 320, 320), paint_front, 0.11, (-0.11, 0.11), False),
}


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
    save_sheets("blasters", CHARTS, SHEET)
    meshes = [(SCATTER, scatter()), (LONGSHOT, longshot())]
    nodes = [{"name": name, "mesh": i} for i, (name, _) in enumerate(meshes)]
    nodes += [{"name": f"{name}-muzzle", "translation": [0.0, 0.0, -MUZZLES[name]]} for name, _ in meshes]
    scene = {"scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes}
    TARGET.write_bytes(pack_glb("tools/make_blasters.py", "Blasters", scene, meshes))
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
