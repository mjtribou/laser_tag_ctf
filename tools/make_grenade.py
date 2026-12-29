#!/usr/bin/env python3
"""Generate the grenade: shape and paint.

Run from the project root after changing it:
    python tools/make_grenade.py

Writes models/grenade.glb and models/textures/grenade_*.jpg. The images work like
the robot's (see make_robot_textures.py): the game adds the team colour, and makes
the glowing parts beat as the fuse runs out.

It is a ball of light in a dark casing: two halves with team-coloured plates,
held apart by four clamps, so that the light inside shows through the gap.
Modelled in metres with z up, around its middle. It is as big as the ball that
the server bounces off the walls.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np

from make_robot_textures import DARK, ROOT, STEEL, Chart, MeshRows, Paint, pack_glb, place, save_sheets

TARGET = ROOT / "models" / "grenade.glb"
SHEET = 1024
RADIUS = 0.2
CORE = 0.165  # the light inside
STEPS, RISES = 40, 7  # pieces around, and from the gap up to the lamp on top
GAP = math.asin(0.036 / RADIUS)  # where a half of the casing begins, as an angle above the middle
LAMP = math.radians(68)  # and where it ends
CLAMPS = 4
LENGTH = RADIUS * (LAMP - GAP)


# ---------- Paint ----------
def paint_casing(p: Paint) -> None:  # y is the distance up from the gap
    p.fill(np.ones_like(p.x), DARK, rough=0.42, metal=0.2)
    step = p.period / CLAMPS
    for k in range(CLAMPS):
        middle = (k + 0.5) * step  # the clamps are at the whole steps
        plate = p.box(middle - 0.38 * step, 0.030, middle + 0.38 * step, 0.150, 0.018)
        p.armour(plate)
        p.raise_(plate, 3.0)
        p.groove(p.box(middle - 0.0015, 0.030, middle + 0.0015, 0.062, 0.001))
        for side in (-1, 1):
            p.bolt(middle + side * 0.31 * step, 0.048, 0.007)
        # An arrowhead of light on each plate, pointing at the lamp.
        for y in (0.078, 0.104):
            arrow = np.abs(p.y - (y - 0.55 * np.abs(p.dx(middle)))) < 0.0055
            p.light(arrow * (np.abs(p.dx(middle)) < 0.045))
        p.light(p.box(k * step - 0.007, 0.050, k * step + 0.007, 0.150, 0.006))
    p.fill(p.band(-1, 0.012), STEEL, rough=0.3, metal=0.4)
    p.groove(p.band(0.014, 0.018))
    p.fill(p.band(0.168, 1), STEEL, rough=0.3, metal=0.4)


def paint_lamp(p: Paint) -> None:
    p.fill(np.ones_like(p.x), STEEL, rough=0.3, metal=0.4)
    p.fill(p.ring(-1, 0.058), DARK, rough=0.4)
    p.light(p.ring(-1, 0.050))
    p.fill(p.ring(0.022, 0.028), DARK, rough=0.4)


def paint_core(p: Paint) -> None:
    p.light(np.ones_like(p.x))
    p.glow *= 0.75 + 0.25 * np.cos(p.x * 2 * np.pi / 0.03)


def paint_clamp(p: Paint) -> None:
    p.fill(np.ones_like(p.x), STEEL, rough=0.35, metal=0.4)
    p.raise_(p.box(-0.016, -0.040, 0.016, 0.040, 0.006), 2.5)
    p.light(p.box(-0.005, -0.030, 0.005, 0.030, 0.004))


CHARTS: Dict[str, Chart] = {
    "casing": Chart((0, 0, 1024, 192), paint_casing, RADIUS, (0.0, LENGTH), True),
    "core": Chart((0, 192, 1024, 64), paint_core, CORE, (-0.05, 0.05), True),
    "lamp": Chart((0, 256, 256, 256), paint_lamp, 0.076, (-0.076, 0.076), False),
    "clamp": Chart((256, 256, 128, 256), paint_clamp, 0.026, (-0.056, 0.056), False),
}


# ---------- Shape ----------
def _way(turn: float) -> np.ndarray:
    return np.array([math.cos(2 * math.pi * turn), math.sin(2 * math.pi * turn), 0.0])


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


def build() -> MeshRows:
    b = Builder()
    for i in range(STEPS):
        t0, t1 = i / STEPS, (i + 1) / STEPS
        d0, d1 = _way(t0), _way(t1)
        b.quad(
            "core", [d0 * CORE + (0, 0, -0.045), d1 * CORE + (0, 0, -0.045), d1 * CORE + (0, 0, 0.045), d0 * CORE + (0, 0, 0.045)],
            [d0, d1, d1, d0], [(t0, -0.045), (t1, -0.045), (t1, 0.045), (t0, 0.045)], (0, 0, 1),
        )
        for side in (1, -1):
            flip = np.array([1, 1, side])

            def at(d, angle, r=RADIUS):
                return (d * math.cos(angle) + (0, 0, math.sin(angle))) * r * flip

            for j in range(RISES):
                a0, a1 = (GAP + (LAMP - GAP) * k / RISES for k in (j, j + 1))
                corners = ((d0, t0, a0), (d1, t1, a0), (d1, t1, a1), (d0, t0, a1))
                b.quad(
                    "casing", [at(d, a) for d, _, a in corners], [at(d, a, 1.0) for d, _, a in corners],
                    [(t, RADIUS * (a - GAP)) for _, t, a in corners], (0, 0, side),
                )
            # The lip of the casing, which faces the gap.
            edge, height = RADIUS * math.cos(GAP), RADIUS * math.sin(GAP)
            lip = [(d * r + (0, 0, height)) * flip for d, r in ((d0, CORE - 0.01), (d1, CORE - 0.01), (d1, edge), (d0, edge))]
            b.quad("casing", lip, [(0, 0, -side)] * 4, [(t0, 0.004), (t1, 0.004), (t1, 0.010), (t0, 0.010)], (0, 0, 1))
            # The lamp at the end, sunk a little into the casing.
            rim, top = RADIUS * math.cos(LAMP), RADIUS * math.sin(LAMP)
            for (r0, z0), (r1, z1) in (((rim, top), (0.060, top - 0.008)), ((0.060, top - 0.008), (0.0, top - 0.004))):
                spots = [(d * r, z) for d, r, z in ((d0, r0, z0), (d1, r0, z0), (d1, r1, z1), (d0, r1, z1))]
                b.quad("lamp", [(s + (0, 0, z)) * flip for s, z in spots], [(0, 0, side)] * 4, [s[:2] for s, _ in spots], (0, 1, 0))
    for k in range(CLAMPS):
        out = _way(k / CLAMPS)
        across, up = np.array([-out[1], out[0], 0.0]), np.array([0.0, 0.0, 1.0])
        low, high, half, tall = 0.150, 0.207, 0.022, 0.052

        def corner(r, x, z):
            return out * r + across * x + up * z

        face = [(-half, -tall), (half, -tall), (half, tall), (-half, tall)]
        front = [corner(high, 0.8 * x, 0.8 * z) for x, z in face]
        back = [corner(low + 0.035, x, z) for x, z in face]
        b.quad("clamp", front, [out] * 4, face, up)
        for n in range(4):
            m = (n + 1) % 4
            away = across * (face[n][0] + face[m][0]) / (2 * half) + up * (face[n][1] + face[m][1]) / (2 * tall)
            normal = (away + 0.4 * out) / np.linalg.norm(away + 0.4 * out)
            edge = [(0.92 * x, 0.92 * z) for x, z in (face[n], face[m], face[m], face[n])]
            b.quad("clamp", [back[n], back[m], front[m], front[n]], [normal] * 4, edge, up if n % 2 else across)
    return b.rows


def main() -> None:
    save_sheets("grenade", CHARTS, SHEET)
    scene = {"scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "Grenade", "mesh": 0}]}
    TARGET.write_bytes(pack_glb("tools/make_grenade.py", "Grenade", scene, [("Grenade", build())]))
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
