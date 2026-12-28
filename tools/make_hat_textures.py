#!/usr/bin/env python3
"""Generate the hats: shapes, paint and skins.

Run from the project root after changing a hat or skin:
    python tools/make_hat_textures.py

Writes models/hats.glb, with one node per hat and skin named "<hat>-<skin>",
and models/textures/hats_*.jpg. The images work like the robot's (see
make_robot_textures.py): the team colour is added by the game, so skins can only
use shades of the team colour plus black, white and steel.

Hats are modelled in metres with z up, y forward, and the origin at the
robot's "Hat" node. The top of the head is at z = 0.07.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from make_robot_textures import DARK, ROOT, STEEL, WHITE, Chart, MeshRows, Paint, pack_glb, place, save_sheets, smooth

TARGET = ROOT / "models" / "hats.glb"
QUADRANT = 1024  # each skin gets a quarter of the sheet
STEPS = 32  # segments around round parts

Profile = Sequence[Tuple[float, float]]  # (radius, height) pairs


# ---------- Skins ----------
def classic(p: Paint, seed: int) -> None:
    """Plain team colour."""
    p.armour(np.ones_like(p.x), 0.95)


def stripes(p: Paint, seed: int) -> None:
    """Team colour and white, in panels around the hat."""
    p.armour(np.ones_like(p.x), 0.95)
    turn = p.x / p.period if p.period else np.arctan2(p.x, p.y) / (2 * math.pi)
    soft = 0.02 if p.period else np.clip(0.004 / np.maximum(p.r, 0.01), 0.02, 0.5)
    wave = np.abs((turn * 8 + 0.5) % 1 - 0.5) * 2
    p.fill(smooth(0.5 - soft, 0.5 + soft, wave), WHITE, rough=0.4)


def camo(p: Paint, seed: int) -> None:
    """Blotches in dark and light shades of the team colour."""
    p.armour(np.ones_like(p.x), 0.85)
    rng = np.random.default_rng(seed)
    width = p.period or float(np.ptp(p.x))
    for shade, team in ((0.42, 1.0), (0.95, 0.55)):
        field = np.zeros_like(p.x)
        for _ in range(int(60 * width * float(np.ptp(p.y))) + 4):
            x0, y0 = rng.uniform(-width / 2, width / 2), rng.uniform(p.y.min(), p.y.max())
            rx, ry = rng.uniform(0.05, 0.10), rng.uniform(0.025, 0.05)
            field += np.outer(np.exp(-(((p.y[:, 0] - y0) / ry) ** 2)), np.exp(-((p.dx(x0)[0] / rx) ** 2)))
        blotch = smooth(0.62, 0.66, field)
        p.fill(blotch, (shade, shade, shade), rough=0.6)
        p.team = np.maximum(p.team, team * blotch)


def circuit(p: Paint, seed: int) -> None:
    """Black with glowing traces in the team colour."""
    p.fill(np.ones_like(p.x), DARK, rough=0.35)
    rng = np.random.default_rng(seed)
    width = p.period or float(np.ptp(p.x))
    grid, line = 0.04, 0.0045
    low, high = p.y.min(), p.y.max()
    lit = np.zeros_like(p.x)

    def trace(x0, y0, x1, y1):
        nonlocal lit
        across = 1 - smooth(-p.soft, p.soft, np.abs(p.dx((x0 + x1) / 2)[0]) - (x1 - x0) / 2 - line)
        up = 1 - smooth(-p.soft, p.soft, np.abs(p.y[:, 0] - (y0 + y1) / 2) - (y1 - y0) / 2 - line)
        lit = np.maximum(lit, np.outer(up, across))

    for _ in range(int(80 * width * (high - low)) + 3):
        x = round(rng.uniform(-width / 2, width / 2) / grid) * grid
        y = low + (0.5 + rng.integers(0, max(1, int((high - low) / grid)))) * grid
        across, up = rng.integers(2, 6) * grid, rng.integers(1, 4) * grid * rng.choice((-1, 1))
        trace(x, y, x + across, y)
        trace(x + across, min(y, y + up), x + across, max(y, y + up))
        trace(x - 0.006, y - 0.006, x + 0.006, y + 0.006)
    p.light(lit)


SKINS: Dict[str, Callable[[Paint, int], None]] = {
    "classic": classic, "stripes": stripes, "camo": camo, "circuit": circuit,
}

# ---------- Shapes ----------
DOME: Profile = ((0.445, -0.13), (0.44, 0.0), (0.40, 0.12), (0.31, 0.21), (0.17, 0.265), (0.0, 0.285))
WALL: Profile = ((0.31, -0.02), (0.30, 0.25), (0.335, 0.56))
SHELL: Profile = (
    (0.555, -0.25), (0.545, -0.12), (0.51, 0.02), (0.43, 0.14), (0.31, 0.22), (0.16, 0.265), (0.0, 0.28),
)
BAND: Profile = ((0.520, -0.215), (0.515, -0.14), (0.485, -0.06))
CROWN_LOW, CROWN_DIP, CROWN_TIP = -0.06, 0.12, 0.30
BRIM_REACH = 0.36


def arc_lengths(profile: Profile) -> List[float]:
    total, lengths = 0.0, [0.0]
    for (r0, z0), (r1, z1) in zip(profile, profile[1:]):
        total += math.hypot(r1 - r0, z1 - z0)
        lengths.append(total)
    return lengths


def paint_dome(p: Paint) -> None:  # y is the distance up the curve
    seam = p.period / 6
    for k in range(6):
        p.groove(p.box((k + 0.5) * seam - 0.003, 0.05, (k + 0.5) * seam + 0.003, 0.50, 0.001))
        p.fill(p.disc((k + 0.5) * seam + seam / 2, 0.36, 0.012), DARK)
    p.fill(p.band(-1, 0.028), DARK, rough=0.6)
    p.light(p.band(0.034, 0.050))
    badge = p.disc(0, 0.17, 0.088)
    p.fill(badge, DARK, rough=0.35)
    p.raise_(badge, 3.0)
    p.light(p.disc(0, 0.17, 0.074) - p.disc(0, 0.17, 0.060))
    bolt = p.box(-0.030, 0.165, 0.008, 0.215, 0.004) + p.box(-0.008, 0.125, 0.030, 0.175, 0.004)
    p.light(np.clip(bolt, 0, 1))
    p.fill(p.band(0.585, 1), STEEL, rough=0.35, metal=0.3)  # button on top


def paint_brim(p: Paint) -> None:
    for offset in (0.05, 0.09):
        p.groove(p.ring(0.445 + offset, 0.449 + offset))


def paint_wall(p: Paint) -> None:
    p.fill(p.band(-1, 0.15), DARK, rough=0.4)
    p.light(p.band(0.055, 0.115))
    buckle = p.box(-0.085, 0.015, 0.085, 0.155, 0.02)
    p.fill(buckle, STEEL, rough=0.35, metal=0.4)
    p.raise_(buckle, 3.0)
    p.fill(p.box(-0.055, 0.045, 0.055, 0.125, 0.012), DARK, rough=0.4)
    p.light(p.box(-0.040, 0.058, 0.040, 0.112, 0.01))
    p.light(p.band(0.565, 0.578))


def paint_disc(p: Paint) -> None:
    """Top hat: the middle is the lid and the rest is the brim."""
    p.groove(p.ring(0.255, 0.260) + p.ring(0.425, 0.430))
    p.fill(p.ring(0.300, 0.335), DARK, rough=0.5)


def paint_shell(p: Paint) -> None:
    p.fill(p.band(-1, 0.05), STEEL, rough=0.4, metal=0.3)
    p.groove(p.band(0.052, 0.060))
    for k in range(12):
        p.bolt((k + 0.5) * p.period / 12, 0.025, 0.010)
    for side in (-1, 1):
        p.light(p.box(side * p.period / 4 - 0.30, 0.125, side * p.period / 4 + 0.30, 0.150, 0.01))
        for i in range(3):
            x = side * p.period / 4 + (i - 1) * 0.14
            slot = p.box(x - 0.045, 0.21, x + 0.045, 0.245, 0.012)
            p.fill(slot, DARK)
            p.raise_(slot, -2.5)
    p.groove(p.band(0.33, 0.338))
    mount = p.box(-0.15, 0.09, 0.15, 0.30, 0.04)
    p.fill(mount, DARK, rough=0.45)
    p.raise_(mount, 2.5)


def paint_band(p: Paint) -> None:
    p.groove(p.band(0.018, 0.022) + p.band(0.138, 0.142))
    p.light(p.band(0.066, 0.092) * (np.abs((p.x / 0.09) % 1 - 0.5) < 0.36))
    plate = p.box(-0.15, 0.004, 0.15, 0.156, 0.03)
    p.fill(plate, STEEL, rough=0.35, metal=0.3)
    p.raise_(plate, 3.0)
    p.fill(p.disc(0, 0.08, 0.062), DARK, rough=0.4)
    p.light(p.disc(0, 0.08, 0.050))
    for side in (-1, 1):
        p.bolt(side * 0.115, 0.08, 0.012)


def paint_crown(p: Paint) -> None:
    p.fill(p.band(-1, -0.035) + p.band(0.055, 0.075), STEEL, rough=0.3, metal=0.4)
    p.raise_(p.band(-1, -0.035) + p.band(0.055, 0.075), 3.0)
    step = p.period / 8
    for k in range(8):
        for x, y, r in ((k * step, 0.010, 0.030), ((k + 0.5) * step, 0.010, 0.014), (k * step, 0.225, 0.020)):
            p.fill(p.disc(x, y, r + 0.012), STEEL, rough=0.3, metal=0.4)
            p.raise_(p.disc(x, y, r + 0.012), 3.0)
            p.light(p.disc(x, y, r))


def paint_lamp(p: Paint) -> None:
    p.fill(np.ones_like(p.x), STEEL, rough=0.35, metal=0.4)
    p.light(p.ring(-1, 0.078))
    p.fill(p.ring(0.060, 0.064), DARK)


def paint_glow(p: Paint) -> None:
    p.light(np.ones_like(p.x))


def paint_lining(p: Paint) -> None:
    p.fill(np.ones_like(p.x), DARK, rough=0.8)


def paint_steel(p: Paint) -> None:
    p.fill(np.ones_like(p.x), STEEL, rough=0.35, metal=0.4)


# Part -> (rectangle in the quadrant, details, radius or half width, y range, wraps around, shows the skin)
PARTS = {
    "dome": ((0, 0, 1024, 196), paint_dome, 0.445, (0.0, 0.60), True, True),
    "wall": ((0, 196, 1024, 220), paint_wall, 0.32, (0.0, 0.62), True, True),
    "shell": ((0, 416, 1024, 240), paint_shell, 0.545, (0.0, 0.76), True, True),
    "band": ((0, 656, 1024, 72), paint_band, 0.51, (0.0, 0.17), True, True),
    "crown": ((0, 728, 1024, 116), paint_crown, 0.42, (-0.08, 0.32), True, True),
    "disc": ((0, 844, 180, 180), paint_disc, 0.48, (-0.48, 0.48), False, True),
    "brim": ((180, 844, 240, 180), paint_brim, 0.46, (0.12, 0.84), False, True),
    "cloth": ((420, 844, 120, 180), lambda p: None, 0.12, (0.0, 0.36), False, True),
    "lamp": ((540, 844, 180, 180), paint_lamp, 0.12, (-0.12, 0.12), False, False),
    "glow": ((720, 844, 60, 180), paint_glow, 1.0, (0.0, 1.0), False, False),
    "lining": ((780, 844, 60, 180), paint_lining, 1.0, (0.0, 1.0), False, False),
    "steel": ((840, 844, 60, 180), paint_steel, 1.0, (0.0, 1.0), False, False),
}


def make_charts() -> Dict[str, Chart]:
    charts = {}
    for s, (skin, cloth) in enumerate(SKINS.items()):
        for i, (part, ((x, y, w, h), details, radius, span, side, skinned)) in enumerate(PARTS.items()):

            def painter(p, cloth=cloth, details=details, seed=100 * s + i, skinned=skinned):
                if skinned:
                    cloth(p, seed)
                details(p)

            rect = (x + QUADRANT * (s % 2), y + QUADRANT * (s // 2), w, h)
            charts[f"{part}-{skin}"] = Chart(rect, painter, radius, span, side)
    return charts


class HatBuilder:
    def __init__(self, charts: Dict[str, Chart], skin: str) -> None:
        self.charts, self.skin, self.rows = charts, skin, MeshRows()

    def quad(self, part: str, points, normals, uv, up) -> None:
        """Add a four-sided face; ``uv`` is in the part's own turns and metres."""
        points, normals, uv = (np.asarray(v, float) for v in (points, normals, uv))
        atlas = place(self.charts[f"{part}-{self.skin}"], uv[:, 0], uv[:, 1])

        def flip(v):  # glTF has y up
            v = np.asarray(v, float)
            return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)

        for tri in ((0, 1, 2), (0, 2, 3)):
            tri = list(tri)
            if np.linalg.norm(np.cross(points[tri][1] - points[tri][0], points[tri][2] - points[tri][0])) > 1e-9:
                self.rows.add(flip(points[tri]), flip(normals[tri]), atlas[tri], flip(up))

    def lathe(self, part: str, profile: Profile, lining: bool = False) -> None:
        """Spin a profile around the z axis. Turn 0.5 faces forward."""
        lengths = arc_lengths(profile)
        for (r0, z0), (r1, z1), l0, l1 in zip(profile, profile[1:], lengths, lengths[1:]):
            size = math.hypot(r1 - r0, z1 - z0)
            out, rise = (z1 - z0) / size, (r0 - r1) / size
            for i in range(STEPS):
                t0, t1 = i / STEPS, (i + 1) / STEPS
                d0, d1 = _direction(t0), _direction(t1)
                points = [(*d0 * r0, z0), (*d1 * r0, z0), (*d1 * r1, z1), (*d0 * r1, z1)]
                normals = [(*d * out, rise) for d in (d0, d1, d1, d0)]
                self.quad(part, points, normals, [(t0, l0), (t1, l0), (t1, l1), (t0, l1)], (0, 0, 1))
                if lining:
                    inner = [(x * 0.97, y * 0.97, z) for x, y, z in points]
                    self.quad("lining", inner, -np.asarray(normals), [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 0, 1))

    def disc(self, part: str, r0: float, r1: float, z: float, normal: float = 1.0) -> None:
        for i in range(STEPS):
            d0, d1 = _direction(i / STEPS), _direction((i + 1) / STEPS)
            flat = [d0 * r0, d1 * r0, d1 * r1, d0 * r1]
            self.quad(part, [(*d, z) for d in flat], [(0, 0, normal)] * 4, flat, (0, 1, 0))

    def hoop(self, part: str, r: float, z0: float, z1: float) -> None:
        """A plain ring wall."""
        for i in range(STEPS):
            d0, d1 = _direction(i / STEPS), _direction((i + 1) / STEPS)
            points = [(*d0 * r, z0), (*d1 * r, z0), (*d1 * r, z1), (*d0 * r, z1)]
            self.quad(part, points, [(*d, 0) for d in (d0, d1, d1, d0)], [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 0, 1))


def _direction(turn: float) -> np.ndarray:
    angle = (turn - 0.5) * 2 * math.pi
    return np.array([-math.sin(angle), math.cos(angle)])


def ballcap(b: HatBuilder) -> None:
    b.lathe("dome", DOME)
    steps, thick = 20, 0.028

    def edge(k):
        a = (k / steps - 0.5) * math.radians(150)
        d = np.array([math.sin(a), math.cos(a)])
        reach = BRIM_REACH * math.cos(a * 90 / 75) ** 0.6 if k not in (0, steps) else 0.0
        droop = -0.10 - 0.05 * math.sin(a) ** 2
        return d * 0.435, d * (0.445 + reach), droop, droop - 0.35 * reach * 0.45

    for k in range(steps):
        (a0, b0, za0, zb0), (a1, b1, za1, zb1) = edge(k), edge(k + 1)
        flat = [a0, a1, b1, b0]
        heights = [za0, za1, zb1, zb0]
        b.quad("brim", [(*f, z) for f, z in zip(flat, heights)], [(0, 0.15, 0.99)] * 4, flat, (0, 1, 0))
        b.quad("lining", [(*f, z - thick) for f, z in zip(flat, heights)], [(0, -0.15, -0.99)] * 4,
               [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 1, 0))
        out = [(*(v / np.linalg.norm(v)), 0.0) for v in (b0, b1, b1, b0)]
        b.quad("glow", [(*b0, zb0 - thick), (*b1, zb1 - thick), (*b1, zb1), (*b0, zb0)], out,
               [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 0, 1))


def top_hat(b: HatBuilder) -> None:
    b.disc("disc", 0.29, 0.47, 0.0)
    b.disc("lining", 0.29, 0.47, -0.035, -1.0)
    b.hoop("glow", 0.47, -0.035, 0.0)
    b.lathe("wall", WALL)
    b.disc("disc", 0.0, WALL[-1][0], WALL[-1][1])


def headband(b: HatBuilder) -> None:
    b.lathe("band", BAND, lining=True)
    for side in (-1, 1):  # knot tails at the back
        x0, x1 = side * 0.02, side * 0.11
        spread = side * 0.07
        points = [(x0 + spread, -0.62, -0.47), (x1 + spread, -0.60, -0.45), (x1, -0.50, -0.15), (x0, -0.51, -0.15)]
        b.quad("cloth", points, [(0, -0.95, 0.3)] * 4, [(-0.05, 0.02), (0.05, 0.02), (0.05, 0.34), (-0.05, 0.34)], (0, 0, 1))
        tip = [(x0 + spread, -0.622, -0.495), (x1 + spread, -0.602, -0.475), points[1], points[0]]
        b.quad("glow", tip, [(0, -1, 0)] * 4, [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 0, 1))


def helmet(b: HatBuilder) -> None:
    b.lathe("shell", SHELL, lining=True)
    centre, y0, y1, steps = np.array([0.0, 0.045]), 0.40, 0.60, 20
    for i in range(steps):  # headlamp, pointing forward
        a = [2 * math.pi * k / steps for k in (i, i + 1)]
        ring = [np.array([math.cos(v), math.sin(v)]) for v in a]
        rim = [centre + 0.10 * d for d in ring]
        points = [(rim[0][0], y0, rim[0][1]), (rim[1][0], y0, rim[1][1]), (rim[1][0], y1, rim[1][1]), (rim[0][0], y1, rim[0][1])]
        b.quad("steel", points, [(d[0], 0, d[1]) for d in (ring[0], ring[1], ring[1], ring[0])],
               [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 1, 0))
        face = [np.zeros(2), 0.10 * ring[0], 0.10 * ring[1], np.zeros(2)]
        b.quad("lamp", [(centre[0] + f[0], y1, centre[1] + f[1]) for f in face], [(0, 1, 0)] * 4, face, (0, 0, 1))


def crown(b: HatBuilder) -> None:
    teeth, flare, wall = 8, 0.05, 0.025

    def top(turn):
        return CROWN_DIP + (CROWN_TIP - CROWN_DIP) * abs(((turn * teeth + 0.5) % 1) - 0.5) * -2 + (CROWN_TIP - CROWN_DIP)

    n = teeth * 6
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        d0, d1 = _direction(t0), _direction(t1)
        z0, z1 = top(t0), top(t1)

        def at(d, z, inset=0.0):
            r = 0.41 + flare * (z - CROWN_LOW) / (CROWN_TIP - CROWN_LOW) - inset
            return (*d * r, z)

        outer = [at(d0, CROWN_LOW), at(d1, CROWN_LOW), at(d1, z1), at(d0, z0)]
        inner = [at(d0, CROWN_LOW, wall), at(d1, CROWN_LOW, wall), at(d1, z1, wall), at(d0, z0, wall)]
        around = [(*d, 0) for d in (d0, d1, d1, d0)]
        b.quad("crown", outer, around, [(t0, CROWN_LOW), (t1, CROWN_LOW), (t1, z1), (t0, z0)], (0, 0, 1))
        b.quad("lining", inner, -np.asarray(around, float), [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 0, 1))
        b.quad("glow", [outer[3], outer[2], inner[2], inner[3]], [(0, 0, 1)] * 4,
               [(0, 0.2), (0.5, 0.2), (0.5, 0.8), (0, 0.8)], (0, 1, 0))


HATS: Dict[str, Callable[[HatBuilder], None]] = {
    "ballcap": ballcap, "top_hat": top_hat, "headband": headband, "helmet": helmet, "crown": crown,
}


def build_model(charts: Dict[str, Chart]) -> bytes:
    meshes = []
    for hat, build in HATS.items():
        for skin in SKINS:
            builder = HatBuilder(charts, skin)
            build(builder)
            meshes.append((f"{hat}-{skin}", builder.rows))
    nodes = [{"name": name, "mesh": i} for i, (name, _) in enumerate(meshes)]
    scene = {"scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes}
    return pack_glb("tools/make_hat_textures.py", "Hats", scene, meshes)


def main() -> None:
    charts = make_charts()
    save_sheets("hats", charts)
    TARGET.write_bytes(build_model(charts))
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
