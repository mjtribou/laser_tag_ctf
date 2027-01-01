#!/usr/bin/env python3
"""Generate the textured robot from the plain model.

Run from the project root after changing the paint job:
    python tools/make_robot_textures.py

Reads models/robot.glb (geometry only) and writes:
    models/robot_textured.glb          same shapes with clean texture coordinates
    models/textures/robot_base.jpg     colour, with team areas in neutral grey
    models/textures/robot_team.jpg     where the team colour goes (white = fully)
    models/textures/robot_normal.jpg   panel lines, bolts and treads
    models/textures/robot_rough.jpg    green = roughness, blue = metalness
    models/textures/robot_glow.jpg     areas that light up in the team colour
    models/textures/robot_own.png      what players colour themselves: red = stripes and marks, green = wheels and joints

Every part is wrapped around its own axis: a "side" chart (angle across, height
up) plus flat "cap" charts for its ends. Painting happens in metres of the
model, so circles stay round.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Tuple

import numpy as np
from PIL import Image

from make_block_textures import smooth

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "robot.glb"
TARGET = ROOT / "models" / "robot_textured.glb"
OUT = ROOT / "models" / "textures"
SIZE = 2048
WRAP = 1.1  # side charts repeat a little so faces crossing the seam stay whole
CAP_FACING = 0.85  # faces pointing this much along the axis use a cap chart

STEEL = (0.50, 0.52, 0.56)
DARK = (0.17, 0.18, 0.21)
RUBBER = (0.075, 0.075, 0.085)
WHITE = (0.82, 0.83, 0.86)


# ---------- Painting ----------
class Paint:
    """A chart being painted. ``x`` and ``y`` are metres; x wraps on side charts."""

    def __init__(self, x, y, period=None, seed=0):
        self.x, self.y, self.period = x, y, period
        self.r = np.hypot(x, y)
        shape = x.shape
        rng = np.random.default_rng(seed)
        grain = rng.normal(0, 1, shape)
        grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1)) / 3
        self.color = np.ones((*shape, 3)) * 0.8 + 0.012 * grain[..., None]
        self.team = np.zeros(shape)
        self.height = np.zeros(shape)
        self.rough = np.full(shape, 0.5)
        self.metal = np.zeros(shape)
        self.glow = np.zeros(shape)
        self.stripes, self.joints = np.zeros(shape), np.zeros(shape)
        self.own = None  # other areas that players can give colours to, if not those two
        self.soft = 1.5 * abs(float(y[1, 0] - y[0, 0]))

    # masks
    def dx(self, x0):
        d = self.x - x0
        return d if self.period is None else (d + self.period / 2) % self.period - self.period / 2

    def box(self, x0, y0, x1, y1, radius=0.03):
        dx = np.abs(self.dx((x0 + x1) / 2)) - (x1 - x0) / 2 + radius
        dy = np.abs(self.y - (y0 + y1) / 2) - (y1 - y0) / 2 + radius
        dist = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
        return 1 - smooth(-self.soft, self.soft, dist)

    def disc(self, x0, y0, r):
        return 1 - smooth(r - self.soft, r + self.soft, np.hypot(self.dx(x0), self.y - y0))

    def ring(self, r0, r1):
        return smooth(r0 - self.soft, r0 + self.soft, self.r) * (1 - smooth(r1 - self.soft, r1 + self.soft, self.r))

    def band(self, y0, y1):
        return smooth(y0 - self.soft, y0 + self.soft, self.y) * (1 - smooth(y1 - self.soft, y1 + self.soft, self.y))

    # brushes
    def fill(self, mask, rgb, rough=None, metal=0.0):
        """Paint over an area with a fixed colour, removing any team colour and light."""
        self.color = self.color * (1 - mask[..., None]) + np.asarray(rgb) * mask[..., None]
        self.team = self.team * (1 - mask)
        self.metal = self.metal * (1 - mask) + metal * mask
        self.glow = self.glow * (1 - mask)
        self.joints = self.joints * (1 - mask)
        self.stripes = np.maximum(self.stripes, mask) if rgb is WHITE else self.stripes * (1 - mask)
        if rough is not None:
            self.rough = self.rough * (1 - mask) + rough * mask

    def armour(self, mask, shade=0.92):
        """Team-coloured paint."""
        self.fill(mask, (shade, shade, shade), rough=0.38)
        self.team = np.maximum(self.team, mask)

    def joint(self, mask):
        """Say what belongs to the wheels and joints, of what has the team's colour so far."""
        self.joints = np.maximum(self.joints, mask * self.team)

    def raise_(self, mask, amount):
        self.height += mask * amount
        self.color *= 1 - 0.45 * (4 * mask * (1 - mask))[..., None]

    def groove(self, mask):
        self.height -= 2.5 * mask
        self.color *= 1 - 0.65 * mask[..., None]

    def bolt(self, x0, y0, r=0.022):
        m = self.disc(x0, y0, r)
        self.fill(m, STEEL, rough=0.35, metal=0.3)
        self.raise_(m, 2.5)

    def light(self, mask):
        self.fill(mask, (0.45, 0.45, 0.45), rough=0.3)  # dark lens, so the glow sets the colour
        self.team = np.maximum(self.team, mask)
        self.glow = np.maximum(self.glow, mask)

    def vent(self, x0, y0, x1, y1, slats):
        m = self.box(x0, y0, x1, y1)
        self.fill(m, DARK, rough=0.6)
        self.raise_(m, -2.5)
        phase = ((self.y - y0) / (y1 - y0) * slats) % 1
        self.height += 4 * m * phase
        self.color *= (1 - 0.65 * m * (1 - phase))[..., None]

    def scuffs(self, seed, amount=0.35):
        """Worn paint, mostly along low edges."""
        rng = np.random.default_rng(seed)
        h, w = self.x.shape
        noise = np.zeros((h, w))
        for cells, weight in ((24, 0.5), (64, 0.3), (160, 0.2)):
            small = Image.fromarray((rng.random((max(2, cells * h // w), cells)) * 255).astype(np.uint8))
            noise += weight * np.asarray(small.resize((w, h), Image.BICUBIC), float) / 255
        m = smooth(0.70, 0.78, noise) * amount
        self.color = self.color * (1 - m[..., None]) + np.asarray(STEEL) * m[..., None]
        self.team *= 1 - m
        self.stripes *= 1 - m
        self.joints *= 1 - m
        self.rough += 0.2 * m


def body_side(p: Paint):
    p.armour(np.ones_like(p.x))
    front, back = 0.0, p.period / 2
    p.groove(p.band(-0.30, -0.285) + p.band(0.30, 0.315))
    for a in (-0.30, 0.30, 0.70):
        p.groove(p.box(a * p.period - 0.008, -0.29, a * p.period + 0.008, 0.31, 0.002))
    chest = p.box(front - 0.62, -0.20, front + 0.62, 0.24, 0.10)
    p.raise_(chest, 3.0)
    p.fill(p.box(front - 0.24, -0.16, front + 0.24, 0.20, 0.08), DARK, rough=0.45)
    p.raise_(p.disc(front, 0.02, 0.155), 3.0)
    p.fill(p.disc(front, 0.02, 0.155), STEEL, rough=0.35, metal=0.3)
    p.light(p.disc(front, 0.02, 0.10))
    for side in (-1, 1):
        p.fill(p.box(side * 0.45 - 0.11, 0.06, side * 0.45 + 0.11, 0.16, 0.02), WHITE, rough=0.4)
        for i in range(3):
            p.fill(p.box(side * 0.45 - 0.11, -0.13 + 0.05 * i, side * 0.45 + 0.11, -0.105 + 0.05 * i, 0.01), DARK)
        for y in (-0.15, 0.19):
            p.bolt(side * 0.57, y)
        hub = p.disc(side * p.period / 4, 0.13, 0.30)  # behind each shoulder
        p.fill(hub, DARK, rough=0.5)
        p.raise_(hub, -2.0)
    p.fill(p.box(back - 0.50, -0.24, back + 0.50, 0.26, 0.08), STEEL, rough=0.45, metal=0.3)
    p.raise_(p.box(back - 0.50, -0.24, back + 0.50, 0.26, 0.08), 3.5)
    for side in (-1, 1):
        p.vent(back + side * 0.27 - 0.17, -0.17, back + side * 0.27 + 0.17, 0.19, 7)
    p.light(p.box(back - 0.035, -0.17, back + 0.035, 0.19, 0.03))
    p.fill(p.band(-0.44, -0.345), DARK, rough=0.5)
    stripe = smooth(0.42, 0.5, np.abs((p.x / 0.139626 + p.y / 0.14) % 1 - 0.5) * 2)
    p.fill(p.band(-0.44, -0.345) * stripe, WHITE, rough=0.5)
    p.scuffs(1)
    p.fill(p.band(0.42, 0.80), DARK, rough=0.7)  # neck bellows
    neck = p.band(0.42, 0.80) * (0.5 + 0.5 * np.sin(p.y * 2 * np.pi / 0.055))
    p.height += 5 * neck
    p.color *= (0.7 + 0.6 * neck)[..., None] ** (p.y > 0.42)[..., None]


def body_cap(p: Paint):
    p.armour(np.ones_like(p.x))
    p.fill(p.ring(-1, 0.58), DARK, rough=0.6)
    p.groove(p.ring(0.575, 0.59))
    ang = np.arctan2(p.y, p.x)
    for k in range(8):
        a = (k + 0.5) * math.pi / 4
        p.bolt(0.67 * math.cos(a), 0.67 * math.sin(a), 0.02)
        p.groove(p.ring(0.59, 2) * (np.abs((ang - k * math.pi / 4 + math.pi) % (2 * math.pi) - math.pi) * p.r < 0.007))


def head_side(p: Paint):
    p.armour(np.ones_like(p.x))
    back = p.period / 2
    p.groove(p.band(0.085, 0.10) + p.band(0.585, 0.60))
    for a in (0.27, 0.73):
        p.groove(p.box(a * p.period - 0.009, 0.09, a * p.period + 0.009, 0.59, 0.002))
    plate = p.box(back - 0.80, 0.14, back + 0.80, 0.55, 0.09)
    p.raise_(plate, 3.0)
    p.vent(back - 0.36, 0.20, back + 0.36, 0.49, 6)
    for side in (-1, 1):
        p.light(p.box(back + side * 0.55 - 0.10, 0.31, back + side * 0.55 + 0.10, 0.38, 0.03))
        for y in (0.19, 0.50):
            p.bolt(back + side * 0.73, y, 0.024)
        p.fill(p.box(side * 1.15 - 0.16, 0.12, side * 1.15 + 0.16, 0.17, 0.015), WHITE, rough=0.4)
    p.scuffs(2)


def head_cap(p: Paint):
    p.armour(np.ones_like(p.x))
    p.fill(p.box(-2, -0.16, 2, 0.16, 0.01), WHITE, rough=0.38)  # racing stripe, front to back
    p.fill(p.box(-2, -0.075, 2, 0.075, 0.01), (0.92, 0.92, 0.92), rough=0.38)
    p.team = np.maximum(p.team, p.box(-2, -0.075, 2, 0.075, 0.01))
    p.groove(p.ring(0.735, 0.75) + p.ring(0.225, 0.24))
    ang = np.arctan2(p.y, p.x)
    for k in range(6):
        a = math.pi / 6 + k * math.pi / 3
        line = (np.abs((ang - a + math.pi) % (2 * math.pi) - math.pi) * p.r < 0.008) * p.ring(0.24, 0.735)
        p.groove(line)
        p.bolt(0.64 * math.cos(a + 0.18), 0.64 * math.sin(a + 0.18), 0.022)
    hatch = p.ring(-1, 0.225)
    p.fill(hatch, STEEL, rough=0.35, metal=0.3)
    p.raise_(hatch, 2.0)
    p.light(p.ring(-1, 0.07))
    p.scuffs(3, 0.25)


def base_side(p: Paint):
    p.fill(np.ones_like(p.x), STEEL, rough=0.45, metal=0.3)
    n = 6
    step = p.period / n
    for k in range(n):
        x = k * step
        plate = p.box(x - 0.36 * step, -0.26, x + 0.36 * step, 0.26, 0.05)
        p.armour(plate)
        p.raise_(plate, 3.0)
        p.light(p.box(x - 0.05, -0.19, x + 0.05, -0.15, 0.015))
        for y in (-0.20, 0.20):
            for side in (-1, 1):
                p.bolt(x + side * 0.28 * step, y, 0.016)
        slot = p.box(x + 0.5 * step - 0.022, -0.22, x + 0.5 * step + 0.022, 0.22, 0.02)
        p.fill(slot, DARK)
        p.raise_(slot, -2.0)
    p.fill(p.band(0.33, 0.50) + p.band(-0.50, -0.33), DARK, rough=0.5)
    p.scuffs(4, 0.5)


def base_cap(p: Paint):
    p.fill(np.ones_like(p.x), DARK, rough=0.55)
    p.raise_(p.ring(0.30, 0.42), 2.0)
    p.fill(p.ring(0.46, 0.60), STEEL, rough=0.4, metal=0.3)
    for k in range(10):
        a = k * math.pi / 5
        p.bolt(0.36 * math.cos(a), 0.36 * math.sin(a), 0.02)


def wheel_side(p: Paint):
    p.fill(np.ones_like(p.x), RUBBER, rough=0.9)
    n = 24
    lug_w = p.period / n
    offset = np.where(p.y > -0.04, 0.0, 0.5)
    phase = np.abs((p.x / lug_w + offset + 1.4 * np.abs(p.y + 0.04)) % 1 - 0.5)
    lug = (1 - smooth(0.30, 0.36, phase)) * p.band(-0.15, 1.0)
    p.height += 7 * lug
    p.color *= (0.6 + 1.0 * lug)[..., None]
    p.fill(p.band(-0.75, -0.165), STEEL, rough=0.4, metal=0.3)  # axle


def wheel_cap(p: Paint):
    p.fill(np.ones_like(p.x), RUBBER, rough=0.85)
    ang = np.arctan2(p.y, p.x)
    ribs = 0.5 + 0.5 * np.sign(np.sin(ang * 36))
    p.height += 2.5 * p.ring(0.53, 0.63) * ribs
    p.color *= (1 + 0.7 * p.ring(0.53, 0.63) * ribs)[..., None]
    rim = p.ring(-1, 0.45)
    p.fill(rim, DARK, rough=0.45, metal=0.2)
    p.raise_(p.ring(0.40, 0.45), 3.0)
    p.fill(p.ring(0.40, 0.45), STEEL, rough=0.35, metal=0.3)
    spoke = (1 - smooth(0.045, 0.055, np.abs(((ang / (2 * np.pi / 5)) % 1 - 0.5) * (2 * np.pi / 5) * p.r))) * p.ring(0.10, 0.41)
    p.armour(spoke)
    p.raise_(spoke, 4.0)
    p.light(p.ring(0.465, 0.485))
    p.armour(p.ring(-1, 0.15))
    p.raise_(p.ring(-1, 0.15), 3.0)
    p.joint(np.ones_like(p.x))
    for k in range(5):
        a = k * 2 * math.pi / 5
        p.bolt(0.10 * math.cos(a), 0.10 * math.sin(a), 0.016)


def wheel_inner(p: Paint):
    p.fill(np.ones_like(p.x), RUBBER, rough=0.9)
    p.fill(p.ring(-1, 0.40), DARK, rough=0.6)
    p.raise_(p.ring(0.36, 0.40), 2.0)


def shoulder_side(p: Paint):
    p.armour(np.ones_like(p.x))
    p.groove(p.band(0.0, 0.010))
    p.fill(p.r * 0 + (p.y < -0.095) + 0.0, DARK, rough=0.5)
    p.fill(p.r * 0 + (p.y > 0.095) + 0.0, DARK, rough=0.5)


def shoulder_cap(p: Paint):
    p.armour(np.ones_like(p.x))
    p.groove(p.ring(0.185, 0.197))
    p.fill(p.ring(-1, 0.13), STEEL, rough=0.35, metal=0.3)
    p.raise_(p.ring(-1, 0.13), 3.0)
    p.light(p.ring(0.055, 0.085))
    p.joint(p.ring(-1, 0.19))
    for k in range(6):
        a = k * math.pi / 3
        p.bolt(0.158 * math.cos(a), 0.158 * math.sin(a), 0.012)


def arm_side(p: Paint):
    p.fill(np.ones_like(p.x), STEEL, rough=0.32, metal=0.4)
    p.fill(p.band(0.20, 0.58), DARK, rough=0.45, metal=0.2)
    for k in range(4):
        x = k * p.period / 4
        plate = p.box(x - 0.045, 0.25, x + 0.045, 0.53, 0.02)
        p.fill(plate, STEEL, rough=0.4, metal=0.3)
        p.raise_(plate, 2.5)
    p.armour(p.band(0.215, 0.235) + p.band(0.545, 0.565))
    rings = p.band(0.70, 0.90) * (0.5 + 0.5 * np.sin(p.y * 2 * np.pi / 0.04))
    p.height += 3 * rings
    p.color *= (1 - 0.5 * p.band(0.70, 0.90) + 0.6 * rings)[..., None]
    p.light(p.band(0.655, 0.685) + p.band(0.925, 0.955))
    p.joint(np.ones_like(p.x))


def arm_cap(p: Paint):
    p.fill(np.ones_like(p.x), DARK, rough=0.5)
    p.light(p.ring(-1, 0.028))


def visor_front(p: Paint):
    p.light(np.ones_like(p.x))
    lines = 0.5 + 0.5 * np.sin(p.y * 2 * np.pi / 0.03)
    p.glow = 0.30 + 0.10 * lines
    p.color[:] = np.asarray(WHITE) * 0.35
    for side in (-1, 1):  # eyes
        eye = p.box(side * 0.29 - 0.13, -0.05, side * 0.29 + 0.13, 0.05, 0.05)
        p.glow = np.maximum(p.glow, eye)
    p.team[:] = 1.0


def visor_side(p: Paint):
    p.fill(np.ones_like(p.x), DARK, rough=0.3)
    p.groove(p.box(-2, -0.012, 2, 0.012, 0.002))
    p.light(p.box(-0.30, 0.085, 0.45, 0.115, 0.01))


def rod(p: Paint):
    p.fill(np.ones_like(p.x), STEEL, rough=0.35, metal=0.4)
    p.light(p.y * 0 + smooth(0.72, 0.74, p.y))  # the ball on top
    p.joint(np.ones_like(p.x))


class Chart(NamedTuple):
    rect: Tuple[int, int, int, int]  # x, y, width, height in atlas pixels
    painter: Callable[[Paint], None]
    radius: float  # side: used to turn angle into metres; flat: half width in metres
    span: Tuple[float, float]  # y range in metres
    side: bool


def _side(x, y, w, h, painter, radius, low, high):
    return Chart((x, y, w, h), painter, radius, (low, high), True)


def _flat(x, y, w, h, painter, half_w, half_h=None):
    half_h = half_h or half_w
    return Chart((x, y, w, h), painter, half_w, (-half_h, half_h), False)


CHARTS: Dict[str, Chart] = {
    "head_side": _side(0, 0, 1280, 400, head_side, 1.05, -0.05, 1.25),
    "body_side": _side(0, 400, 1280, 560, body_side, 0.80, -0.70, 0.75),
    "base_side": _side(0, 960, 1280, 384, base_side, 0.36, -0.45, 0.45),
    "wheel_side": _side(0, 1344, 1280, 256, wheel_side, 0.65, -0.70, 0.12),
    "arm_side": _side(0, 1600, 1280, 256, arm_side, 0.10, 0.0, 1.0),
    "shoulder_side": _side(0, 1856, 1280, 192, shoulder_side, 0.26, -0.22, 0.22),
    "head_cap": _flat(1280, 0, 640, 640, head_cap, 1.15),
    "body_cap": _flat(1280, 640, 384, 384, body_cap, 0.90),
    "base_cap": _flat(1664, 640, 384, 384, base_cap, 0.60),
    "wheel_cap": _flat(1280, 1024, 448, 448, wheel_cap, 0.70),
    "wheel_inner": _flat(1728, 1024, 320, 320, wheel_inner, 0.70),
    "shoulder_cap": _flat(1728, 1344, 256, 256, shoulder_cap, 0.29),
    "arm_cap": _flat(1920, 0, 128, 128, arm_cap, 0.12),
    "visor_front": _flat(1280, 1472, 448, 192, visor_front, 0.75, 0.22),
    "visor_side": _flat(1280, 1664, 768, 224, visor_side, 1.20, 0.26),
    "rod": _flat(1280, 1888, 768, 160, rod, 0.60, 1.20),
}

# Mesh name -> (axis index, side chart, chart at the + end, chart at the - end)
PARTS = {
    "Cylinder.002": (2, "wheel_side", "wheel_cap", "wheel_inner"),
    "Cylinder.008": (2, "wheel_side", "wheel_cap", "wheel_inner"),
    "Cylinder.007": (1, "base_side", "base_cap", "base_cap"),
    "Cylinder.006": (2, "shoulder_side", "shoulder_cap", "shoulder_cap"),  # ear and antenna
    "Cylinder.001": (1, "head_side", "head_cap", "body_cap"),
    "Cylinder.005": (1, "arm_side", "arm_cap", "arm_cap"),
    "Cylinder.004": (2, "shoulder_side", "shoulder_cap", "shoulder_cap"),
    "Cylinder.009": (2, "shoulder_side", "shoulder_cap", "shoulder_cap"),
    "Cylinder.003": (1, "body_side", "body_cap", "body_cap"),
}
VISOR = "Cube.001"
VISOR_CENTRE_Y = -0.08


def paint_atlas(charts: Dict[str, Chart], size: int = SIZE) -> Dict[str, Image.Image]:
    sheets = {
        "base": np.zeros((size, size, 3)),
        "team": np.zeros((size, size)),
        "normal": np.zeros((size, size, 3)) + (0.5, 0.5, 1.0),
        "rough": np.zeros((size, size, 3)) + (1.0, 0.6, 0.0),
        "glow": np.zeros((size, size)),
        "own": np.zeros((size, size, 3)),
    }
    for index, chart in enumerate(charts.values()):
        px, py, w, h = chart.rect
        col = (np.arange(w) + 0.5) / w
        row = 1 - (np.arange(h) + 0.5) / h
        low, high = chart.span
        y = low + (high - low) * row
        if chart.side:
            period = 2 * math.pi * chart.radius
            x = (col * WRAP - 0.5) * period
        else:
            period = None
            x = (2 * col - 1) * chart.radius
        paint = Paint(*np.meshgrid(x, y), period=period, seed=index)
        chart.painter(paint)
        gy, gx = np.gradient(paint.height)
        normal = np.dstack([-gx, gy, np.ones_like(gx)])
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        area = np.s_[py:py + h, px:px + w]
        sheets["base"][area] = paint.color
        sheets["team"][area] = paint.team
        sheets["normal"][area] = normal * 0.5 + 0.5
        sheets["rough"][area] = np.dstack([np.ones((h, w)), np.clip(paint.rough, 0.05, 1), paint.metal])
        sheets["glow"][area] = paint.glow
        sheets["own"][area] = np.dstack(paint.own or [paint.stripes, paint.joints, np.zeros((h, w))])
    return {
        name: Image.fromarray((np.clip(data, 0, 1) * 255 + 0.5).astype(np.uint8)) for name, data in sheets.items()
    }


# ---------- Geometry ----------
def place(chart: Chart, x: np.ndarray, y: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Map chart coordinates (turns or metres across, metres up) to atlas coordinates."""
    px, py, w, h = chart.rect
    low, high = chart.span
    across = x / WRAP if chart.side else (x / chart.radius + 1) / 2
    up = (y - low) / (high - low)
    edge = 1.0
    return np.stack(
        [(px + np.clip(across * w, edge, w - edge)) / size, (py + np.clip((1 - up) * h, edge, h - edge)) / size], axis=1
    )


def _place(chart_name: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return place(CHARTS[chart_name], x, y)


def unwrap_triangle(mesh: str, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return texture coordinates and the direction of 'up' in the texture for one triangle."""
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    normal = normal / (np.linalg.norm(normal) or 1.0)
    if mesh == VISOR:
        y = points[:, 1] - VISOR_CENTRE_Y
        up = np.array([0.0, 1.0, 0.0])
        if abs(normal[0]) > 0.7 and points[:, 0].max() < -1.0:
            return _place("visor_front", points[:, 2], y), up
        across = points[:, 0] + 0.58 if abs(normal[2]) > 0.5 else points[:, 2]
        if abs(normal[1]) > 0.7:
            return _place("visor_side", points[:, 2], np.full(3, -0.15)), np.array([-1.0, 0.0, 0.0])
        return _place("visor_side", across, y), up
    if mesh == "Cylinder.006" and points[:, 1].max() > 0.3:
        return _place("rod", points[:, 0], points[:, 1]), np.array([0.0, 1.0, 0.0])

    axis, side, top, bottom = PARTS[mesh]
    along = points[:, axis]
    up = np.eye(3)[axis]
    # Around the axis, 0 is the robot's front (-x) on upright parts.
    a, b = (-points[:, 0], points[:, 2]) if axis == 1 else (points[:, 0], points[:, 1])
    if abs(normal[axis]) > CAP_FACING:
        chart = top if normal[axis] > 0 else bottom
        return _place(chart, a, b), np.eye(3)[2 if axis == 1 else 1]
    turns = np.arctan2(b, a) / (2 * math.pi) + 0.5
    radii = np.hypot(a, b)
    if turns.max() - turns.min() > 0.5:
        turns = np.where(turns < 0.5, turns + 1, turns)
    if radii.min() < 1e-6:  # a point on the axis has no angle of its own
        turns = np.where(radii < 1e-6, turns[radii >= 1e-6].mean(), turns)
    return _place(side, turns, along), up


def _read(doc, blob, index):
    accessor = doc["accessors"][index]
    view = doc["bufferViews"][accessor["bufferView"]]
    dtype = {5126: "<f4", 5123: "<u2", 5125: "<u4"}[accessor["componentType"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[accessor["type"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.frombuffer(blob, dtype, accessor["count"] * width, start).reshape(-1, width)


class MeshRows:
    """Collects the triangles of one mesh."""

    KINDS = {"POSITION": "VEC3", "NORMAL": "VEC3", "TEXCOORD_0": "VEC2", "TANGENT": "VEC4"}

    def __init__(self) -> None:
        self.columns: Dict[str, list] = {name: [] for name in self.KINDS}

    def add(self, points: np.ndarray, normals: np.ndarray, uv: np.ndarray, up: np.ndarray) -> None:
        """Add a triangle. ``up`` is the direction that points up in its texture."""
        # Tangent: the texture's rightward direction, square to each normal.
        (du1, dv1), (du2, dv2) = uv[1] - uv[0], uv[2] - uv[0]
        det = du1 * dv2 - du2 * dv1
        right = (points[1] - points[0]) * dv2 - (points[2] - points[0]) * dv1
        right = right * (np.sign(det) or 1.0)
        tangents = right - normals * (normals @ right)[:, None]
        length = np.linalg.norm(tangents, axis=1, keepdims=True)
        fallback = np.cross(up, normals) + 1e-6
        tangents = np.where(length > 1e-9, tangents / np.maximum(length, 1e-9), fallback)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        hand = np.where(np.cross(normals, tangents) @ up < 0, -1.0, 1.0)
        self.columns["POSITION"].append(points)
        self.columns["NORMAL"].append(normals)
        self.columns["TEXCOORD_0"].append(uv)
        self.columns["TANGENT"].append(np.hstack([tangents, hand[:, None]]))


def pack_glb(generator: str, material: str, scene: dict, meshes: List[Tuple[str, MeshRows]]) -> bytes:
    """Write a binary glTF file. ``scene`` holds its "scene", "scenes" and "nodes" entries."""
    out = bytearray()
    views: List[dict] = []
    accessors: List[dict] = []

    def store(data: np.ndarray, kind: str) -> int:
        data = data.astype("<f4")
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": data.nbytes, "target": 34962})
        accessor = {"bufferView": len(views) - 1, "componentType": 5126, "count": len(data), "type": kind}
        if kind == "VEC3":
            accessor.update(min=data.min(0).tolist(), max=data.max(0).tolist())
        accessors.append(accessor)
        out.extend(data.tobytes())
        return len(accessors) - 1

    packed = []
    for name, rows in meshes:
        attributes = {key: store(np.concatenate(rows.columns[key]), kind) for key, kind in MeshRows.KINDS.items()}
        packed.append({"name": name, "primitives": [{"attributes": attributes, "material": 0}]})

    doc = {
        "asset": {"version": "2.0", "generator": generator},
        **scene,
        "meshes": packed,
        "materials": [{"name": material, "doubleSided": True, "pbrMetallicRoughness": {}}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(out)}],
    }
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    out += b"\0" * (-len(out) % 4)
    total = 12 + 8 + len(head) + 8 + len(out)
    return b"".join(
        [
            struct.pack("<4sII", b"glTF", 2, total),
            struct.pack("<I4s", len(head), b"JSON"), head,
            struct.pack("<I4s", len(out), b"BIN\0"), bytes(out),
        ]
    )


def build_model() -> bytes:
    raw = SOURCE.read_bytes()
    size = struct.unpack("<I", raw[12:16])[0]
    source, blob = json.loads(raw[20:20 + size]), raw[28 + size:]
    meshes = []
    for mesh in source["meshes"]:
        rows = MeshRows()
        for prim in mesh["primitives"]:
            position, normal = (_read(source, blob, prim["attributes"][k]) for k in ("POSITION", "NORMAL"))
            for tri in _read(source, blob, prim["indices"]).reshape(-1, 3):
                points, normals = position[tri].astype(float), normal[tri].astype(float)
                if np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) < 1e-9:
                    continue
                rows.add(points, normals, *unwrap_triangle(mesh["name"], points))
        meshes.append((mesh["name"], rows))
    scene = {"scene": source.get("scene", 0), "scenes": source["scenes"], "nodes": source["nodes"]}
    return pack_glb("tools/make_robot_textures.py", "Robot", scene, meshes)


def save_sheets(prefix: str, charts: Dict[str, Chart], size: int = SIZE, own: bool = False) -> None:
    """Write the images. ``own`` is for what players can give colours of their own."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, sheet in paint_atlas(charts, size).items():
        if name == "own":
            if not own:
                continue
            path = OUT / f"{prefix}_{name}.png"  # the colours of a jpg would run into each other
            sheet.save(path, optimize=True)
        else:
            path = OUT / f"{prefix}_{name}.jpg"
            sheet.save(path, quality=92, subsampling=0)
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size // 1024} KB")


def main() -> None:
    save_sheets("robot", CHARTS, own=True)
    TARGET.write_bytes(build_model())
    print(f"{TARGET.relative_to(ROOT)}: {TARGET.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
