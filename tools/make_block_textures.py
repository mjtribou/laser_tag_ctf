#!/usr/bin/env python3
"""Generate the block texture atlas in models/textures.

Run from the project root after changing a tile:
    python tools/make_block_textures.py

The atlas is a 4x4 grid. Tiles count from the bottom-left, left to right.
Tiles 0-3 are the original art from models/cube.glb; the rest are drawn here
from a height map, colour, roughness and glow, so all maps line up.
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "textures"
GRID = 4
N = 512  # pixels per tile

# Pixel centre coordinates in 0..1, with v pointing up.
U, V = np.meshgrid((np.arange(N) + 0.5) / N, 1.0 - (np.arange(N) + 0.5) / N)


def smooth(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def box(u0, v0, u1, v1, soft=0.008, radius=0.03):
    """Soft-edged rounded rectangle mask."""
    dx = np.abs(U - (u0 + u1) / 2) - (u1 - u0) / 2 + radius
    dy = np.abs(V - (v0 + v1) / 2) - (v1 - v0) / 2 + radius
    dist = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - radius
    return 1.0 - smooth(-soft, soft, dist)


def disc(u, v, r, soft=0.006):
    return 1.0 - smooth(r - soft, r + soft, np.hypot(U - u, V - v))


class Tile:
    def __init__(self, shade, rough=0.6, seed=0):
        rng = np.random.default_rng(seed)
        grain = rng.normal(0, 1, (N, N))
        grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1)) / 3
        self.color = np.repeat((1.2 * shade + 0.008 * grain)[..., None], 3, axis=2)
        self.height = np.zeros((N, N))
        self.rough = np.full((N, N), float(rough))
        self.glow = np.zeros((N, N, 3))

    def paint(self, mask, rgb, amount=1.0):
        m = (mask * amount)[..., None]
        self.color = self.color * (1 - m) + np.asarray(rgb, float) * m

    def shade(self, mask, factor):
        self.color *= (1 + (factor - 1) * mask)[..., None]

    def raise_(self, mask, amount):
        """Raise (or lower) an area, darkening its rim as if dirt collects there."""
        self.height += mask * amount
        rim = 4 * mask * (1 - mask)
        self.shade(rim, 0.72)

    def light(self, mask, rgb):
        self.paint(mask, rgb)
        self.glow = np.maximum(self.glow, mask[..., None] * np.asarray(rgb, float))

    def seam(self, width=0.012):
        """Dark groove around the tile so neighbouring blocks read as separate."""
        edge = np.minimum.reduce([U, V, 1 - U, 1 - V])
        groove = 1.0 - smooth(width * 0.4, width * 1.4, edge)
        self.height -= groove * 3
        self.shade(groove, 0.5)

    def bolts(self, inset=0.09, r=0.018):
        for u in (inset, 1 - inset):
            for v in (inset, 1 - inset):
                self.raise_(disc(u, v, r), 2.0)

    def maps(self):
        gy, gx = np.gradient(self.height)
        normal = np.dstack([-gx, gy, np.ones_like(gx)])  # image rows point down, +Y is up
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        orm = np.dstack([np.ones((N, N)), np.clip(self.rough, 0.05, 1), np.zeros((N, N))])
        return np.clip(self.color, 0, 1), normal * 0.5 + 0.5, orm, np.clip(self.glow, 0, 1)


WARM = (1.0, 0.86, 0.6)
CYAN = (0.55, 0.95, 1.0)


def floor_plates():
    t = Tile(0.50, 0.55, 4)
    for i in (0, 1):
        for j in (0, 1):
            t.raise_(box(0.03 + 0.485 * i, 0.03 + 0.485 * j, 0.485 + 0.485 * i, 0.485 + 0.485 * j), 2.0)
            t.shade(box(0.03 + 0.485 * i, 0.03 + 0.485 * j, 0.485 + 0.485 * i, 0.485 + 0.485 * j), 1.0 + 0.10 * ((i + j) % 2))
    t.seam()
    return t


def floor_tread():
    t = Tile(0.42, 0.5, 5)
    k = 6
    cu, cv = (U * k) % 1 - 0.5, (V * k) % 1 - 0.5
    odd = (np.floor(U * k) + np.floor(V * k)) % 2
    a, b = (cu + cv) / np.sqrt(2), (cu - cv) / np.sqrt(2)
    a, b = np.where(odd, a, b), np.where(odd, b, a)
    lug = 1 - smooth(0.8, 1.1, np.hypot(a / 0.36, b / 0.10))
    t.raise_(lug, 2.5)
    t.shade(lug, 1.35)
    t.seam()
    return t


def floor_light():
    t = Tile(0.48, 0.55, 6)
    t.raise_(box(0.05, 0.05, 0.95, 0.95), 2.0)
    t.raise_(box(0.38, 0.38, 0.62, 0.62), -3.0)
    t.light(box(0.42, 0.42, 0.58, 0.58), CYAN)
    t.bolts(0.13)
    t.seam()
    return t


def wall_vent():
    t = Tile(0.62, 0.55, 7)
    t.raise_(box(0.05, 0.05, 0.95, 0.95), 2.0)
    frame = box(0.13, 0.18, 0.87, 0.82)
    t.raise_(frame, -3.0)
    slat = (V * 14) % 1
    t.height += frame * 5 * slat
    t.shade(frame, 0.35 + 0.65 * slat)
    t.bolts(0.10)
    t.seam()
    return t


def wall_lightbar():
    t = Tile(0.60, 0.5, 8)
    t.raise_(box(0.05, 0.05, 0.95, 0.40), 2.0)
    t.raise_(box(0.05, 0.60, 0.95, 0.95), 2.0)
    t.shade(box(0.0, 0.41, 1.0, 0.59, radius=0.0), 0.45)
    t.light(box(0.08, 0.47, 0.92, 0.53, radius=0.025), WARM)
    t.seam()
    return t


def wall_hazard():
    t = Tile(0.60, 0.6, 9)
    t.raise_(box(0.05, 0.36, 0.95, 0.95), 2.0)
    band = box(0.05, 0.06, 0.95, 0.30)
    stripe = smooth(0.46, 0.5, np.abs(((U + V) * 5) % 1 - 0.5) * 2)
    t.paint(band, (0.12, 0.12, 0.13))
    t.paint(band * stripe, (0.80, 0.62, 0.16))
    # Scuffs keep the paint from looking new.
    rng = np.random.default_rng(1)
    coarse = np.kron(rng.random((64, 64)), np.ones((8, 8)))
    t.paint(band * (coarse > 0.9), (0.45, 0.45, 0.45), 0.5)
    t.raise_(band, 1.0)
    t.bolts(0.12)
    t.seam()
    return t


def wall_hex():
    t = Tile(0.66, 0.45, 10)
    k = 4.0
    u, v = U * k, V * k
    # Offset brick rows of rounded cells tile cleanly at the block edges.
    row = np.floor(v)
    cu, cv = (u + 0.5 * (row % 2)) % 1 - 0.5, v % 1 - 0.5
    cell = 1 - smooth(0.40, 0.46, np.maximum(np.abs(cv), np.abs(cu) * 0.87 + np.abs(cv) * 0.5))
    t.raise_(cell, 3.0)
    t.shade(1 - cell, 0.55)
    t.shade(cell * ((row + np.floor(u + 0.5 * (row % 2))) % 3 == 0), 0.88)
    return t


def wall_circuit():
    t = Tile(0.56, 0.5, 11)
    t.raise_(box(0.05, 0.05, 0.95, 0.95), 2.0)
    rng = np.random.default_rng(3)
    for i in range(5):
        for j in range(5):
            u, v = 0.12 + 0.155 * i, 0.12 + 0.155 * j
            w, h = rng.uniform(0.05, 0.13, 2)
            m = box(u, v, u + w, v + h, soft=0.004, radius=0.012)
            t.raise_(m, rng.choice([-2.0, 2.0, 3.5]))
            t.shade(m, rng.uniform(0.75, 1.2))
    for u, v in ((0.2, 0.84), (0.5, 0.19), (0.81, 0.52)):
        t.light(disc(u, v, 0.014), CYAN)
    t.seam()
    return t


def wall_window():
    t = Tile(0.55, 0.45, 12)
    t.raise_(box(0.05, 0.05, 0.95, 0.95), 2.0)
    pane = box(0.14, 0.24, 0.86, 0.80)
    t.raise_(pane, -3.0)
    t.paint(pane, (0.05, 0.07, 0.10))
    t.rough = np.where(pane > 0.5, 0.2, t.rough)
    lines = smooth(0.80, 0.95, (V * 22) % 1) * (U > 0.20) * (U < 0.80)
    rows = np.random.default_rng(8).uniform(0.25, 0.62, 23)
    lines *= U < 0.20 + rows[np.floor(V * 22).astype(int)]
    t.light(box(0.17, 0.29, 0.83, 0.75) * lines * 0.8, CYAN)
    t.bolts(0.10)
    t.seam()
    return t


def crate():
    t = Tile(0.50, 0.7, 13)
    t.raise_(box(0.12, 0.12, 0.88, 0.88), -3.5)
    t.shade(box(0.12, 0.12, 0.88, 0.88), 0.8)
    for d in (np.abs(U - V), np.abs(U + V - 1)):
        brace = (1 - smooth(0.05, 0.062, d)) * box(0.11, 0.11, 0.89, 0.89)
        t.raise_(brace, 2.5)
        t.shade(brace, 1.25)
    t.bolts(0.06, 0.02)
    t.seam()
    return t


def roof_tiles():
    t = Tile(0.58, 0.65, 14)
    for i in range(4):
        m = box(0.02, 0.02 + 0.245 * i, 0.98, 0.235 + 0.245 * i, soft=0.006, radius=0.015)
        t.raise_(m, 2.0)
        t.shade(m, 0.95 + 0.05 * (i % 2))
    t.seam()
    return t


def roof_fan():
    t = Tile(0.55, 0.55, 15)
    t.raise_(box(0.05, 0.05, 0.95, 0.95), 2.0)
    r, ang = np.hypot(U - 0.5, V - 0.5), np.arctan2(V - 0.5, U - 0.5)
    well = disc(0.5, 0.5, 0.36)
    t.raise_(well, -4.0)
    t.shade(well, 0.35)
    blade = smooth(0.35, 0.5, np.sin(5 * ang + 9 * r)) * well * smooth(0.06, 0.09, r)
    t.raise_(blade, 3.0)
    t.shade(blade, 2.2)
    t.raise_(disc(0.5, 0.5, 0.08), 4.0)
    t.shade(disc(0.5, 0.5, 0.08), 2.4)
    t.bolts(0.12)
    t.seam()
    return t


DRAWN = [
    floor_plates, floor_tread, floor_light, wall_vent,  # 4-7
    wall_lightbar, wall_hazard, wall_hex, wall_circuit,  # 8-11
    wall_window, crate, roof_tiles, roof_fan,  # 12-15
]


def original_tiles():
    """Return (base, normal, roughness) images of the 2x2 atlas inside cube.glb."""
    raw = (ROOT / "models" / "cube.glb").read_bytes()
    size = struct.unpack("<I", raw[12:16])[0]
    doc = json.loads(raw[20:20 + size])
    images = {}
    for image in doc["images"]:
        view = doc["bufferViews"][image["bufferView"]]
        start = 20 + size + 8 + view.get("byteOffset", 0)
        data = Image.open(io.BytesIO(raw[start:start + view["byteLength"]])).convert("RGB")
        images[image["name"].rsplit("_", 1)[1]] = data.resize((2 * N, 2 * N), Image.LANCZOS)
    return images["base"], images["normal"], images["roughness"]


def save_atlas(prefix: str, tiles: Sequence[Tile], first: int = 0, originals: Sequence[Image.Image] = ()) -> None:
    """Write a sheet for each kind of map. ``tiles`` count from ``first``; the original images fill the four before that."""
    sheets = {name: Image.new("RGB", (GRID * N, GRID * N)) for name in ("base", "normal", "rough", "glow")}

    def put(name, tile, image):
        sheets[name].paste(image, ((tile % GRID) * N, (GRID - 1 - tile // GRID) * N))

    for name, sheet in zip(("base", "normal", "rough"), originals):
        for tile in range(4):
            x, y = (tile % 2) * N, (1 - tile // 2) * N
            put(name, tile, sheet.crop((x, y, x + N, y + N)))
    for number, tile in enumerate(tiles, start=first):
        for name, data in zip(("base", "normal", "rough", "glow"), tile.maps()):
            put(name, number, Image.fromarray((data * 255 + 0.5).astype(np.uint8)))

    OUT.mkdir(parents=True, exist_ok=True)
    for name, sheet in sheets.items():
        path = OUT / f"{prefix}_{name}.jpg"
        sheet.save(path, quality=92, subsampling=0)
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size // 1024} KB")


def main() -> None:
    save_atlas("blocks", [draw() for draw in DRAWN], 4, original_tiles())


if __name__ == "__main__":
    main()
