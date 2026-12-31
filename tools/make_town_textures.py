#!/usr/bin/env python3
"""Generate the block textures of the old town, models/textures/town_*.jpg.

Run from the project root after changing a tile:
    python tools/make_town_textures.py

Same layout as the usual sheet (see make_block_textures.py): 4x4 tiles, counted
from the bottom-left, left to right. All of them share a few colours, so that a
town made of them hangs together: lime plaster, grey stone, terracotta and dark
wood. Ochre and teal mark the walls around the two capture points.
"""
from __future__ import annotations

import numpy as np

from make_block_textures import N, OUT, U, V, Tile, box, disc, save_atlas, smooth

PLASTER = (0.76, 0.66, 0.51)
STONE = (0.47, 0.44, 0.40)
COBBLE = (0.36, 0.34, 0.33)
CLAY = (0.60, 0.27, 0.16)
WOOD = (0.40, 0.26, 0.15)
OCHRE = (0.86, 0.52, 0.10)
TEAL = (0.05, 0.47, 0.46)
LAMP = (1.0, 0.68, 0.30)
IRON = (0.10, 0.10, 0.11)


def cloudy(seed: int, sizes=(4, 8, 16, 32)) -> np.ndarray:
    """Return smooth noise around 0 that repeats at the edges."""
    rng, out = np.random.default_rng(seed), np.zeros((N, N))
    for k in sizes:
        grid = rng.normal(0, 1, (k, k))
        x = (np.arange(N) + 0.5) / N * k
        i, f = np.floor(x).astype(int) % k, x % 1
        f = f * f * (3 - 2 * f)
        rows = grid[:, i] * (1 - f) + grid[:, (i + 1) % k] * f
        out += (rows[i] * (1 - f)[:, None] + rows[(i + 1) % k] * f[:, None]) * 2.0 / k ** 0.5
    return out / out.std()


def cells(count: int, seed: int, wobble: float = 0.32):
    """Return, for stones scattered over the tile, how far each pixel is from an edge between two and which stone it is on."""
    rng = np.random.default_rng(seed)
    first, second, which = np.full((N, N), 9.0), np.full((N, N), 9.0), np.zeros((N, N), int)
    for i in range(count):
        for j in range(count):
            cu, cv = (i + 0.5 + rng.uniform(-wobble, wobble) + 0.5 * (j % 2)) / count, (j + 0.5 + rng.uniform(-wobble, wobble)) / count
            du, dv = np.abs(U - cu % 1), np.abs(V - cv % 1)
            d = np.hypot(np.minimum(du, 1 - du), np.minimum(dv, 1 - dv)) * count
            near = d < first
            second = np.where(near, first, np.minimum(second, d))
            which = np.where(near, i * count + j, which)
            first = np.where(near, d, first)
    return second - first, which


def tile(color, rough: float, seed: int, blotch: float = 0.05) -> Tile:
    t = Tile(0.5, rough, seed)
    t.color = t.color / 0.6 * np.asarray(color)
    t.color *= (1 + blotch * cloudy(seed))[..., None]
    return t


def bricks(rows: int, columns: int, gap: float):
    """Return a mask of bricks in staggered rows, and a number for each."""
    v = V * rows
    row = np.floor(v)
    u = (U * columns + 0.5 * (row % 2)) % columns
    du, dv = np.abs(u % 1 - 0.5), np.abs(v % 1 - 0.5)
    edge = np.minimum((0.5 - du) / columns, (0.5 - dv) / rows)
    return smooth(gap * 0.4, gap * 1.6, edge), (row * columns + np.floor(u)).astype(int)


# ---------- Ground ----------
def cobbles(seed: int, count: int) -> Tile:
    t = tile(COBBLE, 0.75, seed, 0.04)
    edge, which = cells(count, seed)
    stone = smooth(0.05, 0.30, edge)
    t.height += 7 * np.sqrt(stone)
    t.shade(1 - stone, 0.42)
    t.color *= np.random.default_rng(seed).uniform(0.82, 1.2, count * count)[which][..., None]
    return t


def paving() -> Tile:
    t = tile(STONE, 0.7, 3, 0.06)
    m, which = bricks(2, 2, 0.012)
    t.height += 3 * m
    t.shade(1 - m, 0.5)
    t.color *= np.array([1.0, 0.90, 1.08, 0.95])[which % 4][..., None]
    return t


# ---------- Walls ----------
def plaster(seed: int = 4) -> Tile:
    t = tile(PLASTER, 0.85, seed, 0.035)
    t.height += 1.2 * cloudy(seed + 50, (16, 32))
    return t


def worn_plaster() -> Tile:
    """Some of it has come off, and shows the bricks."""
    t = plaster(5)
    r = np.hypot((U - 0.55) / 0.36, (V - 0.45) / 0.27) + 0.13 * cloudy(9, (4, 8, 16))
    hole = 1 - smooth(0.78, 0.84, r)
    m, which = bricks(8, 4, 0.010)
    clay = np.asarray(CLAY) * 0.95 * np.random.default_rng(2).uniform(0.8, 1.15, 64)[which % 64][..., None]
    t.color = t.color * (1 - hole)[..., None] + (clay * m[..., None] + np.asarray(STONE) * 0.8 * (1 - m)[..., None]) * hole[..., None]
    t.height += hole * (2.5 * m - 6)
    return t


def footing() -> Tile:
    t = tile(STONE, 0.8, 6, 0.07)
    m, which = bricks(3, 2, 0.013)
    t.height += 5 * m
    t.shade(1 - m, 0.45)
    t.color *= np.random.default_rng(6).uniform(0.85, 1.12, 6)[which % 6][..., None]
    return t


def rubble() -> Tile:
    t = tile(STONE, 0.85, 7, 0.06)
    edge, which = cells(4, 11)
    stone = smooth(0.03, 0.16, edge)
    t.height += 6 * stone
    t.shade(1 - stone, 0.45)
    t.color *= np.random.default_rng(12).uniform(0.78, 1.15, 16)[which][..., None]
    return t


def cornice() -> Tile:
    """The top of a wall: a moulding, and the ends of the roof tiles above it."""
    t = plaster(8)
    for low, high, up in ((0.40, 0.52, 3.0), (0.54, 0.62, 5.0)):
        m = box(-0.1, low, 1.1, high, radius=0.0)
        t.raise_(m, up)
        t.shade(m, 1.08)
    tiles = box(-0.1, 0.66, 1.1, 1.1, radius=0.0)
    wave = np.sqrt(np.clip(1 - ((U * 4 % 1 - 0.5) / 0.47) ** 2, 0, 1))
    t.paint(tiles, CLAY)
    t.height += tiles * 14 * wave
    t.shade(tiles * (1 - smooth(0.0, 0.5, wave)), 0.35)
    t.shade(box(-0.1, 0.62, 1.1, 0.67, radius=0.0), 0.35)
    return t


def roof() -> Tile:
    t = tile(CLAY, 0.75, 9, 0.06)
    wave = np.sqrt(np.clip(1 - ((U * 4 % 1 - 0.5) / 0.49) ** 2, 0, 1))
    row = V * 3
    t.height += 12 * wave + 5 * (1 - row % 1)
    t.shade(1 - smooth(0.0, 0.55, wave), 0.45)
    t.shade(1 - smooth(0.0, 0.10, row % 1), 0.5)
    k = (np.floor(row) * 4 + np.floor(U * 4)).astype(int)
    t.color *= np.random.default_rng(3).uniform(0.82, 1.18, 12)[k][..., None]
    return t


def window(lit: bool) -> Tile:
    t = plaster(10)
    t.raise_(box(0.10, 0.06, 0.90, 0.14, radius=0.01), 6.0)  # the sill
    t.paint(box(0.10, 0.06, 0.90, 0.14, radius=0.01), STONE)
    if lit:
        for u0, u1 in ((0.06, 0.24), (0.76, 0.94)):
            _shutter(t, u0, u1)
        pane = box(0.27, 0.16, 0.73, 0.88, radius=0.02)
        t.raise_(pane, -6.0)
        t.paint(pane, IRON)
        for u0, u1 in ((0.30, 0.485), (0.515, 0.70)):
            for v0, v1 in ((0.19, 0.40), (0.43, 0.62), (0.65, 0.85)):
                glass = box(u0, v0, u1, v1, radius=0.01)
                t.light(glass * (0.75 + 0.25 * V), LAMP)
    else:
        for u0, u1 in ((0.17, 0.49), (0.51, 0.83)):
            _shutter(t, u0, u1)
    return t


def _shutter(t: Tile, u0: float, u1: float) -> None:
    m = box(u0, 0.16, u1, 0.88, radius=0.01)
    t.paint(m, WOOD)
    t.raise_(m, 4.0)
    slats = box(u0 + 0.025, 0.20, u1 - 0.025, 0.84, radius=0.0)
    slope = V * 18 % 1
    t.height += slats * 3 * slope
    t.shade(slats, 0.55 + 0.55 * slope)


def frieze(color, seed: int, diamonds: bool) -> Tile:
    """Plaster with a band of glazed tiles, in the colour of a capture point."""
    t = plaster(seed)
    band = box(-0.1, 0.16, 1.1, 0.84, radius=0.0)
    t.paint(band, tuple(0.35 * c for c in STONE))
    k = 4
    u, v = U * k % 1 - 0.5, (V - 0.16) / 0.68 * 3 % 1 - 0.5
    piece = (1 - smooth(0.40, 0.46, np.maximum(np.abs(u), np.abs(v)))) * band
    n = (np.floor(U * k) + np.floor((V - 0.16) / 0.68 * 3)).astype(int)
    t.paint(piece, color)
    light = (np.abs(u) + np.abs(v) < 0.30) if diamonds else (np.hypot(u, v) < 0.26)
    t.paint(piece * light * (n % 2 == 0), tuple(0.25 + 0.72 * c for c in PLASTER))
    t.color *= (1 + 0.10 * piece * np.random.default_rng(seed).uniform(-1, 1, 16)[n % 16])[..., None]
    t.raise_(piece, 2.5)
    t.rough = np.where(piece > 0.5, 0.25, t.rough)
    for low, high in ((0.10, 0.16), (0.84, 0.90)):
        t.raise_(box(-0.1, low, 1.1, high, radius=0.0), 4.0)
    return t


# ---------- Wood ----------
def grain(t: Tile, across: np.ndarray, along: np.ndarray, seed: int) -> None:
    lines = np.sin(across * 90 + 2.2 * cloudy(seed, (4, 8)) + 1.5 * np.sin(along * 2 * np.pi))
    t.color *= (1 + 0.09 * lines)[..., None]
    t.height += 0.7 * lines


def planks() -> Tile:
    t = tile(WOOD, 0.8, 13, 0.05)
    grain(t, V, U, 21)
    board = V * 4
    m = smooth(0.02, 0.07, np.minimum(board % 1, 1 - board % 1))
    t.height += 4 * m
    t.shade(1 - m, 0.35)
    t.color *= np.array([1.0, 0.86, 1.12, 0.94])[np.floor(board).astype(int)][..., None]
    for u in (0.06, 0.94):
        for k in range(4):
            t.paint(disc(u, (k + 0.5) / 4, 0.014), IRON)
    return t


def crate() -> Tile:
    t = planks()
    brace = (1 - smooth(0.06, 0.07, np.abs(U - V))) * box(0.1, 0.1, 0.9, 0.9)
    frame = 1 - box(0.13, 0.13, 0.87, 0.87, radius=0.0)
    for m in (brace, frame):
        t.paint(m, tuple(1.25 * c for c in WOOD))
        t.raise_(m, 6.0)
    for u in (0.065, 0.935):
        for v in (0.065, 0.935):
            t.paint(disc(u, v, 0.035), IRON)
            t.raise_(disc(u, v, 0.035), 2.0)
    t.seam(0.010)
    return t


def main() -> None:
    save_atlas("town", [
        cobbles(1, 5), cobbles(2, 6), paving(), plaster(),  # 0-3
        worn_plaster(), footing(), cornice(), roof(),  # 4-7
        planks(), crate(), window(True), window(False),  # 8-11
        frieze(OCHRE, 14, True), frieze(TEAL, 15, False), rubble(), plaster(16),  # 12-15
    ])


if __name__ == "__main__":
    main()
