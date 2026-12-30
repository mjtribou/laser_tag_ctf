"""Where shots go and what they hit. Shots are instant; the tracers are only for show.

The server decides every shot. A client runs the same rules to draw its own
shots at once, so nothing here needs the game engine, and even the random
spread comes out the same on both sides.
"""
from __future__ import annotations

import math
import random
from typing import Any, Hashable, Iterable, Mapping, Optional, Sequence, Set, Tuple

from game.transform import forward_vector

Point = Tuple[float, float, float]
Cell = Tuple[int, int, int]

EYE_HEIGHT = 0.30  # above a player's centre, as a share of their height
MOST_RECOIL = 4.0  # degrees


# ---------- Spread ----------
def spread_degrees(gameplay: Mapping[str, Any], speed: float, on_ground: bool, recoil: float) -> float:
    """Return how far from the aim a shot may go. ``speed`` is in metres a second, across the floor."""
    moving = min(1.0, speed / max(0.1, float(gameplay.get("run_speed", 7.0)))) if on_ground else 1.0
    return float(gameplay.get("base_spread_deg", 1.0)) + float(gameplay.get("spread_move_factor", 2.0)) * moving + recoil


def recoil_after_shot(gameplay: Mapping[str, Any], recoil: float) -> float:
    # The setting's sign only sets which way the client's crosshair kicks.
    return min(MOST_RECOIL, recoil + abs(float(gameplay.get("recoil_per_shot_deg", 0.18))))


def recoil_after_time(gameplay: Mapping[str, Any], recoil: float, dt: float) -> float:
    recoil *= math.exp(-max(0.0, float(gameplay.get("recoil_decay_hz", 7.5))) * max(0.0, dt))
    return recoil if recoil >= 1e-4 else 0.0


def shot_chance(pid: int, number: Optional[int], pellet: int = 0) -> Tuple[float, float]:
    """Return the luck of one shot: which way it strays, and what share of the spread.

    A numbered shot always gets the same luck, so its shooter can work it out too.
    Blasters that fire several at once have some for each.
    """
    dice = random if number is None else random.Random(f"{pid}:{number}:{pellet}" if pellet else f"{pid}:{number}")
    return dice.uniform(0.0, 2.0 * math.pi), math.sqrt(dice.random())


def shot_direction(yaw: float, pitch: float, spread_deg: float, chance: Tuple[float, float]) -> Point:
    """Return the direction of a shot. ``yaw`` and ``pitch`` are in radians."""
    fx, fy, fz = forward_vector(yaw, pitch)
    stray = math.radians(max(0.0, spread_deg)) * chance[1]
    if stray <= 1e-9:
        return fx, fy, fz
    rx, ry = math.cos(yaw), math.sin(yaw)  # to the right, and level
    ux, uy, uz = ry * fz, -rx * fz, rx * fy - ry * fx  # up from the shot
    across, up = math.sin(stray) * math.cos(chance[0]), math.sin(stray) * math.sin(chance[0])
    ahead = math.cos(stray)
    return (fx * ahead + rx * across + ux * up, fy * ahead + ry * across + uy * up, fz * ahead + uz * up)


# ---------- Hits ----------
def distance_to_wall(solid: Set[Cell], cube: float, start: Point, direction: Point, reach: float) -> Optional[float]:
    """Return how far a shot goes before it meets a block, or None. Walks the grid one cell at a time."""
    # One axis at a time, in the open rather than in loops: bots look around thousands of times a second.
    (x, y, z), (dx, dy, dz) = start, direction
    cx, cy, cz = math.floor(x / cube), math.floor(y / cube), math.floor(z / cube)
    # For each axis: which way it crosses cells, how far to the first crossing, and between them
    step_x = step_y = step_z = 0
    next_x = next_y = next_z = width_x = width_y = width_z = math.inf
    if abs(dx) > 1e-12:
        step_x = 1 if dx > 0 else -1
        next_x, width_x = ((cx + (dx > 0)) * cube - x) / dx, cube / abs(dx)
    if abs(dy) > 1e-12:
        step_y = 1 if dy > 0 else -1
        next_y, width_y = ((cy + (dy > 0)) * cube - y) / dy, cube / abs(dy)
    if abs(dz) > 1e-12:
        step_z = 1 if dz > 0 else -1
        next_z, width_z = ((cz + (dz > 0)) * cube - z) / dz, cube / abs(dz)
    while True:
        if next_x <= next_y and next_x <= next_z:
            gone = next_x
            cx += step_x
            next_x += width_x
        elif next_y <= next_z:
            gone = next_y
            cy += step_y
            next_y += width_y
        else:
            gone = next_z
            cz += step_z
            next_z += width_z
        if gone > reach:
            return None
        if (cx, cy, cz) in solid:
            return max(0.0, gone)


def nearest_player(
    start: Point, direction: Point, reach: float, places: Iterable[Tuple[Hashable, Sequence[float]]],
    radius: float, height: float,
) -> Optional[Tuple[Hashable, float]]:
    """Return who a shot meets first and how far away, or None. ``places`` are the centres of players."""
    best = None
    half = (radius, radius, 0.5 * height)
    for who, centre in places:
        enter, leave = 0.0, reach
        for s, d, c, h in zip(start, direction, centre, half):
            if abs(d) < 1e-9:
                if abs(s - c) > h:
                    break
                continue
            near, far = sorted(((c - h - s) / d, (c + h - s) / d))
            enter, leave = max(enter, near), min(leave, far)
            if enter > leave:
                break
        else:
            if best is None or enter < best[1]:
                best = (who, enter)
    return best


def trace(
    solid: Set[Cell], cube: float, start: Point, direction: Point, reach: float,
    places: Iterable[Tuple[Hashable, Sequence[float]]], radius: float, height: float,
) -> Tuple[Point, Optional[Hashable], bool]:
    """Return where a shot ends, who it hit if anyone, and whether it hit anything at all."""
    wall = distance_to_wall(solid, cube, start, direction, reach)
    hit = nearest_player(start, direction, reach if wall is None else wall, places, radius, height)
    gone = hit[1] if hit is not None else reach if wall is None else wall
    end = tuple(s + d * gone for s, d in zip(start, direction))
    return end, hit[0] if hit is not None else None, hit is not None or wall is not None
