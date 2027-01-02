"""Which throw lands where: for every pair of an arena's spots, how to throw a gadget from one so that it goes off at the other.

    python -m tools.make_throws

makes the files. Finding a throw by trying takes too long during a match, but
adjusting one that works from half a metre away does not.
"""
from __future__ import annotations

import math
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .constants import PLAYER_HEIGHT
from .gadgets import GADGETS
from .throwing import RADIUS, ROLLING, SLIDING, STEP, Arm, Cell, Point, Throw, flight, has_room, steps_in

FOLDER = Path(__file__).resolve().parents[1] / "configs" / "throws"
NEAR_ENOUGH = 1.5  # metres from the spot
PITCHES = np.linspace(-0.35, 1.3, 12)
POWERS = np.linspace(0.04, 1.0, 16)  # shares of the strongest throw
SHAKY = (math.radians(2.0), 0.04)  # a throw has to come close if it is this much to the side, or this much harder or softer
NEVER = 255


class Blocks:
    """The blocks of an arena, to look up many places at once."""

    def __init__(self, solid: Iterable[Cell], cube: float) -> None:
        cells = np.array(sorted(solid), np.int32)
        self.cube, self.low = cube, cells.min(axis=0) - 1
        self.size = cells.max(axis=0) - self.low + 2
        self.full = np.zeros(self.size, bool)
        self.full[tuple((cells - self.low).T)] = True
        self.mark = zlib.crc32(cells.tobytes()) ^ int(cube * 1000)  # another arena has another one

    def inside(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        i, j, k = (np.floor(v / self.cube).astype(np.int32) - low for v, low in zip((x, y, z), self.low))
        known = (i >= 0) & (i < self.size[0]) & (j >= 0) & (j < self.size[1]) & (k >= 0) & (k < self.size[2])
        return (z < 0.0) | (known & self.full[np.where(known, i, 0), np.where(known, j, 0), np.where(known, k, 0)])


def flights(blocks: Blocks, start: np.ndarray, speed: np.ndarray, seconds: float, gravity: float) -> np.ndarray:
    """Return where many gadgets go off. The same as throwing.flight, which says more about it."""
    (x, y, z), (vx, vy, vz) = (np.array(v, np.float64).T for v in (start, speed))
    rolls_at = np.full(len(x), np.inf)

    def rubbed(along: np.ndarray, against: np.ndarray) -> np.ndarray:
        safe = np.maximum(along, 1e-6)
        return np.where(along > 1e-6, np.maximum(ROLLING, 1.0 - SLIDING * np.abs(against) / safe), 1.0)

    for _ in range(steps_in(seconds)):
        vz = vz - gravity * STEP
        nx, ny, nz = x + vx * STEP, y + vy * STEP, z + vz * STEP
        hit = (vx != 0.0) & blocks.inside(nx + np.copysign(RADIUS, vx), y, z)
        left = np.where(hit, rubbed(np.hypot(vy, vz), vx), 1.0)
        nx, vx, vy, vz = np.where(hit, x, nx), np.where(hit, 0.0, vx), vy * left, vz * left
        hit = (vy != 0.0) & blocks.inside(nx, ny + np.copysign(RADIUS, vy), z)
        left = np.where(hit, rubbed(np.hypot(vx, vz), vy), 1.0)
        ny, vy, vx, vz = np.where(hit, y, ny), np.where(hit, 0.0, vy), vx * left, vz * left
        rising = vz > 0.0
        above = blocks.inside(nx, ny, nz + np.where(rising, RADIUS, -RADIUS))
        up, down = rising & above, ~rising & above
        across = np.hypot(vx, vy)
        fell = down & (vz < -1.0)
        rolls_at = np.where(fell, ROLLING * across, rolls_at)
        slows = np.where(across > rolls_at, np.maximum(rolls_at, across - SLIDING * gravity * STEP) / np.maximum(across, 1e-9), 1.0)
        left = np.where(fell, rubbed(across, vz), np.where(down, slows, 1.0))
        vx, vy = vx * left, vy * left
        nz = np.where(up, z, np.where(down, np.maximum(0.0, np.floor((nz - RADIUS) / blocks.cube + 1.0) * blocks.cube) + RADIUS, nz))
        vz = np.where(up | down, 0.0, vz)
        x, y, z = nx, ny, nz
    return np.stack([x, y, z], axis=1)


def _leaves(arm: Arm, at: np.ndarray, yaw: np.ndarray, pitch: np.ndarray, power: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The same as Arm.leaves, for many."""
    from .throwing import AHEAD

    x, y, speed = -np.sin(yaw), np.cos(yaw), arm.fastest * np.minimum(1.0, power / arm.longest)
    across = speed * np.cos(pitch)
    return (np.stack([at[0] + x * AHEAD, at[1] + y * AHEAD, np.full_like(x, at[2] + arm.eyes)], axis=1),
            np.stack([x * across, y * across, speed * np.sin(pitch) + arm.lob], axis=1))


def find(arm: Arm, blocks: Blocks, feet: Sequence[float], targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the pitch, the power and how far off it ends up, for the best throw from a place at each target. All are places on the floor."""
    at = np.array([feet[0], feet[1], feet[2] + 0.5 * PLAYER_HEIGHT])
    goal = targets + np.array([0.0, 0.0, RADIUS])
    yaw = np.arctan2(-(goal[:, 0] - at[0]), goal[:, 1] - at[1])
    n = len(goal)

    def off(pitch: np.ndarray, power: np.ndarray, turn: float = 0.0) -> np.ndarray:
        """Return how far each of some throws at each target ends up from it: targets x throws."""
        tries = pitch.shape[1]
        ends = flights(blocks, *_leaves(arm, at, np.repeat(yaw, tries) + turn, pitch.ravel(), np.clip(power, 0.05, arm.longest).ravel()), arm.fuse, arm.gravity)
        return np.linalg.norm(ends.reshape(n, tries, 3) - goal[:, None], axis=2)

    pitch, power = (np.broadcast_to(v.ravel(), (n, v.size)) for v in np.meshgrid(PITCHES, POWERS * arm.longest, indexing="ij"))
    first = off(pitch, power)
    best = np.argsort(first, axis=1)[:, :4]  # and close in on those
    step = 0.5 * (POWERS[1] - POWERS[0]) * arm.longest
    near = np.linspace(-1.0, 1.0, 9) * step
    rows = np.arange(n)[:, None]
    pitch, power = np.repeat(pitch[rows, best], len(near), axis=1), np.clip((power[rows, best][:, :, None] + near).reshape(n, -1), 0.05, arm.longest)
    sure = off(pitch, power)
    shaky = np.mean([off(pitch, power, SHAKY[0]), off(pitch, power, -SHAKY[0]), off(pitch, power * (1 + SHAKY[1])), off(pitch, power * (1 - SHAKY[1]))], axis=0)
    score = np.where(sure <= NEAR_ENOUGH, sure + 0.5 * shaky, 1e3 + sure)
    pick = score.argmin(axis=1)
    rows = rows[:, 0]
    x, y, z = _leaves(arm, at, yaw, np.zeros(n), np.zeros(n))[0].T
    walled = np.any([blocks.inside(x + dx, y + dy, z + dz) for dx, dy, dz in RADIUS * np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])], axis=0)
    return pitch[rows, pick], power[rows, pick], np.where((shaky[rows, pick] <= 2.5 * NEAR_ENOUGH) & ~walled, sure[rows, pick], 99.0)


class Book:
    """The throws of one arena. Gadgets that take as long to go off fly the same way."""

    def __init__(self, mark: int, fuses: Mapping[str, float], pages: Mapping[float, Tuple[np.ndarray, np.ndarray]]) -> None:
        self.mark, self.fuses = mark, dict(fuses)  # of each gadget
        self.pages = dict(pages)  # for each fuse: pitches and powers from each spot to each, in steps; NEVER if there is none
        self.can = {g: self.pages[f][0] != NEVER for g, f in self.fuses.items()}  # from each spot to each

    def throw(self, gadget: str, arm: Arm, start: int, end: int) -> Optional[Tuple[float, float]]:
        """Return the pitch and the power from one spot to another."""
        if abs(self.fuses[gadget] - arm.fuse) > 0.01 or not self.can[gadget][start, end]:
            return None
        pitch, power = self.pages[self.fuses[gadget]]
        return float(pitch[start, end]) / 100.0 - 0.5, float(power[start, end]) / 250.0 * arm.longest

    def write(self, file: Path) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        fuses = sorted(self.pages)
        _read.cache_clear()
        np.savez_compressed(file, mark=self.mark, gadgets=[self.fuses[g] for g in GADGETS], fuses=fuses, pitch=np.stack([self.pages[f][0] for f in fuses]), power=np.stack([self.pages[f][1] for f in fuses]))


def page(pitch: np.ndarray, power: np.ndarray, off: np.ndarray, longest: float) -> Tuple[np.ndarray, np.ndarray]:
    good = off <= NEAR_ENOUGH
    return np.where(good, np.rint((pitch + 0.5) * 100.0), NEVER).astype(np.uint8), np.where(good, np.rint(power / longest * 250.0), 0).astype(np.uint8)


@lru_cache(maxsize=None)
def _read(name: str) -> Optional[Book]:
    file = FOLDER / f"{name}.npz"
    if not file.exists():
        return None
    with np.load(file) as data:
        pages = {float(f): (data["pitch"][i], data["power"][i]) for i, f in enumerate(data["fuses"])}
        return Book(int(data["mark"]), {g: float(f) for g, f in zip(GADGETS, data["gadgets"])}, pages)


def mark_of(blocks: Blocks, places: np.ndarray) -> int:
    """Return a number that is another one for other blocks or other spots, or the same in another order."""
    return zlib.crc32(np.rint(np.asarray(places, np.float64) * 100.0).astype(np.int32).tobytes(), blocks.mark)


def book_for(name: str, solid: Iterable[Cell], cube: float, places: np.ndarray) -> Optional[Book]:
    """Return the throws between the spots of an arena, or None if there are none for it as it is now."""
    book = _read(name)
    return book if book is not None and book.mark == mark_of(Blocks(solid, cube), places) else None


def adjust(arm: Arm, solid: Set[Cell], cube: float, at: Point, target: Point, guess: Tuple[float, float], within: float = NEAR_ENOUGH) -> Optional[Throw]:
    """Return a throw that goes off at a place on the floor, from one that does from close by, or None if it does not work from here. ``at`` is the middle of the thrower."""
    goal = (target[0], target[1], target[2] + RADIUS)
    yaw = math.atan2(-(goal[0] - at[0]), goal[1] - at[1])
    pitch, power = guess
    if not has_room(solid, cube, arm.leaves(at, yaw, 0.0, 0.0)[0]):
        return None  # there is a wall right in front
    best: Optional[Tuple[float, Throw]] = None
    for _ in range(5):
        start, speed = arm.leaves(at, yaw, pitch, power)
        end = flight(solid, cube, start, speed, arm.fuse, arm.gravity)[-1]
        off = math.dist(end, goal)
        if best is None or off < best[0]:
            best = off, Throw(yaw, pitch, power, end)
        if off < 0.3 * within:
            break
        far = math.dist(goal[:2], start[:2])
        came = (end[0] - start[0]) * -math.sin(yaw) + (end[1] - start[1]) * math.cos(yaw)
        if came < 0.5:
            break
        power = max(0.05, min(arm.longest, power * (far / came) ** 0.8))
    return best[1] if best is not None and best[0] <= within else None
