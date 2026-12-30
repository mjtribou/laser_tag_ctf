"""What makes a noise, and how much of it is left somewhere else.

The kinds are in configs/noises.json, which the Android app reads as well (its
Noise.kt works these out in the same way). Nothing here plays a sound or needs
the game engine: it says how loud things are, so that whoever listens, a person
or one day a robot, hears the same.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, NamedTuple, Optional, Set, Tuple

from game.shooting import distance_to_wall

Point = Tuple[float, float, float]
Cell = Tuple[int, int, int]

FAINTEST = 0.01  # anything quieter than this is not heard at all
NEAR = 5.0  # metres at which a noise is half as loud as right beside it
CROUCHING = 0.45  # how loud a motor is that is held back, as when walking on purpose, next to one at the same speed
QUIETEST_SPEED = 0.3  # metres a second; slower wheels are silent
QUIETEST_FALL = 2.5  # metres a second; anything softer is not heard to land
HARDEST_FALL = 12.0
SURFACE = 0.3  # metres; a noise on a wall is not behind it


@dataclass(frozen=True)
class Kind:
    loud: float
    reach: Optional[float] = None  # None if it has no place
    walls: float = 1.0
    everywhere: bool = False


class Noise(NamedTuple):
    """Something that was to be heard. ``much`` is how loud it was for one of its kind, from 0 to 1."""

    kind: str
    at: Optional[Point] = None
    much: float = 1.0
    pid: Optional[int] = None  # whose it is, or whom it happened to


class Heard(NamedTuple):
    strength: float  # from 0 to 1
    dull: float  # how much of its treble is lost, from 0 to 1


@lru_cache(maxsize=1)
def kinds() -> Mapping[str, Kind]:
    data = json.loads((Path(__file__).resolve().parents[1] / "configs" / "noises.json").read_text())
    return {name: Kind(**kind) for name, kind in data["kinds"].items()}


# ---------- How loud things are ----------
def rolling(speed: float, run_speed: float, crouching: bool = False) -> float:
    """Return how loud a robot's motor and tyres are: 1 when running, and next to nothing when walking or crouching on purpose."""
    if speed < QUIETEST_SPEED:
        return 0.0
    return min(1.0, (speed / max(0.1, run_speed)) ** 2.7) * (CROUCHING if crouching else 1.0)


def landing(fall_speed: float) -> float:
    """Return how loud it is to land at this speed, in metres a second."""
    if fall_speed < QUIETEST_FALL:
        return 0.0
    return min(1.0, fall_speed / HARDEST_FALL)


# ---------- How much gets to you ----------
def heard(name: str, distance: float, wall: float = 0.0, much: float = 1.0) -> Heard:
    """Return what is left of a noise this far away, with so many metres of ``wall`` in between."""
    kind = kinds()[name]
    if much <= 0.0:
        return Heard(0.0, 0.0)
    if kind.reach is None:
        return Heard(kind.loud * much, 0.0)
    reach = kind.reach * math.sqrt(much)  # half the noise does not only sound quieter, it also gets less far
    left = max(0.0, 1.0 - (distance / reach) ** 2) / (1.0 + distance / NEAR)
    if kind.everywhere:
        left = 0.5 + 0.5 * left
    dull = 0.3 * min(1.0, distance / 100.0)
    if wall > 0.0:
        left *= kind.walls ** (0.7 + 0.1 * wall)
        dull = min(1.0, dull + 0.55 + 0.03 * wall)
    strength = kind.loud * much * left
    return Heard(strength, dull) if strength >= FAINTEST else Heard(0.0, dull)


def wall_between(solid: Set[Cell], cube: float, a: Point, b: Point) -> float:
    """Return how many metres there are from the first wall to the last between two places, or 0 if nothing is in the way."""
    way = tuple(q - p for p, q in zip(a, b))
    far = math.hypot(*way)
    if far <= SURFACE:
        return 0.0
    way = tuple(v / far for v in way)
    first = distance_to_wall(solid, cube, a, way, far - SURFACE)
    if first is None:
        return 0.0
    last = distance_to_wall(solid, cube, b, tuple(-v for v in way), far) or 0.0
    return max(0.1, far - first - last)
