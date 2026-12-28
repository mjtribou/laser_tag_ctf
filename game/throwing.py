"""Where a grenade goes, and how to throw one so that it ends up in the right place.

A simple stand-in for the physics engine, quick enough to try out many throws.
"""
from __future__ import annotations

import math
from typing import Any, Callable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

Cell = Tuple[int, int, int]
Point = Tuple[float, float, float]

RADIUS = 0.2
STEP = 1.0 / 60.0
SLIDING = 0.25  # friction with the blocks
ROLLING = 5.0 / 7.0  # of its speed is left once a ball rolls instead of sliding
AHEAD = 0.65  # it leaves the hand this far in front of the thrower
EYES = 0.3  # of the player's height above their middle
LEEWAY = math.radians(2.5)  # to either side
PITCHES = (0.1, 0.4, 0.7, 1.0, 1.25)  # radians, to try out


class Throw(NamedTuple):
    yaw: float
    pitch: float
    power: float  # seconds of holding it back
    ends: Point


class Arm:
    """The throws that the settings allow."""

    def __init__(self, gameplay: Mapping[str, Any]) -> None:
        def setting(name: str, default: float) -> float:
            return float(gameplay.get(name, default))

        self.longest = setting("grenade_max_charge", 1.5)
        self.fastest = setting("grenade_throw_speed", 15.0)
        self.lob = setting("grenade_lob_speed", 5.0)
        self.fuse = setting("grenade_fuse", 3.0)
        self.gravity = setting("gravity", 9.81)
        self.eyes = EYES * setting("player_height", 1.8)

    def leaves(self, at: Point, yaw: float, pitch: float, power: float) -> Tuple[Point, Point]:
        """Return where a grenade starts and how fast, thrown by someone who stands still."""
        speed = self.fastest * min(1.0, power / self.longest)
        x, y = -math.sin(yaw), math.cos(yaw)
        across = speed * math.cos(pitch)
        return (at[0] + x * AHEAD, at[1] + y * AHEAD, at[2] + self.eyes), (x * across, y * across, speed * math.sin(pitch) + self.lob)


def flight(solid: Set[Cell], cube: float, start: Point, speed: Point, seconds: float, gravity: float = 9.81) -> List[Point]:
    """Follow a grenade through the blocks. It does not bounce, but slides and then rolls on.

    Whatever it runs into takes some of its speed along the surface, too.
    """
    def inside(x: float, y: float, z: float) -> bool:
        return z < 0.0 or (math.floor(x / cube), math.floor(y / cube), math.floor(z / cube)) in solid

    def rubbed(along: float, against: float) -> float:
        """Return the share of its speed ``along`` a surface that is left after hitting it."""
        return max(ROLLING, 1.0 - SLIDING * abs(against) / along) if along > 1e-6 else 1.0

    (x, y, z), (vx, vy, vz) = start, speed
    path = [start]
    rolls_at = math.inf  # the speed at which it stops sliding
    for _ in range(int(round(seconds / STEP))):
        vz -= gravity * STEP
        nx, ny, nz = x + vx * STEP, y + vy * STEP, z + vz * STEP
        if vx and inside(nx + math.copysign(RADIUS, vx), y, z):
            left = rubbed(math.hypot(vy, vz), vx)
            nx, vx, vy, vz = x, 0.0, vy * left, vz * left
        if vy and inside(nx, ny + math.copysign(RADIUS, vy), z):
            left = rubbed(math.hypot(vx, vz), vy)
            ny, vy, vx, vz = y, 0.0, vx * left, vz * left
        if vz > 0.0 and inside(nx, ny, nz + RADIUS):
            nz, vz = z, 0.0
        elif vz <= 0.0 and inside(nx, ny, nz - RADIUS):
            across = math.hypot(vx, vy)
            if vz < -1.0:  # it has just come down
                rolls_at = ROLLING * across
                left = rubbed(across, vz)
            else:
                left = max(rolls_at, across - SLIDING * gravity * STEP) / across if across > rolls_at else 1.0
            vx, vy, vz = vx * left, vy * left, 0.0
            nz = max(0.0, math.floor((nz - RADIUS) / cube + 1.0) * cube) + RADIUS
        x, y, z = nx, ny, nz
        path.append((x, y, z))
    return path


def aim(arm: Arm, solid: Set[Cell], cube: float, at: Point, target: Point, reach: float,
        good: Callable[[Point], bool] = lambda end: True) -> Optional[Throw]:
    """Return a throw from ``at`` that goes off within ``reach`` of ``target``, or None if there is none.

    ``at`` is the middle of the thrower. The flattest throw that works is the best,
    as it is the easiest. ``good`` has the last word on where it goes off.
    """
    def lands(turned: float, pitch: float, power: float) -> Tuple[Point, Point]:
        start, speed = arm.leaves(at, turned, pitch, power)
        return start, flight(solid, cube, start, speed, arm.fuse, arm.gravity)[-1]

    def safe(pitch: float, power: float) -> bool:
        """Return whether it still gets there if it is a little off, and does not just scrape through a gap."""
        return all(math.dist(lands(yaw + turn, pitch, power)[1], target) <= 1.5 * reach for turn in (-LEEWAY, LEEWAY))

    yaw = math.atan2(-(target[0] - at[0]), target[1] - at[1])
    far = math.dist(at[:2], target[:2]) - AHEAD
    if far <= 0.0:
        return None
    best: Optional[Tuple[float, Throw]] = None
    for pitch in PITCHES:
        power = _power(arm, far, pitch, at[2] + arm.eyes - target[2])
        for _ in range(3):  # what it runs into on the way is hard to know without trying
            start, end = lands(yaw, pitch, power)
            off = math.dist(end, target)
            if off <= reach and (best is None or off < best[0]) and good(end) and safe(pitch, power):
                best = off, Throw(yaw, pitch, power, end)
            came = (end[0] - start[0]) * -math.sin(yaw) + (end[1] - start[1]) * math.cos(yaw)
            if off < 0.35 * reach or came < 1.0:
                break
            power = max(0.05, min(arm.longest, power * (far / came) ** 0.8))
        if best is not None and best[0] < 0.35 * reach:
            break
    return best[1] if best is not None else None


def _power(arm: Arm, far: float, pitch: float, drop: float) -> float:
    """Return how long to hold a grenade back so that it flies and rolls ``far`` before it goes off, over open ground."""
    low, high = 0.05, arm.longest
    for _ in range(12):
        power = 0.5 * (low + high)
        speed = arm.fastest * power / arm.longest
        across, up = speed * math.cos(pitch), speed * math.sin(pitch) + arm.lob
        airtime = min(arm.fuse, (up + math.sqrt(max(0.0, up * up + 2.0 * arm.gravity * max(0.0, drop)))) / arm.gravity)
        if across * (airtime + ROLLING * (arm.fuse - airtime)) < far:
            low = power
        else:
            high = power
    return power
