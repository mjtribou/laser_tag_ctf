"""Where a grenade goes, and how to throw one so that it ends up in the right place.

The game moves gadgets with this as well, so they land where whoever threw them
worked out that they would.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Collection, List, Mapping, NamedTuple, Optional, Set, Tuple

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


class Ball:
    """A gadget on its way, in the game and in the minds of those who throw it. Only the blocks of the arena stop it: it goes through players.

    It does not bounce, but slides and then rolls on. Whatever it runs into takes
    some of its speed along the surface, too. Steps are always as long, so that
    it ends up in the same place however often the game looks at it.
    """

    __slots__ = ("solid", "cube", "gravity", "at", "speed", "_rolls_at")

    def __init__(self, solid: Collection[Cell], cube: float, start: Point, speed: Point, gravity: float = 9.81) -> None:
        self.solid, self.cube, self.gravity, self.at, self.speed = solid, cube, gravity, start, speed
        self._rolls_at = math.inf  # the speed at which it stops sliding

    def go(self, steps: int, path: Optional[List[Point]] = None) -> Point:
        """Go on for some steps, and return where it is then. ``path`` gets all the places on the way."""
        solid, cube, gravity, floor = self.solid, self.cube, self.gravity, math.floor

        def inside(x: float, y: float, z: float) -> bool:
            return z < 0.0 or (floor(x / cube), floor(y / cube), floor(z / cube)) in solid

        def rubbed(along: float, against: float) -> float:
            """Return the share of its speed ``along`` a surface that is left after hitting it."""
            return max(ROLLING, 1.0 - SLIDING * abs(against) / along) if along > 1e-6 else 1.0

        (x, y, z), (vx, vy, vz), rolls_at = self.at, self.speed, self._rolls_at
        for _ in range(steps):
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
                nz = max(0.0, floor((nz - RADIUS) / cube + 1.0) * cube) + RADIUS
            x, y, z = nx, ny, nz
            if path is not None:
                path.append((x, y, z))
        self.at, self.speed, self._rolls_at = (x, y, z), (vx, vy, vz), rolls_at
        return self.at


def steps_in(seconds: float) -> int:
    return int(round(seconds / STEP))


def flight(solid: Collection[Cell], cube: float, start: Point, speed: Point, seconds: float, gravity: float = 9.81) -> List[Point]:
    """Follow a gadget through the blocks. Returns where it is after each step."""
    path = [start]
    Ball(solid, cube, start, speed, gravity).go(steps_in(seconds), path)
    return path


def has_room(solid: Collection[Cell], cube: float, at: Point) -> bool:
    """Return whether a gadget fits somewhere, and is not stuck in a wall."""
    x, y, z = at
    return z >= RADIUS and not any((math.floor((x + dx) / cube), math.floor((y + dy) / cube), math.floor((z + dz) / cube)) in solid
                                   for dx, dy, dz in ((0.0, 0.0, 0.0), (RADIUS, 0.0, 0.0), (-RADIUS, 0.0, 0.0), (0.0, RADIUS, 0.0), (0.0, -RADIUS, 0.0), (0.0, 0.0, RADIUS), (0.0, 0.0, -RADIUS)))


def out_of_hand(solid: Collection[Cell], cube: float, eye: Point, start: Point) -> Point:
    """Return where a gadget starts: in front of the thrower, or as far that way as there is room before a wall."""
    for share in (1.0, 0.75, 0.5, 0.25):
        at = tuple(a + (b - a) * share for a, b in zip(eye, start))
        if has_room(solid, cube, at):
            return at
    return eye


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
    if far <= 0.0 or not has_room(solid, cube, arm.leaves(at, yaw, 0.0, 0.0)[0]):  # or there is a wall right in front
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
