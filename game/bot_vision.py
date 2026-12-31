"""What a bot can see: robots in its field of view, with some part of the body in the open.

Sight and shots start at the same place and use the same rules for walls, so
whatever a bot sees it can also hit, and the other way round.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Hashable, List, Mapping, Optional, Sequence, Set, Tuple

from game.constants import PLAYER_HEIGHT, PLAYER_RADIUS
from game.shooting import EYE_HEIGHT, distance_to_wall

Point = Tuple[float, float, float]
Clear = Callable[[Point, Point], bool]  # whether nothing is between two points

OUTLOOK_REACH = 40.0  # metres
LOOKOUT_NEAR, LOOKOUT_BEST, LOOKOUT_FAR = 8.0, 20.0, 40.0  # metres from the flag
LOOKOUTS_APART = 6.0


def eye_of(player: Any) -> Point:
    return (player.x, player.y, player.z + EYE_HEIGHT * PLAYER_HEIGHT)


def open_between(solid: Set[Tuple[int, int, int]], cube: float, a: Point, b: Point) -> bool:
    """Return True if no block is between two points."""
    length = math.dist(a, b)
    if length < 1e-6:
        return True
    direction = ((b[0] - a[0]) / length, (b[1] - a[1]) / length, (b[2] - a[2]) / length)
    return distance_to_wall(solid, cube, a, direction, length) is None


def body_points(eye: Point, target: Any) -> Tuple[Point, ...]:
    """Return places to look for on a robot's capsule: middle, head, sides and base."""
    x, y, z = target.x, target.y, target.z
    dx, dy = x - eye[0], y - eye[1]
    away = math.hypot(dx, dy) or 1.0
    side = 0.75 * PLAYER_RADIUS
    sx, sy = -dy / away * side, dx / away * side
    up = 0.5 * PLAYER_HEIGHT - 0.5 * PLAYER_RADIUS
    return (x, y, z), (x, y, z + up), (x + sx, y + sy, z), (x - sx, y - sy, z), (x, y, z - up)


def in_view(eye: Point, yaw: float, pitch: float, point: Point, fov: Tuple[float, float]) -> bool:
    """Return True if a point is within the field of view, given as width and height in radians."""
    dx, dy = point[0] - eye[0], point[1] - eye[1]
    turn = math.atan2(-dx, dy) - yaw
    turn = (turn + math.pi) % (2.0 * math.pi) - math.pi
    return abs(turn) <= 0.5 * fov[0] and abs(math.atan2(point[2] - eye[2], math.hypot(dx, dy)) - pitch) <= 0.5 * fov[1]


def _far_outside(eye: Point, yaw: float, target: Any, width: float) -> bool:
    """Return True if a robot is so far to the side that no part of it can be in view."""
    dx, dy = target.x - eye[0], target.y - eye[1]
    away = math.hypot(dx, dy)
    if away < PLAYER_RADIUS:
        return False
    turn = (math.atan2(-dx, dy) - yaw + math.pi) % (2.0 * math.pi) - math.pi
    return abs(turn) > 0.5 * width + 1.6 * PLAYER_RADIUS / away  # more than half its width, seen from there


def visible_part(me: Any, target: Any, clear: Clear, fov: Optional[Tuple[float, float]] = None) -> Optional[Point]:
    """Return a part of ``target`` that ``me`` can see, or None.

    The middle comes first, as it is the best thing to shoot at. Without
    ``fov``, returns what could be seen by turning round.
    """
    eye = eye_of(me)
    if fov is not None and _far_outside(eye, me.yaw_rad, target, fov[0]):
        return None
    for point in body_points(eye, target):
        if (fov is None or in_view(eye, me.yaw_rad, me.pitch_rad, point, fov)) and clear(eye, point):
            return point
    return None


def best_outlook(eye: Point, toward: Sequence[float], clear: Clear) -> Point:
    """Return a spot worth watching from ``eye``: far into the open, and roughly ``toward`` the enemy."""
    ahead = math.atan2(toward[1] - eye[1], toward[0] - eye[0])
    best, best_score = (toward[0], toward[1], eye[2]), -1.0
    for turn in range(-4, 5):
        angle = ahead + math.radians(22.5 * turn)
        reach = 0.0
        while reach < OUTLOOK_REACH:
            point = (eye[0] + math.cos(angle) * (reach + 4.0), eye[1] + math.sin(angle) * (reach + 4.0), eye[2])
            if not clear(eye, point):
                break
            reach += 4.0
        score = reach * (0.6 + 0.4 * math.cos(angle - ahead))
        if score > best_score:
            best_score = score
            best = (eye[0] + math.cos(angle) * OUTLOOK_REACH, eye[1] + math.sin(angle) * OUTLOOK_REACH, eye[2])
    return best


def lookout_spots(
    spots: Mapping[Hashable, Point], flag: Point, home: Point, away: Point, clear: Clear, count: int = 4, mirrored: bool = False,
) -> List[Hashable]:
    """Choose places on our side of the flag from which most of its surroundings can be seen.

    ``spots`` are positions at floor height. The best comes first, and they are kept apart.
    """
    around = [(flag[0] + dx, flag[1] + dy, flag[2] + 1.0) for dx in (-4, 0, 4) for dy in (-4, 0, 4)]
    side = 1.0 if mirrored or home[0] < away[0] else -1.0  # so that both teams choose matching places, also if one half is the mirror image of the other
    ranked = []
    for name, spot in spots.items():
        far = math.dist(spot[:2], flag[:2])
        if not LOOKOUT_NEAR <= far <= LOOKOUT_FAR or math.dist(spot, home) >= math.dist(spot, away):
            continue
        eye = (spot[0], spot[1], spot[2] + (0.5 + EYE_HEIGHT) * PLAYER_HEIGHT)
        views = sum(clear(eye, point) for point in around)
        if views:
            # How far it is from home settles ties alike for both teams, also in arenas that are mirror images.
            ranked.append((-views, round(abs(far - LOOKOUT_BEST)), round(math.dist(spot, home), 1), round(side * spot[1], 1), name))
    chosen: List[Hashable] = []
    for *_, name in sorted(ranked, key=lambda r: r[:4]):
        if len(chosen) < count and all(math.dist(spots[name], spots[c]) >= LOOKOUTS_APART for c in chosen):
            chosen.append(name)
    return chosen
