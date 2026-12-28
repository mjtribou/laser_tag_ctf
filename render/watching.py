"""Watching teammates while you are out of a round."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Set, Tuple

from game.shooting import distance_to_wall

BEHIND, ABOVE = 4.0, 1.0  # metres from the player watched
SOON = 1.2  # seconds to see what happened to you first

Point = Tuple[float, float, float]


class Watching:
    def __init__(self) -> None:
        self.pid: Optional[int] = None  # who is being watched
        self._out_since: Optional[float] = None
        self._pressed = False

    def update(self, now: float, me: Dict[str, Any], players: Iterable[Dict[str, Any]], pressed: bool) -> Optional[int]:
        """Return the player to watch, if any. A new press moves on to the next one."""
        clicked, self._pressed = pressed and not self._pressed, pressed
        if me.get("alive", True):
            self.pid = self._out_since = None
            return None
        if self._out_since is None:
            self._out_since = now
        if now - self._out_since < SOON:
            return None
        mates = sorted(p["pid"] for p in players if p["team"] == me["team"] and p.get("alive") and p["pid"] != me["pid"])
        if not mates:
            self.pid = None
        elif self.pid not in mates or clicked:
            self.pid = next((pid for pid in mates if self.pid is not None and pid > self.pid), mates[0])
        return self.pid


def camera_behind(at: Point, yaw: float, pitch: float, solid: Set[Tuple[int, int, int]], cube: float) -> Point:
    """Return where to look over someone's shoulder from, this side of any wall. Angles are in degrees."""
    x, y, z = at[0], at[1], at[2] + ABOVE
    turn, tilt = math.radians(yaw), math.radians(pitch)
    back = (math.sin(turn) * math.cos(tilt), -math.cos(turn) * math.cos(tilt), -math.sin(tilt))
    wall = distance_to_wall(solid, cube, (x, y, z), back, BEHIND + 0.3)
    away = BEHIND if wall is None else max(0.0, min(BEHIND, wall - 0.3))
    return x + back[0] * away, y + back[1] * away, z + back[2] * away
