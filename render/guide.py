"""Where the commander's hints point to, and how the marker for that gets on the screen.

The Android app has the same in Hint.kt.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Optional, Tuple

NEAR, LEAVE = 3.0, 4.0  # metres from a place at which you are there, and a little more, or it would flicker
ABOVE_FLOOR = 1.5
JUMPS = 0.25  # seconds that the server may change its mind without it showing

Point = Tuple[float, float, float]


class Spot(NamedTuple):
    """A place on the screen, in halves of its height from the middle. ``angle`` is which way an arrow there points, clockwise from up, or None if the place is in sight."""
    x: float
    y: float
    angle: Optional[float]


def _place(value: Any) -> Optional[Point]:
    try:
        x, y, z = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    return (x, y, z) if all(map(math.isfinite, (x, y, z))) else None


class Guide:
    """Follows the hints as they come, and has the marker where to go, or on what to watch once you are there."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.hint: Optional[Mapping[str, Any]] = None
        self.at: Optional[Point] = None  # where the marker is
        self.watching, self.distance, self.since = False, 0.0, -math.inf
        self._due: Optional[float] = None

    def hear(self, hint: Optional[Mapping[str, Any]], now: float) -> None:
        """Take the newest hint. Call it once for every update from the server."""
        if not isinstance(hint, Mapping) or not hint.get("text"):
            self.forget()
            return
        fresh = self.hint is None or self.hint.get("n") != hint.get("n")
        if fresh:
            self.at, self.watching, self.since = None, False, now
        self.hint, then = hint, self._due
        seconds = hint.get("secs")
        self._due = None if seconds is None else now + float(seconds)
        if not fresh and None not in (then, self._due) and abs(self._due - then) < JUMPS:
            self._due = then

    def soon(self, now: float) -> Optional[int]:
        """Return how many seconds there are to get there, or None if that does not matter."""
        return None if self._due is None else max(0, math.ceil(self._due - now))

    def update(self, dt: float, feet: Point) -> None:
        """Move the marker, for someone who stands there."""
        place = _place((self.hint or {}).get("at"))
        if place is None:
            self.at = None
            return
        look = _place(self.hint.get("look"))
        self.distance = math.dist(place, feet)
        watch = look is not None and self.distance < (LEAVE if self.watching else NEAR)
        goal = look if watch else (place[0], place[1], place[2] + ABOVE_FLOOR)
        if self.at is None or watch != self.watching:
            self.at = goal
        else:
            share = 1.0 - math.exp(-12.0 * dt)
            self.at = tuple(a + (b - a) * share for a, b in zip(self.at, goal))
        self.watching = watch

    @property
    def clear(self) -> float:
        """How well the marker can be seen, from 0 to 1. It goes away when you are there."""
        return 1.0 if self.watching else max(0.0, min(1.0, (self.distance - 1.5) / (NEAR - 1.5)))


def on_screen(right: float, ahead: float, up: float, tan_half: float, aspect: float, side: float = 1.0) -> Spot:
    """Return where to show what is so far to the right, ahead and up of the camera. ``tan_half`` belongs to half the height of what it sees.

    What is out of sight gets an arrow, on an oval that leaves the edges of the screen to everything else there.
    Right behind you, that is on the ``side`` where it was: 1 for the right, or -1.
    """
    if ahead > 0.05:
        x, y = right / (ahead * tan_half), up / (ahead * tan_half)
        if abs(x) < aspect - 0.1 and abs(y) < 0.9:
            return Spot(x, y, None)
        dx, dy = right, up
    else:
        flat = math.hypot(right, ahead)
        dx = (math.copysign(1.0, right) if abs(right) > 0.1 * flat else side) * max(flat, 0.01)
        dy = up
    a, b = aspect - 0.6, 0.48
    far = 1.0 / max(1e-9, math.hypot(dx / a, dy / b))
    return Spot(dx * far, dy * far, math.degrees(math.atan2(dx, dy)))
