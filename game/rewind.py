"""Where players were on a shooter's screen when they fired.

A client shows other players a little in the past, blended between two of the
server's updates, and its shot then takes time to arrive. Checking a shot
against where players are by then would make people aim ahead of anyone moving,
so the server looks up what the shooter was seeing instead.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, Mapping, Optional, Tuple

TELEPORT_DISTANCE = 3.0  # metres between two updates

Point = Tuple[float, float, float]


def teleported(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    """Return True if a player moved too far between two updates to have run or fallen."""
    return math.dist([before[k] for k in "xyz"], [after[k] for k in "xyz"]) > TELEPORT_DISTANCE


def shown_between(
    before: Mapping[int, Mapping[str, Any]], after: Mapping[int, Mapping[str, Any]], share: float
) -> Dict[int, Point]:
    """Return where living players appear ``share`` of the way from one update to the next."""
    shown: Dict[int, Point] = {}
    for pid in before.keys() | after.keys():
        a, b = before.get(pid), after.get(pid)
        a, b = a or b, b or a
        if not a["alive"] or not b["alive"]:
            continue
        if teleported(a, b):
            a = b
        shown[pid] = tuple((1.0 - share) * a[k] + share * b[k] for k in "xyz")
    return shown


class SentUpdates:
    """The players in the last few updates, as they were sent to clients."""

    # Longest look back, in seconds. A shot can still catch someone who has
    # reached cover on their own screen, so this limits how late that can be.
    LIMIT = 0.5

    def __init__(self) -> None:
        self._updates: Deque[Tuple[float, Dict[int, Mapping[str, Any]]]] = deque()

    def add(self, time: float, players: Iterable[Mapping[str, Any]]) -> None:
        self._updates.append((time, {p["pid"]: p for p in players}))
        # Keep one from before the limit, to blend from.
        while len(self._updates) > 2 and self._updates[1][0] < time - self.LIMIT:
            self._updates.popleft()

    def shown_at(self, time: float, now: float) -> Optional[Dict[int, Point]]:
        """Return where living players appeared at ``time``, or None if they were as they are now.

        This has to match how client.py blends between updates.
        """
        time = max(time, now - self.LIMIT)
        if not self._updates or time > self._updates[-1][0]:
            return None
        before = after = self._updates[0]
        for update in self._updates:
            after = update
            if update[0] > time:
                break
            before = update
        share = (time - before[0]) / (after[0] - before[0]) if after[0] > before[0] else 0.0
        share = max(0.0, min(1.0, share))

        return shown_between(before[1], after[1], share)
