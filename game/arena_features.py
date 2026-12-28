"""Launch pads and portals: the moving parts of an arena.

Like player_movement.py this needs no game engine, so that clients can predict it.
"""
from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple

from game.constants import PAD_RADIUS, PORTAL_RADIUS
from game.player_movement import Motion, Place

PORTAL_CLEAR = 1.5  # metres to move away before a portal works again
FLOOR_REACH = 0.5  # how far a player's feet may be from a pad or portal's floor

Effect = Tuple[str, Sequence[float]]


class ArenaFeatures:
    def __init__(self, mapdata: Any, player_height: float) -> None:
        self._pads = tuple(mapdata.pads)
        self._ends = tuple(pair for p in mapdata.portals for pair in ((p.a, p.b), (p.b, p.a)))
        self._half_height = 0.5 * player_height

    def _on(self, at: Place, spot: Sequence[float], radius: float) -> bool:
        return (
            math.hypot(at.x - spot[0], at.y - spot[1]) <= radius
            and abs(at.z - self._half_height - spot[2]) <= FLOOR_REACH
        )

    def apply(self, at: Place, motion: Motion) -> List[Effect]:
        """Launch or warp a player who has just moved. Returns what to show for it."""
        effects: List[Effect] = []
        if motion.on_ground:
            for pad in self._pads:
                if self._on(at, pad.pos, PAD_RADIUS):
                    motion.vz, motion.on_ground = pad.speed, False
                    effects.append(("launch", pad.pos))
                    break
        # Someone running out of a portal must get well clear before it takes them back.
        radius = PORTAL_CLEAR if motion.warped else PORTAL_RADIUS
        for here, there in self._ends:
            if self._on(at, here, radius):
                if not motion.warped:
                    motion.warped = True
                    at.x, at.y, at.z = there[0], there[1], there[2] + self._half_height + 0.05
                    effects += [("portal", here), ("portal", there)]
                return effects
        motion.warped = False
        return effects
