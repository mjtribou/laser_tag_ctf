"""Launch pads and portals: the moving parts of an arena."""
from __future__ import annotations

import math
from typing import Any, Dict, Set, Tuple

from game.constants import PAD_RADIUS, PORTAL_RADIUS

PORTAL_CLEAR = 1.5  # metres to move away before a portal works again
FLOOR_REACH = 0.5  # how far a player's feet may be from a pad or portal's floor


class ArenaFeatures:
    """Applies the map's launch pads and portals to players after each physics step."""

    def __init__(self, server: Any) -> None:
        self._server = server
        self._pads = tuple(server.mapdata.pads)
        self._ends: Tuple[Tuple[Any, Any], ...] = tuple(
            pair for portal in server.mapdata.portals for pair in ((portal.a, portal.b), (portal.b, portal.a))
        )
        self._half_height = 0.5 * float(server.cfg["gameplay"]["player_height"])
        self._arrived: Set[int] = set()  # must move away from a portal before it works again

    def _on(self, player: Any, spot: Tuple[float, float, float], radius: float) -> bool:
        return (
            math.hypot(player.x - spot[0], player.y - spot[1]) <= radius
            and abs(player.z - self._half_height - spot[2]) <= FLOOR_REACH
        )

    def update(self) -> None:
        if not self._pads and not self._ends:
            return
        players: Dict[int, Any] = self._server.gs.players
        self._arrived &= players.keys()
        for pid, player in players.items():
            if player.alive:
                if player.on_ground:
                    self._try_pads(player)
                self._try_portals(pid, player)

    def _try_pads(self, player: Any) -> None:
        for pad in self._pads:
            if self._on(player, pad.pos, PAD_RADIUS):
                player.vz, player.on_ground = pad.speed, False
                self._server.add_effect("launch", pad.pos)
                return

    def _try_portals(self, pid: int, player: Any) -> None:
        arrived = pid in self._arrived
        for here, there in self._ends:
            # Someone running out of a portal must get well clear before it takes them back.
            if not self._on(player, here, PORTAL_CLEAR if arrived else PORTAL_RADIUS):
                continue
            if not arrived:
                self._arrived.add(pid)
                self._server.move_player(pid, there[0], there[1], there[2] + self._half_height + 0.05)
                self._server.add_effect("portal", here)
                self._server.add_effect("portal", there)
            return
        self._arrived.discard(pid)
