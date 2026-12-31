"""Rounds in which one team attacks and the other defends."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, TYPE_CHECKING

from game.constants import TEAM_BLUE, TEAM_RED

from .capture_point import CapturePointMode

if TYPE_CHECKING:  # pragma: no cover - typing only
    from game.ecs.views import FlagView, PlayerView

ATTACKERS, DEFENDERS = TEAM_RED, TEAM_BLUE


class AssaultMode(CapturePointMode):
    """The attackers have a flag beside their base, and hold it on either capture point to win a round.

    They also win if no defender is left. If they have not made it when time
    runs out, or none of them is left, the defenders win. The defenders cannot
    touch the flag. It stays where it is dropped, for another attacker to pick
    up. Nobody changes sides during a match.

    Defenders may set off ``head_start_seconds`` before the others. With a longer
    one, those who had learned to defend used it to wait at the attackers' door.
    """

    wins_ties = DEFENDERS

    def __init__(self, server, cfg: Dict[str, Any]) -> None:
        super().__init__(server, cfg)
        self.head_start_seconds = float(self._rules().get("head_start_seconds", 0.0))

    def _rules(self) -> Dict[str, Any]:
        return {**super()._rules(), **self.server.cfg.get("server", {}).get("assault", {})}

    def handle_flag_touch(self, player: "PlayerView", team_flag: int, flag: "FlagView") -> bool:
        return player.team != ATTACKERS or super().handle_flag_touch(player, team_flag, flag)

    def frozen(self, pid: Optional[int] = None) -> bool:
        player = self.server.gs.players.get(pid) if pid is not None else None
        if player is not None and player.team == DEFENDERS and time.time() >= self.ends_at - self.head_start_seconds:
            return False
        return super().frozen()

    def flag_return_seconds(self) -> float:
        return math.inf

    def snapshot(self, now_t: float) -> Dict[str, Any]:
        return {**super().snapshot(now_t), "attackers": ATTACKERS}
