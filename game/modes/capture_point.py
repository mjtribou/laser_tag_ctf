"""Rounds without respawns: bring a flag to a capture point, and hold it there."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Set, Tuple, TYPE_CHECKING

from game.bot_ai import forget_all_enemies, report_carrier
from game.constants import CAPTURE_POINT_RADIUS, TEAM_BLUE, TEAM_NEUTRAL, TEAM_RED

from .base import GameMode

if TYPE_CHECKING:  # pragma: no cover - typing only
    from game.ecs.views import FlagView, PlayerView

TEAMS = (TEAM_RED, TEAM_BLUE)


class CapturePointMode(GameMode):
    """There are two flags and two capture points. Either team can take either flag to either point, but one at a time.

    A round is won by staying on the capture point with the flag for a few
    seconds, or by being the only team left. It is a draw if time runs out, or
    if the last of both teams go at the same moment. ``team_captures`` counts
    rounds won.
    """

    uses_commanders = True
    wins_ties: Optional[int] = None  # who wins a round that nobody has won

    def __init__(self, server, cfg: Dict[str, Any]) -> None:
        super().__init__(server, cfg)
        rounds = self._rules()
        self.to_win = int(rounds.get("to_win", 5))
        self.hold_seconds = float(rounds.get("hold_seconds", 5.0))
        self.round_seconds = float(rounds.get("round_seconds", 100.0))
        self.ready_seconds = float(rounds.get("ready_seconds", 3.0))
        self.after_seconds = float(rounds.get("after_seconds", 4.0))
        self.round = 0
        self.phase = "ready"  # then live, over, and at the end of a match complete
        self.ends_at = 0.0  # of this phase
        self.result: Optional[Dict[str, Any]] = None  # of the last round: team, None for a draw, and why
        self.taken: Optional[int] = None  # the point that decided the last round, if one did
        self.holder: Optional[int] = None  # who is capturing
        self.held = 0.0  # seconds so far
        self.at: Optional[int] = None  # which capture point that is, from 0
        self.blasters_fixed = False  # for rounds that begin in the middle of things, see training.drills
        self._playing: Set[int] = set()  # teams that had anyone when the round went live

    def _rules(self) -> Dict[str, Any]:
        return self.server.cfg.get("server", {}).get("rounds", {})

    # ---------- Rounds ----------
    def setup(self) -> None:
        self.server.cfg["server"]["captures_to_win"] = self.to_win
        self._get_ready()

    def reset_match(self) -> None:
        super().reset_match()
        self.round, self.result, self.taken = 0, None, None
        self._get_ready()

    def _get_ready(self) -> None:
        """Put everyone back at their base, where they wait for the start."""
        self.round += 1
        self.phase, self.ends_at = "ready", time.time() + self.ready_seconds
        self.holder, self.held, self.at = None, 0.0, None
        self.server.clear_grenades()
        for flag in self.server.gs.flags.values():
            flag.carried_by, flag.at_base, flag.dropped_at_time = None, True, 0.0
            flag.x, flag.y, flag.z = self.server._flag_home_pos(flag)
        for pid in list(self.server.gs.players):
            self.respawn_player(pid)
        forget_all_enemies()
        if self.server.hearing is not None:
            self.server.hearing.forget()
        if self.server.commander_desk is not None:
            self.server.commander_desk.new_round()

    def hold(self, now_t: float) -> None:
        """Keep the countdown to the round from starting yet."""
        self.ends_at = now_t + self.ready_seconds

    def begin_again(self, longer: float = 0.0) -> None:
        """Get ready for the same round once more, for some seconds longer than usual."""
        self.round -= 1
        self._get_ready()
        self.ends_at += longer

    def pre_tick(self, now_t: float) -> None:
        if self.server.match_over or now_t < self.ends_at:
            return
        if self.phase == "over":
            self._get_ready()
        elif self.phase == "ready":
            self.phase, self.ends_at = "live", now_t + self.round_seconds
            self._playing = self._teams_left()
            self._tell("round_start", round=self.round)

    def _teams_left(self) -> Set[int]:
        return {p.team for p in self.server.gs.players.values() if p.alive}

    def check_objectives(self) -> None:
        if self.phase != "live" or self.server.match_over:
            return
        left = self._teams_left()
        if self.held >= self.hold_seconds:
            carrier = self.server.gs.players[self.holder]
            carrier.captures += 1
            self._end(carrier.team, "capture")
        elif len(self._playing) == 2 and len(left) < 2:
            self._end(next(iter(left), self.wins_ties), "elimination")
        elif time.time() >= self.ends_at:
            self._end(self.wins_ties, "time")

    def _end(self, team: Optional[int], why: str) -> None:
        self.result = {"team": team, "why": why}
        self.taken = self.at if why == "capture" else None
        self.phase, self.ends_at = "over", time.time() + self.after_seconds
        self._tell("round_draw" if team is None else "round_win", team=team, why=why, round=self.round)
        if team is None:
            return
        self.server.team_captures[team] += 1
        if self.server.team_captures[team] >= self.to_win:
            self.server.match_over, self.server.winner, self.phase = True, team, "complete"

    # ---------- The capture point ----------
    def after_flag_interactions(self, dt: float) -> None:
        carrier = next((self.server.gs.players.get(f.carried_by) for f in self.server.gs.flags.values() if f.carried_by is not None), None)
        at = None
        if carrier is not None and carrier.alive and self.phase == "live":
            points = self.server.mapdata.capture_points
            at = next((i for i, p in enumerate(points) if self.server.within_reach(carrier, p, CAPTURE_POINT_RADIUS)), None)
        if at is None:
            self.holder, self.held, self.at = None, 0.0, None
            return
        if (carrier.pid, at) != (self.holder, self.at):
            self.holder, self.held, self.at = carrier.pid, 0.0, at
            self._tell("capturing", actor=carrier.pid, actor_name=carrier.name, point=at)
        self.held += dt
        report_carrier(TEAM_BLUE if carrier.team == TEAM_RED else TEAM_RED, carrier, time.time())  # everyone is told

    def handle_flag_touch(self, player: "PlayerView", team_flag: int, flag: "FlagView") -> bool:
        # Only one can be carried at a time. The others are locked until its carrier is out.
        return self.phase != "live" or any(f.carried_by is not None for f in self.server.gs.flags.values())

    # ---------- Players ----------
    def may_shoot(self) -> bool:
        return self.phase != "ready"

    def frozen(self, pid: Optional[int] = None) -> bool:
        return self.phase == "ready" or pid is not None and self.server.show is not None and self.server.show.holds(pid)

    def may_change_blaster(self, pid: int) -> bool:
        return self.phase == "ready" and not self.blasters_fixed

    def respawns_locked(self) -> bool:
        return True

    def bots_may_change(self) -> bool:
        return self.phase == "ready"  # or a round could be decided by who joins or leaves

    def add_player(self, name: str, is_bot: bool = False, team: Optional[int] = None) -> int:
        """Anyone who joins during a round watches until the next."""
        pid = super().add_player(name, is_bot, team)
        if self.phase != "ready":
            self.server.sit_out(pid)
        return pid

    def capture_under_way(self) -> Optional[Tuple[int, int, float]]:
        if self.holder is None:
            return None
        return self.server.gs.players[self.holder].team, self.at, max(0.0, self.hold_seconds - self.held)

    # ---------- What clients are told ----------
    def snapshot(self, now_t: float) -> Dict[str, Any]:
        players = self.server.gs.players
        return {
            "enabled": True,
            "round": self.round,
            "phase": self.phase,
            "seconds": max(0.0, self.ends_at - now_t) if self.phase != "complete" else 0.0,
            "capture": None if self.holder is None else {
                "team": players[self.holder].team, "seconds": max(0.0, self.hold_seconds - self.held), "of": self.hold_seconds, "point": self.at,
            },
            "alive": {team: sum(p.alive for p in players.values() if p.team == team) for team in TEAMS},
            "to_win": self.to_win,
            "wins": {team: self.server.team_captures[team] for team in TEAMS},
            "result": self.result if self.phase in ("over", "complete") else None,
        }

    def _tell(self, event: str, **more: Any) -> None:
        self.server.messagefeed.append({"t": time.time(), "event": event, **more})
