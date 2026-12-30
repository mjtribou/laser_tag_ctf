"""Keeps a record of what fighters chose to look at in a match, and what came of it.

What counts is winning the round, as for commanders. A little is for a robot's
own doing, which it notices sooner: hits given and taken, and who sees whom
first. What one team gets for that the other loses, so there is nothing to gain
from fighting for its own sake.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from game.fighter import Scene

from .fighter_net import SIZES
from .rewards import standing, won

HIT = 0.05  # when winning a round is worth 1
FIRST = 0.03  # for having an enemy in view who has not noticed
AFRESH = 3.0  # seconds without seeing someone before it counts again
FADES = 25.0  # seconds; what comes later is hardly put down to a choice
SMOOTH = 0.95
KEEP = 220  # choices to send home from a team's match: there are far more than it takes


@dataclass
class _Life:
    """One robot in one round."""

    team: int
    rows: List[Tuple[Any, ...]] = field(default_factory=list)  # scene, look, pace, moving, likely, value
    times: List[float] = field(default_factory=list)
    stood: List[float] = field(default_factory=list)
    ended: float = 0.0


class Record:
    def __init__(self, match: Any, teams: Iterable[int]) -> None:
        self._match, self._server = match, match.server
        self._lives: Dict[Tuple[int, int], _Life] = {}
        self._own: Dict[int, float] = {}  # by robot, what it has done itself
        self._saw: Dict[Tuple[int, int], float] = {}
        self._next = 0.0
        self._round, self._before = self._server.game_mode.round, {t: won(match, t) for t in (0, 1)}
        for team in teams:
            self._server.fighters[team].note = self._chosen
        server, feel, death = self._server, self._server._feel_hit, self._server._handle_player_death

        def feel_hit(victim: int, attacker: Any) -> None:
            self._hit(victim, attacker)
            feel(victim, attacker)

        def out(victim: int, attacker: Any = None, *rest: Any, **more: Any) -> None:
            if victim in server.gs.players:
                self._hit(victim, attacker)
            death(victim, attacker, *rest, **more)

        server._feel_hit, server._handle_player_death = feel_hit, out

    def _hit(self, victim: int, attacker: Any) -> None:
        players = self._server.gs.players
        if attacker in players and players[attacker].team != players[victim].team:
            self._give(attacker, victim, HIT)

    def _give(self, winner: int, loser: int, much: float) -> None:
        self._own[winner] = self._own.get(winner, 0.0) + much
        self._own[loser] = self._own.get(loser, 0.0) - much

    def _chosen(self, pid: int, *row: Any) -> None:
        mode, player = self._server.game_mode, self._server.gs.players[pid]
        if mode.phase != "live":
            return
        life = self._lives.setdefault((pid, mode.round), _Life(player.team))
        life.rows.append(row)
        life.times.append(self._match.elapsed)
        life.stood.append(standing(self._match, player.team) + self._own.get(pid, 0.0))

    def look(self) -> None:
        """Keep up with the match. To be called every tick."""
        now, mode = self._match.elapsed, self._server.game_mode
        if mode.round != self._round or mode.phase in ("over", "complete"):
            self._end_round()
        if now < self._next:
            return
        self._next = now + 0.1
        brains = self._server.bot_brains
        for pid, brain in brains.items():
            for enemy in brain.last_visible:
                if now - self._saw.get((pid, enemy.pid), -99.0) > AFRESH and enemy.pid in brains and now - self._saw.get((enemy.pid, pid), -99.0) > AFRESH \
                        and not any(p.pid == pid for p in brains[enemy.pid].last_visible):
                    self._give(pid, enemy.pid, FIRST)
                self._saw[pid, enemy.pid] = now

    def _end_round(self) -> None:
        """Settle what a round was worth to everyone who played it, those who were out as well."""
        for (pid, number), life in self._lives.items():
            if life.ended == 0.0:
                life.stood.append(won(self._match, life.team) + self._own.get(pid, 0.0))
                life.ended = max(self._match.elapsed, 1e-3)
        self._round = self._server.game_mode.round

    def pack(self, team: int, dice: np.random.Generator) -> Dict[str, np.ndarray]:
        """Return some of a team's choices, with how much better than expected each turned out."""
        self._end_round()
        found: List[Tuple[Any, ...]] = []
        for life in self._lives.values():
            if life.team != team:
                continue
            values, running = [row[5] for row in life.rows], 0.0
            for i in reversed(range(len(life.rows))):
                last = i + 1 == len(life.rows)
                fade = 0.0 if last else math.exp((life.times[i] - life.times[i + 1]) / FADES)
                running = life.stood[i + 1] - life.stood[i] + (0.0 if last else fade * values[i + 1]) - values[i] + fade * SMOOTH * running
                found.append((*life.rows[i], running, running + values[i]))
        pick = dice.permutation(len(found))[:KEEP]
        return arrays([found[i] for i in pick])


def arrays(rows: List[Tuple[Any, ...]]) -> Dict[str, np.ndarray]:
    def padded(name: str) -> np.ndarray:
        i = Scene._fields.index(name)
        out = np.zeros((len(rows), SIZES[name], rows[0][0][i].shape[1]), np.float16)
        for k, row in enumerate(rows):
            out[k, :len(row[0][i])] = row[0][i][:SIZES[name]]
        return out

    if not rows:
        return {}
    return {
        "me": np.stack([r[0].me for r in rows]).astype(np.float16), **{name: padded(name) for name in SIZES},
        "look": np.array([r[1] for r in rows], np.int8), "pace": np.array([r[2] for r in rows], np.int8), "moving": np.array([r[3] for r in rows], np.int8),
        **{name: np.array([r[i] for r in rows], np.float32) for i, name in ((4, "likely"), (6, "gain"), (7, "returns"))},
    }
