"""Plays matches and keeps a record of every decision, in worker processes."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from game.commander.desk import make_commander
from game.commander.features import CLASSIC, SKILL, View
from game.commander.point_features import POINTS
from game.commander.policy import PolicyCommander, command, layout_of, load
from game.commander.spot_features import SpotView
from game.constants import TEAM_BLUE, TEAM_RED

from .drills import Watcher, turn
from .maps import pack_maps
from .match import Match, Result, Setup
from .plan import KINDS
from .rewards import HABITS, habits, standing, styles, won

SIDES = {TEAM_RED: "red", TEAM_BLUE: "blue"}


class Blind(PolicyCommander):
    """Knows how good its team is, but not who is good, to see what knowing that is worth."""

    def look(self, situation) -> View:
        view = super().look(situation)
        view.mates[:, SKILL] = view.mates[:, SKILL].mean(axis=0)
        return view


@dataclass
class Trace:
    """One team's match: what it saw, what it did and what came of it, decision by decision."""

    views: List[View] = field(default_factory=list)
    actions: List[np.ndarray] = field(default_factory=list)
    may_keep: List[np.ndarray] = field(default_factory=list)
    likely: List[np.ndarray] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    times: List[float] = field(default_factory=list)
    rounds: List[int] = field(default_factory=list)  # the round that each was in, if there are rounds
    sent: List[int] = field(default_factory=list)  # new orders to bots that had one already
    starts: int = 0  # if the rounds began from so many moments in turn, see training.drills
    rewards: Optional[np.ndarray] = None  # for winning
    style: Optional[np.ndarray] = None  # for style, kept apart


@dataclass(frozen=True)
class Player:
    """Who plays a side: a scripted commander by name, or a network by its file."""

    name: str
    file: str = ""
    style: str = ""  # in training.rewards
    warmth: float = 1.0
    blind: bool = False  # takes every bot for an average one

    def commander(self, seed: int, rounds: bool = False):
        if not self.file:
            return make_commander(self.name, seed, rounds)
        weights, about = _network(self.file)
        return Blind(self.name, weights, seed, self.warmth, layout=layout_of(about["version"])) if self.blind else command(self.name, weights, about["version"], seed, warmth=self.warmth)


@dataclass(frozen=True)
class Game:
    setup: Setup
    red: Player
    blue: Player
    keep: Tuple[int, ...] = ()  # teams whose decisions to record


@dataclass
class Played:
    game: Game
    result: Result
    habits: Dict[int, Dict[str, float]]
    decisions: Dict[int, int]
    traces: Dict[int, Trace]
    moments: List[Dict[str, Any]] = field(default_factory=list)  # to begin drills from


_LOADED: Dict[str, Any] = {}


def _network(file: str):
    """Load a network once. Files are never changed after they are written."""
    if file not in _LOADED:
        if len(_LOADED) > 60:
            _LOADED.clear()
        _LOADED[file] = load(file)
    return _LOADED[file]


def as_setup(game: Game) -> Setup:
    """Return the match to play, with its commanders ready. The same game always gives the same match."""
    seed, rounds = game.setup.seed, game.setup.arena in KINDS["rounds"].arenas
    return replace(game.setup, red=game.red.commander(2 * seed, rounds), blue=game.blue.commander(2 * seed + 1, rounds))


def play(game: Game) -> Played:
    match = Match(as_setup(game))
    desk = match.server.commander_desk
    kind = "rounds" if match.server.mapdata.capture_points else "classic"
    layout = POINTS if kind == "rounds" else CLASSIC
    players = {TEAM_RED: game.red, TEAM_BLUE: game.blue}
    traces = {team: Trace(starts=len(game.setup.moments)) for team in game.keep}
    stood: Dict[int, List[float]] = {team: [] for team in SIDES}
    settled: Dict[int, List[float]] = {team: [] for team in SIDES}  # only rounds won and lost
    styled: Dict[int, List[Dict[str, float]]] = {team: [] for team in SIDES}
    for team in traces:
        _record(desk.commanders[team], traces[team])

    def note(situation, commander, orders) -> None:
        team = situation.team
        if not any(m.alive or not layout.only_alive for m in situation.bots):
            return
        stood[team].append(standing(match, team))
        settled[team].append(won(match, team))
        styled[team].append(habits(situation, orders))
        trace = traces.get(team)
        if trace is None:
            return
        trace.times.append(match.elapsed)
        trace.rounds.append(situation.round)
        trace.sent.append(sum(m.alive and m.order is not None and orders.get(m.pid, m.order) != m.order for m in situation.bots))
        if not isinstance(commander, PolicyCommander):
            # Learn from a scripted commander what its orders would be as actions, seen both ways.
            mirror = bool((game.setup.seed + team) % 2)
            view, before = layout.see(situation, mirror), {m.pid: m.order for m in situation.bots}
            trace.views.append(view)
            trace.actions.append(np.array([layout.to_action(orders[pid], before[pid], mirror) for pid in view.pids]))
            trace.may_keep.append(np.array([before[pid] is not None for pid in view.pids]))

    desk.watchers.append(note)
    watcher = Watcher(match) if kind == "rounds" and not game.setup.drill else None
    result = match.run(watcher.look if watcher else None)
    for team, trace in traces.items():
        # How a round begins is not the doing of whoever gave the last orders of the one before.
        same = [a == b for a, b in zip(trace.rounds, trace.rounds[1:])]
        after = np.array([s if again else w for s, w, again in zip(stood[team][1:], settled[team][1:], same)] + [standing(match, team)])
        trace.rewards = (after - np.array(stood[team])).astype(np.float32)
        style = styles(kind).get(players[team].style)
        spans = np.diff(np.array(trace.times + [match.elapsed])) / match.setup.seconds
        trace.style = np.array([style.reward(h, span) if style else 0.0 for h, span in zip(styled[team], spans)], np.float32)
    means = {t: {h: round(float(np.mean([s[h] for s in styled[t]])), 3) if styled[t] else 0.0 for h in HABITS} for t in SIDES}
    result.seconds = round(result.seconds, 2)
    return Played(game, result, means, {t: len(stood[t]) for t in SIDES}, traces, watcher.moments if watcher else [])


def _record(commander, trace: Trace) -> None:
    if not isinstance(commander, PolicyCommander):
        return

    def note(view: View, actions: np.ndarray, likely: np.ndarray, value: float) -> None:
        trace.views.append(view)
        trace.actions.append(actions)
        trace.may_keep.append(view.mates[:len(view.pids), 16] > 0.5)
        trace.likely.append(likely)
        trace.values.append(value)

    commander.note = note


def luckier(traces: List[Trace], gamma: float = 0.99) -> List[np.ndarray]:
    """Return for every decision how much better its round was to begin with than the network thought.

    That is known where other rounds began from the same moment. A round's own
    result is left out, or good orders would be put down to a good start. The
    fewer tries there are, and the more they differ, the less they count.
    """
    more: List[Dict[int, float]] = []  # than expected, by round
    for t in traces:
        by_round: Dict[int, List[int]] = {}
        for i, number in enumerate(t.rounds if t.starts and t.values else ()):
            by_round.setdefault(number, []).append(i)
        by_round.pop(max(by_round, default=0), None)  # time ran out in the middle of it
        total = t.rewards + t.style if by_round else ()
        more.append({number: sum(gamma**k * float(total[i]) for k, i in enumerate(them)) - t.values[them[0]] for number, them in by_round.items()})
    groups = [[[more[k][n] for n in more[k] if turn(n, t.starts) == s] for s in range(t.starts)] for k, t in enumerate(traces)]
    several = [g for some in groups for g in some if len(g) > 1]
    out = [np.zeros(len(t.rewards), np.float32) for t in traces]
    if not several:
        return out
    within = sum(float(np.var(g)) * len(g) for g in several) / sum(len(g) - 1 for g in several)
    between = max(0.0, float(np.mean([np.mean(g) ** 2 - within / len(g) for g in several])))
    if between <= 0.0:
        return out
    for better, t, own, some in zip(out, traces, more, groups):
        for i, number in enumerate(t.rounds if t.starts else ()):
            g = some[turn(number, t.starts)]
            others, count = sum(g) - own.get(number, 0.0), len(g) - (number in own)
            better[i] = others / (count + within / between)
    return out


def pack(traces: List[Trace], gamma: float = 0.99, smooth: float = 0.95) -> Dict[str, np.ndarray]:
    """Put traces together for learning, padded to the largest team, with how much better than expected each decision went.

    What happens in one round has nothing to do with the orders of another, except
    that rounds from the same moment tell how good a start it is.
    """
    views = [v for t in traces for v in t.views]
    most = max(len(v.mates) for v in views), max(len(v.enemies) for v in views)

    def padded(rows: List[np.ndarray], size: int, dtype=np.float32) -> np.ndarray:
        out = np.zeros((len(rows), size, *rows[0].shape[1:]), dtype)
        for i, r in enumerate(rows):
            out[i, :len(r)] = r
        return out

    bots = [len(v.pids) for v in views]
    out = {
        "mates": padded([v.mates for v in views], most[0]), "enemies": padded([v.enemies for v in views], most[1]),
        "is_mate": np.arange(most[0]) < np.array([len(v.mates) for v in views])[:, None],
        "is_enemy": np.arange(most[1]) < np.array([len(v.enemies) for v in views])[:, None],
        "is_bot": np.arange(most[0]) < np.array(bots)[:, None],
        "whole": np.stack([v.whole for v in views]),
        "actions": padded([a for t in traces for a in t.actions], most[0], np.int64),
        "may_keep": padded([k for t in traces for k in t.may_keep], most[0], bool),
    }
    gains, returns = [], []
    for t, more in zip(traces, luckier(traces, gamma)):
        reward = t.rewards + t.style
        values = np.array(t.values or np.zeros(len(reward)), np.float32) + more
        rounds = t.rounds or [0] * len(reward)
        last = [i + 1 == len(reward) or rounds[i] != rounds[i + 1] for i in range(len(reward))]
        gain, running = np.zeros(len(reward), np.float32), 0.0
        for i in reversed(range(len(reward))):
            ahead = 0.0 if last[i] else values[i + 1]
            running = 0.0 if last[i] else running
            running = reward[i] + gamma * ahead - values[i] + gamma * smooth * running
            gain[i] = running
        gains.append(gain)
        returns.append(gain + values)
        if not t.values:  # nothing was predicted, so the return is just what followed
            total, back = 0.0, np.zeros(len(reward), np.float32)
            for i in reversed(range(len(reward))):
                total = reward[i] + (0.0 if last[i] else gamma * total)
                back[i] = total
            returns[-1] = back
    out["gain"], out["returns"] = np.concatenate(gains), np.concatenate(returns)
    if all(t.likely for t in traces):
        out["likely"] = padded([k for t in traces for k in t.likely], most[0])
    if isinstance(views[0], SpotView):
        out.update(pack_maps(views))
    return out
