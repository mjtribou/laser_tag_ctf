"""Plays matches and keeps a record of every decision, in worker processes."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from game.commander.desk import PARTS, make_commander
from game.commander.features import CLASSIC, SKILL, View
from game.commander.point_features import POINTS
from game.commander.policy import PolicyCommander, command, layout_of, load
from game.commander.spot_features import SpotView
from game.constants import TEAM_BLUE, TEAM_RED
from game.reflexes import load as load_reflexes

from .drills import LateWatcher, Watcher
from .fights import Record
from .maps import NOWHERE, pack_maps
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
    cut: bool = False  # whether the match stopped in the middle of its last round, so that nobody knows how that would have ended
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

    def commander(self, seed: int, rounds: bool = False, side: str = ""):
        if not self.file:
            return make_commander(self.name, seed, rounds, side)
        weights, about = _network(self.file)
        more = {"mirror": False} if side else {}  # the ways to the points are not the same seen from the other end
        return (Blind(self.name, weights, seed, self.warmth, layout=layout_of(about["version"]), **more) if self.blind
                else command(self.name, weights, about["version"], seed, warmth=self.warmth, **more))


@dataclass(frozen=True)
class Game:
    setup: Setup
    red: Player
    blue: Player
    keep: Tuple[int, ...] = ()  # teams whose decisions to record
    reflexes: Tuple[str, str] = ("", "")  # files with what red's and blue's robots have learned to do by themselves; all of it is recorded
    sure: bool = False  # whether those robots always choose what they think best, which nobody can learn from


@dataclass
class Played:
    game: Game
    result: Result
    habits: Dict[int, Dict[str, float]]
    decisions: Dict[int, int]
    traces: Dict[int, Trace]
    moments: List[Dict[str, Any]] = field(default_factory=list)  # to begin drills from
    fights: List[Dict[str, np.ndarray]] = field(default_factory=list)  # what robots chose by themselves, see training.fights


_LOADED: Dict[str, Any] = {}


def _network(file: str):
    """Load a network once. Files are never changed after they are written."""
    if file not in _LOADED:
        if len(_LOADED) > 60:
            _LOADED.clear()
        _LOADED[file] = load(file)
    return _LOADED[file]


def _reflexes(files: Tuple[str, str], sure: bool) -> Optional[Dict[str, Any]]:
    """Return what the settings need to say for robots to have what is in these files."""
    for file in filter(None, files):
        if file not in _LOADED:
            _LOADED[file] = load_reflexes(file)
    return {**{side: _LOADED[file] for side, file in zip(("red", "blue"), files) if file}, "warmth": 0.0 if sure else 1.0} if any(files) else None


def as_setup(game: Game) -> Setup:
    """Return the match to play, with its commanders ready. The same game always gives the same match."""
    seed, assault = game.setup.seed, game.setup.arena in KINDS["assault"].arenas
    rounds, parts = assault or game.setup.arena in KINDS["rounds"].arenas, PARTS if assault else dict.fromkeys(PARTS, "")
    return replace(game.setup, red=game.red.commander(2 * seed, rounds, parts[TEAM_RED]), blue=game.blue.commander(2 * seed + 1, rounds, parts[TEAM_BLUE]), reflexes=_reflexes(game.reflexes, game.sure))


def play(game: Game) -> Played:
    match = Match(as_setup(game))
    desk = match.server.commander_desk
    assault = match.server.mapdata.assault
    kind = "assault" if assault else "rounds" if match.server.mapdata.capture_points else "classic"
    layout = CLASSIC if kind == "classic" else POINTS
    players = {TEAM_RED: game.red, TEAM_BLUE: game.blue}
    traces = {team: Trace() for team in game.keep}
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
            mirror = bool((game.setup.seed + team) % 2) and not assault
            view, before = layout.see(situation, mirror), {m.pid: m.order for m in situation.bots}
            trace.views.append(view)
            trace.actions.append(np.array([layout.to_action(orders[pid], before[pid], mirror) for pid in view.pids]))
            trace.may_keep.append(np.array([before[pid] is not None for pid in view.pids]))

    desk.watchers.append(note)
    watcher = {"rounds": Watcher, "assault": LateWatcher}[kind](match) if kind != "classic" and not game.setup.drill else None
    learning = [team for team, file in zip(SIDES, game.reflexes) if file]
    record = Record(match, learning) if learning else None
    lookers = [x.look for x in (watcher, record) if x]
    result = match.run((lambda: [look() for look in lookers]) if lookers else None)
    mode = match.server.game_mode
    for team, trace in traces.items():
        trace.cut = bool(trace.rounds) and kind != "classic" and mode.phase in ("ready", "live") and trace.rounds[-1] == mode.round
        # How a round begins is not the doing of whoever gave the last orders of the one before.
        same = [a == b for a, b in zip(trace.rounds, trace.rounds[1:])]
        after = np.array([s if again else w for s, w, again in zip(stood[team][1:], settled[team][1:], same)] + [standing(match, team)])
        trace.rewards = (after - np.array(stood[team])).astype(np.float32)
        style = styles(kind).get(players[team].style)
        spans = np.diff(np.array(trace.times + [match.elapsed])) / match.setup.seconds
        trace.style = np.array([style.reward(h, span) if style else 0.0 for h, span in zip(styled[team], spans)], np.float32)
    means = {t: {h: round(float(np.mean([s[h] for s in styled[t]])), 3) if styled[t] else 0.0 for h in HABITS} for t in SIDES}
    result.seconds = round(result.seconds, 2)
    return Played(game, result, means, {t: len(stood[t]) for t in SIDES}, traces, watcher.moments if watcher else [],
                  [record.pack(team, np.random.default_rng(game.setup.seed)) for team in learning])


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


def pack(traces: List[Trace], gamma: float = 0.99, smooth: float = 0.95) -> Dict[str, np.ndarray]:
    """Put traces together for learning, padded to the largest team, with how much better than expected each decision went.

    What happens in one round has nothing to do with the orders of another. Rounds
    are short and always end, so nothing that happens in one counts for less because
    it is later (``gamma`` is for matches without them): losing at the last moment
    would otherwise be better than losing now, and commanders learned to stall when
    they had next to no chance. For the same reason a round that was cut off counts
    for what was expected of it, and not as if nobody had lost it.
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
    for t in traces:
        reward = t.rewards + t.style
        values = np.array(t.values or np.zeros(len(reward)), np.float32)
        rounds = t.rounds or [0] * len(reward)
        fade = 1.0 if any(rounds) else gamma
        last = [i + 1 == len(reward) or rounds[i] != rounds[i + 1] for i in range(len(reward))]
        gain, running = np.zeros(len(reward), np.float32), 0.0
        for i in reversed(range(len(reward))):
            ahead = 0.0 if last[i] else values[i + 1]
            running = 0.0 if last[i] else running
            running = reward[i] + fade * ahead - values[i] + fade * smooth * running
            if t.cut and i + 1 == len(reward):
                running = 0.0
            gain[i] = running
        gains.append(gain)
        returns.append(gain + values)
        if not t.values:  # nothing was predicted, so the return is just what followed
            total, back = 0.0, np.zeros(len(reward), np.float32)
            for i in reversed(range(len(reward))):
                total = reward[i] + (0.0 if last[i] else fade * total)
                back[i] = total
            returns[-1] = back
    out["gain"], out["returns"] = np.concatenate(gains), np.concatenate(returns)
    if all(t.likely for t in traces):
        out["likely"] = padded([k for t in traces for k in t.likely], most[0])
    if isinstance(views[0], SpotView):
        out.update(pack_maps(views))
    return out


def join(packs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Put together what came of ``pack``, as if it had been packed at once. Each map is there once."""
    names, out = [k for k in packs[0] if all(k in p for p in packs)], {}
    for name in names:
        if name == "maps":
            continue
        rows = [p[name] for p in packs]
        if rows[0].ndim < 2 or len({r.shape[1:] for r in rows}) == 1:
            out[name] = np.concatenate(rows)
            continue
        size, ends = max(r.shape[1] for r in rows), np.cumsum([len(r) for r in rows])
        full = np.full((ends[-1], size, *rows[0].shape[2:]), NOWHERE if name == "at" else 0, rows[0].dtype)
        for r, end in zip(rows, ends):
            full[end - len(r):end, :r.shape[1]] = r
        out[name] = full
    if "maps" in names:
        numbers: Dict[bytes, int] = {}
        kept, which = [], []
        for p in packs:
            new = []
            for i, facts in enumerate(p["maps"]["facts"]):
                mark = facts.tobytes()
                if mark not in numbers:
                    numbers[mark] = len(numbers)
                    kept.append({k: v[i] for k, v in p["maps"].items()})
                new.append(numbers[mark])
            which.append(np.array(new)[p["which"]])
        out["which"], out["maps"] = np.concatenate(which), {k: np.stack([m[k] for m in kept]) for k in kept[0]}
    return out
