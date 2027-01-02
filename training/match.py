"""Whole matches between two commanders, without a network or graphics, on a simulated clock.

The same setup always gives the same match, however many were played before it.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.commander.orders import Order
from game.commander.situation import Situation
from game.constants import TEAM_BLUE, TEAM_RED

from . import drills

TEAMS = (TEAM_RED, TEAM_BLUE)
START = 1_000_000.0
_ARENAS: Dict[str, Any] = {}


@dataclass(frozen=True)
class Setup:
    """All there is to know to play a match, and to play it again."""

    arena: str = "frontier"
    red: Any = "random"  # a commander, by name or as an object
    blue: Any = "random"
    seed: int = 1
    seconds: float = 180.0
    per_team: int = 5
    to_win: int = 3
    skill: Optional[Mapping[str, Any]] = None  # as "skill" under "bot" in the settings, which it replaces
    hz: int = 60
    pauses: bool = True  # before and after a round, as in the real game; without them more fits in
    drill: str = ""  # what rounds start with, one of training.drills, instead of everyone at their base
    reflexes: Optional[Mapping[str, Any]] = None  # as "reflexes" under "bot" in the settings, see game.reflexes
    moments: Tuple[Mapping[str, Any], ...] = ()  # for the drill "real", see training.drills


@dataclass
class Result:
    seconds: float = 0.0
    captures: Tuple[int, int] = (0, 0)
    tags: Tuple[int, int] = (0, 0)
    pickups: Tuple[int, int] = (0, 0)
    falls: Tuple[int, int] = (0, 0)
    events: List[Tuple[float, str, int]] = field(default_factory=list)  # when, what, and which team did it
    arms: Tuple[Counter, Counter] = field(default_factory=lambda: (Counter(), Counter()))  # how many robots of each team began a round with each blaster
    gadgets: Tuple[Counter, Counter] = field(default_factory=lambda: (Counter(), Counter()))  # and with each kind of grenade
    duels: Counter = field(default_factory=Counter)  # who put whom out by shooting, by blaster: "scatter>pulse"
    ranges: Dict[str, List[int]] = field(default_factory=dict)  # and from how far each time, in whole metres

    @property
    def winner(self) -> Optional[int]:
        """The team with more captures, or None for a draw."""
        red, blue = self.captures
        return None if red == blue else TEAM_RED if red > blue else TEAM_BLUE

    def score(self, team: int) -> float:
        return 0.5 if self.winner is None else float(self.winner == team)


def config(setup: Setup) -> Dict[str, Any]:
    cfg = json.loads((ROOT / "configs" / "defaults.json").read_text())
    cfg["map"]["file"] = str(ROOT / "configs" / "maps" / f"{setup.arena}.json")
    cfg["server"].update(captures_to_win=setup.to_win, match_restart_seconds=10**9)
    cfg["server"]["bot"].update(fill=True, per_team_target=setup.per_team, commanders={"red": setup.red, "blue": setup.blue})
    for rules in ("rounds", "assault"):  # the second goes before the first where one team attacks
        cfg["server"][rules]["to_win"] = setup.to_win
        if not setup.pauses:
            cfg["server"][rules].update(ready_seconds=1.0, after_seconds=0.5)
    cfg["server"]["bot"]["names"] = None  # numbers will do
    cfg["server"]["bot"]["reflexes"] = dict(setup.reflexes) if setup.reflexes else None
    if setup.skill is not None:
        cfg["server"]["bot"]["skill"] = dict(setup.skill)
    else:
        cfg["server"]["bot"]["skill"].pop("even", None)  # teams are as luck will have it
    return cfg


class Match:
    """A match in progress. ``prepare`` may change the settings before it starts."""

    def __init__(self, setup: Setup, prepare: Optional[Callable[[Dict[str, Any]], None]] = None, headless: bool = True) -> None:
        self.setup, self.clock, self.over = setup, START, False
        self.log = io.StringIO()
        self.result = Result()
        self._random = random.Random(setup.seed).getstate()
        self._dt = 1.0 / setup.hz
        cfg = config(setup)
        if prepare is not None:
            prepare(cfg)
        with self.world():
            from server import LaserTagServer

            LaserTagServer.built_arenas = _ARENAS
            try:
                self.server = LaserTagServer(cfg, headless=headless)
            finally:
                LaserTagServer.built_arenas = None
            self.server.commander_desk.strict = headless
            self.server._ensure_bot_fill()  # now, so that commanders have someone to command
            if setup.drill:
                self._start_with_drill()
        self._was = self._counts()
        self._watch_duels()

    def _watch_duels(self) -> None:
        players, as_usual = self.server.gs.players, self.server._handle_player_death

        def out(victim: int, attacker: Optional[int] = None, *rest: Any, **more: Any) -> None:
            if more.get("cause") == "beam" and attacker in players and victim in players:
                one, other = players[attacker], players[victim]
                who = f"{one.blaster}>{other.blaster}"
                self.result.duels[who] += 1
                self.result.ranges.setdefault(who, []).append(int(math.dist((one.x, one.y, one.z), (other.x, other.y, other.z))))
            as_usual(victim, attacker, *rest, **more)

        self.server._handle_player_death = out

    def _note_arms(self) -> None:
        for p in self.server.gs.players.values():
            self.result.arms[TEAMS.index(p.team)][p.blaster] += 1
            self.result.gadgets[TEAMS.index(p.team)][p.gadget] += 1

    def _start_with_drill(self) -> None:
        if self.setup.drill not in drills.DRILLS or not self.server.mapdata.capture_points:
            raise ValueError(f"There is no drill '{self.setup.drill}' for {self.setup.arena}")
        if self.setup.drill == "real" and not self.setup.moments:
            raise ValueError("This drill needs moments to begin from")
        mode = self.server.game_mode
        as_usual = mode._get_ready

        def get_ready() -> None:
            as_usual()
            for commander in self.server.commander_desk.commanders.values():
                if hasattr(commander, "forget"):
                    commander.forget()  # one such round has nothing to do with another, and notes are not to be ignored
            drills.arrange(self)

        mode._get_ready = get_ready  # before anyone gets their first orders
        drills.arrange(self)

    @contextlib.contextmanager
    def world(self):
        """Everything in here happens on the match's own clock, with its own dice."""
        real_time, real_random = time.time, random.getstate()
        time.time = lambda: self.clock
        random.setstate(self._random)
        try:
            with contextlib.redirect_stdout(self.log):
                yield
        finally:
            self._random = random.getstate()
            time.time = real_time
            random.setstate(real_random)

    @property
    def elapsed(self) -> float:
        return self.clock - START

    def tick(self) -> None:
        """Play one tick. Call it inside ``world``."""
        self.server.commander_desk.time_left = max(0.0, 1.0 - self.elapsed / self.setup.seconds)
        ready = getattr(self.server.game_mode, "phase", None) == "ready"
        self.server.tick(self.clock, self._dt)
        if ready and self.server.game_mode.phase == "live":
            self._note_arms()
            if self.setup.drill:  # late in a round, as far as anyone knows
                self.server.game_mode.ends_at = self.clock + drills.seconds(self)
        self.clock += self._dt
        self._note_events()
        if self.server.headless:
            for shown in (self.server.recent_beams, self.server._recent_effects, self.server._recent_explosions, self.server.messagefeed):
                shown.clear()
        self.over = self.server.match_over or self.elapsed >= self.setup.seconds - 1e-6

    def run(self, look: Optional[Callable[[], None]] = None) -> Result:
        """Play to the end. ``look`` is called after every tick."""
        with self.world():
            while not self.over:
                self.tick()
                if look is not None:
                    look()
        return self.result

    def _counts(self) -> Dict[str, Tuple[int, int]]:
        tags, outs, carry = [0, 0], [0, 0], [0, 0]
        for p in self.server.gs.players.values():
            i = TEAMS.index(p.team)
            tags[i] += p.tags
            outs[i] += p.outs
            carry[i] += p.carrying_flag is not None
        return {"capture": tuple(self.server.gs.teams[t].captures for t in TEAMS), "tag": tuple(tags), "out": tuple(outs), "carry": tuple(carry)}

    def _note_events(self) -> None:
        now, was = self._counts(), self._was
        if now == was:
            return
        for i, team in enumerate(TEAMS):
            for what in ("capture", "tag"):
                self.result.events += [(round(self.elapsed, 2), what, team)] * max(0, now[what][i] - was[what][i])
            if now["carry"][i] > was["carry"][i]:
                self.result.events.append((round(self.elapsed, 2), "pickup", team))
        self._was = now
        r = self.result
        r.captures, r.tags = now["capture"], now["tag"]
        r.pickups = tuple(sum(e[1] == "pickup" and e[2] == t for e in r.events) for t in TEAMS)
        r.falls = tuple(now["out"][i] - now["tag"][1 - i] for i in range(2))
        r.seconds = self.elapsed


def play(setup: Setup) -> Result:
    match = Match(setup)
    result = match.run()
    result.seconds = round(match.elapsed, 2)
    return result


class _FromOutside:
    """A commander whose orders are given through the environment."""

    name, plan = "Outside", ""

    def __init__(self) -> None:
        self.orders: Dict[int, Order] = {}

    def reset(self) -> None:
        self.orders = {}

    def decide(self, situation: Situation) -> Dict[int, Order]:
        return self.orders


class CommanderEnv:
    """Plays a match decision by decision, for any training library.

    ``reset`` returns the first situation, and ``step`` takes orders by bot and
    returns the next situation and whether the match is over. The commander in
    ``setup`` for the team that is played from outside is ignored.
    """

    def __init__(self, team: int = TEAM_RED) -> None:
        self.team = team
        self.match: Optional[Match] = None
        self._orders = _FromOutside()

    def reset(self, setup: Setup) -> Situation:
        from dataclasses import replace

        self.match = Match(replace(setup, **{"red" if self.team == TEAM_RED else "blue": self._orders}))
        return self._until_due()[0]

    def step(self, orders: Mapping[int, Order]) -> Tuple[Situation, bool]:
        self._orders.orders = dict(orders)
        with self.match.world():
            self.match.tick()
        return self._until_due()

    def _until_due(self) -> Tuple[Situation, bool]:
        match, desk = self.match, self.match.server.commander_desk
        with match.world():
            while not match.over and not desk.due(self.team, match.clock):
                match.tick()
            return desk.situation(self.team, match.clock), match.over
