"""Puts a commander in charge of each team's bots."""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set

from game.constants import TEAM_BLUE, TEAM_RED
from game.gadgets import GADGETS

from .assault import AssaultCommander, AssaultGround
from .hints import Adviser
from .orders import Ground, Order, turns
from .point_ground import PointGround
from .point_scripted import POINT_PERSONALITIES, PointCommander
from .policy import command, learned, load
from .scripted import PERSONALITIES, ScriptedCommander
from .situation import Commander, Situation, look, main_flag
from .spot_policy import SpotCommander

DECIDE_SECONDS = 2.0  # each commander decides once in every stretch of this length, at a moment that nobody can predict
LOST = 5.0  # seconds without a sighting, after which seeing that enemy again is news
SOONEST = 0.5  # seconds between decisions, however much happens
SIDES = {TEAM_RED: "red", TEAM_BLUE: "blue"}
PARTS = {TEAM_RED: "attack", TEAM_BLUE: "defend"}  # where one team attacks
NOBODY = ("", "none", None)  # every bot for itself
LIKED = {"attack": (0.4, 0.45, 0.15), "defend": (0.45, 0.15, 0.4)}  # gadgets, in the order of GADGETS
HABITS = {"Comet": (1.0, 0.0, 0.0)}  # commanders that have their own

Watcher = Callable[[Situation, Commander, Mapping[int, Order]], None]


def make_commander(name: str, seed: Optional[float] = None, rounds: bool = False, side: str = "") -> Commander:
    """Return a commander by name, whatever the case. "random" picks any, "scripted" and "learned" any of those.

    ``rounds`` is for arenas with a capture point, which have commanders of their own. ``side`` is "attack" or
    "defend" for those where one team attacks. Learned commanders can only do one of the two.
    """
    people, files = POINT_PERSONALITIES if rounds else PERSONALITIES, learned(rounds, side)
    known = {n.lower(): p for n, p in people.items()}
    trained = {n.lower(): p for n, p in files.items()}
    key = str(name).lower()
    if key in ("random", "scripted", "learned"):
        choices = [*(known if key != "learned" else ()), *(trained if key != "scripted" else ())]
        key = random.choice(sorted(choices or known))
    if key in trained:
        weights, about = load(trained[key])
        seed = random.getrandbits(32) if seed is None else seed  # so that the same dice give the same match, as with the others
        return command(trained[key].stem, weights, about["version"], seed, warmth=about.get("warmth", 1.0), about=about.get("about", ""), **({"mirror": False} if side else {}))
    if key not in known:
        raise ValueError(f"There is no commander '{name}'. Choose from: random, scripted, learned, none, {', '.join([*people, *files])}")
    return (AssaultCommander if side else PointCommander if rounds else ScriptedCommander)(known[key], seed)


class CommanderDesk:
    def __init__(self, server: Any, chosen: Optional[Mapping[str, Any]] = None) -> None:
        self._server = self.server = server
        self.hints_on = True
        self.adviser = Adviser(self)
        self._rounds = bool(server.mapdata.capture_points)
        self._chosen = {team: (chosen or {}).get(side, "none") for team, side in SIDES.items()}
        self.commanders: Dict[int, Optional[Commander]] = {team: None for team in SIDES}
        self.orders: Dict[int, Dict[int, Order]] = {team: {} for team in SIDES}
        self.watchers: List[Watcher] = []  # called after every decision
        self.time_left = 1.0  # share of the match, if it is timed
        self.strict = False  # let a commander's errors through, for tests and training
        self._ground: Optional[Ground] = None
        self._next = {team: 0.0 for team in SIDES}
        self._last = {team: -1e9 for team in SIDES}
        self._began = {team: 0.0 for team in SIDES}  # when the first of those stretches did
        self._dice = random.Random(random.random())
        self._flag_was: Any = None
        self._alive_were: Set[int] = set()
        self._seen: Dict[int, Dict[int, float]] = {team: {} for team in SIDES}  # when each enemy last was, in this round
        self._news: Dict[int, List[str]] = {team: [] for team in SIDES}  # what has happened since it last decided
        self.why: Dict[int, List[str]] = {team: [] for team in SIDES}  # what the last decision was for; nothing if it was just time
        self._gadgets: Dict[int, str] = {}  # for bots whose commander does not choose any, in this round
        self.new_match()

    def new_match(self) -> None:
        """Pick commanders afresh. One given as an object, rather than a name, stays."""
        self.adviser.forget()
        for team, choice in self._chosen.items():
            commander = None if choice in NOBODY else make_commander(choice, rounds=self._rounds, side=PARTS[team] if self._server.mapdata.assault else "") if isinstance(choice, str) else choice
            self.commanders[team], self.orders[team] = commander, {}
            self._next[team], self._last[team], self._news[team] = 0.0, -1e9, []
            if commander is not None:
                commander.reset()
                print(f"[commander] {SIDES[team]}: {commander.name}")

    def prepare(self) -> None:
        """Survey the arena now, if anyone here will ask for it. It takes a second, which players would notice."""
        if any(isinstance(c, SpotCommander) for c in self.commanders.values()):
            self.ground.spots

    def new_round(self) -> None:
        """Start with fresh orders, as soon as anyone looks."""
        self.adviser.forget()
        for team in SIDES:
            self.orders[team], self._next[team], self._last[team], self._seen[team] = {}, 0.0, -1e9, {}
            self._news[team] = []
        self._gadgets.clear()

    def _give_gadgets(self, team: int, situation: Situation, commander: Commander) -> None:
        """Have bots take the gadgets that their commander chose, or some that suit the team if it does not choose any."""
        chosen = getattr(commander, "gadgets", None) or {}
        for m in situation.bots:
            if m.pid not in chosen and m.pid not in self._gadgets:
                likes = HABITS.get(commander.name) or (LIKED[PARTS[team]] if self._server.mapdata.assault else (1.0, 0.0, 0.0))
                self._gadgets[m.pid] = self._dice.choices(GADGETS, likes)[0]
            self._server.want_gadget(m.pid, chosen.get(m.pid, self._gadgets.get(m.pid, GADGETS[0])))

    @property
    def ground(self) -> Ground:
        if self._ground is None:
            m = self._server.mapdata
            cover = [n.pos for n in (m.nav_nodes or ()) if "cover" in getattr(n, "tags", ())]
            nav = self._server.nav
            kind = AssaultGround if m.assault else PointGround
            self._ground = nav.make_once(lambda: kind(nav, m, cover, Path(str(self._server.cfg.get("map", {}).get("file", ""))).stem) if self._rounds else Ground(
                nav, m.red_base, m.blue_base, m.neutral_flag_stand, cover))
        return self._ground

    def due(self, team: int, now: float) -> bool:
        """Return whether a team's commander will be asked for orders at this moment."""
        self._notice(now)
        if self.commanders[team] is None or not self._server.gs.flags:
            return False
        if self._rounds:
            self._notice_enemies(team, now)
        if now >= self._next[team] or now < self._last[team] + SOONEST:
            return now >= self._next[team]
        brains = self._server.bot_brains
        return any(brains[pid].order is None for pid, p in self._server.gs.players.items() if p.team == team and pid in brains)

    def _plan_next(self, team: int, now: float) -> None:
        """Pick a moment in the next stretch of time, so that the two teams do not keep step."""
        if self._last[team] < 0.0:
            self._began[team] = now
        done = math.floor((now - self._began[team]) / DECIDE_SECONDS)
        self._next[team] = max(now + SOONEST, self._began[team] + (done + 1 + self._dice.random()) * DECIDE_SECONDS)
        self._last[team] = now
        self.why[team], self._news[team] = self._news[team], []

    def _soon(self, team: int, now: float, *news: str) -> None:
        """Have a commander decide after a short while, not both at the same moment."""
        self._news[team] += [n for n in news if n not in self._news[team]]
        self._next[team] = min(self._next[team], max(self._last[team] + SOONEST, now + self._dice.uniform(0.0, SOONEST)))

    def _notice_enemies(self, team: int, now: float) -> None:
        """In rounds, have a commander decide soon when its team finds an enemy that it had lost track of, or never seen."""
        news, seen = False, self._seen[team]
        for pid, (_, when) in self.sightings(team).items():
            news |= when > seen.get(pid, -math.inf) + LOST
            seen[pid] = when
        if news:
            self._soon(team, now, "enemy")

    def _notice(self, now: float) -> None:
        """Have both commanders decide soon if a flag has changed hands or, in rounds, if somebody is out."""
        gs = self._server.gs
        state = [(f.carried_by, f.at_base, f.away_until > 0.0) for f in gs.flags.values()]
        alive = {pid for pid, p in gs.players.items() if p.alive} if self._rounds else set()
        fell = any(pid in gs.players for pid in self._alive_were - alive)  # and has not just left
        self._alive_were = alive
        news = ["flag"] * (state != self._flag_was) + ["out"] * fell
        self._flag_was = state
        for team in SIDES if news else ():
            self._soon(team, now, *news)

    def update(self, now: float) -> None:
        """Ask for new orders when it is time to, or when something decisive has happened."""
        for team, commander in self.commanders.items():
            if self.due(team, now):
                self._decide(team, commander, now)

    def _decide(self, team: int, commander: Commander, now: float) -> None:
        self._plan_next(team, now)
        situation = self.situation(team, now)
        mine = {m.pid for m in situation.bots}
        try:
            given = {pid: order for pid, order in commander.decide(situation).items() if pid in mine}
        except Exception as exc:
            if self.strict:
                raise
            print(f"[commander] {commander.name} error: {exc!r}")
            given = {}
        orders = {pid: order for pid, order in {**self.orders[team], **given}.items() if pid in mine}
        self.orders[team] = orders
        for pid, blaster in getattr(commander, "arms", {}).items() if situation.arming else ():
            if pid in mine:
                self._server.want_blaster(pid, blaster)
        if situation.arming:
            self._give_gadgets(team, situation, commander)
        for pid, turn in turns(orders).items():
            self._server.bot_brains[pid].follow(orders[pid], turn, self.ground)
        for watcher in self.watchers:
            watcher(situation, commander, orders)
        if self._rounds and self.hints_on and any(not m.ours_to_order for m in situation.mates):
            try:
                self.adviser.advise(commander, self.situation(team, now))  # with the bots' new orders
            except Exception as exc:
                if self.strict:
                    raise
                print(f"[commander] {commander.name} has no hints: {exc!r}")

    def people(self) -> List[int]:
        return [pid for pid in self._server.gs.players if pid not in self._server.bot_brains]

    @staticmethod
    def sightings(team: int) -> Mapping[int, Any]:
        """Return where and when a team last saw each enemy."""
        from game.bot_ai import sightings

        return sightings(team)

    def carrier_spot(self, team: int, carrier: Any, now: float) -> Any:
        """Return where a team thinks that an enemy with the flag is."""
        from game.bot_ai import believed_carrier_spot

        m = self._server.mapdata
        goals = m.capture_points or [m.blue_base if team == TEAM_RED else m.red_base]
        return believed_carrier_spot(team, carrier, self._server.nav, goals, now)

    def situation(self, team: int, now: float) -> Situation:
        """Return what a team knows at this moment."""
        flag = main_flag(self._server.gs.flags)
        carrier = self._server.gs.players.get(flag.carried_by) if flag.carried_by is not None else None
        spot = (flag.x, flag.y, flag.z)
        if carrier is not None and carrier.team != team:
            spot = self.carrier_spot(team, carrier, now)
        return look(self._server, team, self.ground, now, self.orders[team], self.sightings(team), spot, self.time_left, self._seen[team])
