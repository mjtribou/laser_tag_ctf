"""Commanders for arenas where one team attacks and the other defends, and how they see the ground.

Unlike elsewhere, the two halves are not alike, so both teams see an arena as it
is on the map. "Ours" means the attackers' side in the names of places, whoever
is asking.
"""
from __future__ import annotations

import math
import random
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from game.blasters import BLASTERS
from game.bot_vision import open_between
from game.constants import TEAM_RED

from .orders import SPOTS, Job, Order, Stance
from .point_ground import STRETCH, End, Place, Point, PointGround, Route, at, end_of, flag_job, go
from .point_scripted import PointPersonality
from .situation import FlagState, Mate, Situation

ATTACKERS = TEAM_RED
APPROACH = 20.0  # metres before a point, where attackers gather
AROUND = 8.0  # metres from the middle of a point to those who guard it
LANES = {End.A: Route.OURS, End.B: Route.THEIRS}  # the outer way to each point


class AssaultGround(PointGround):
    alike = False
    WORDS = {
        "OUR_BASE": "Stay near their base", "OUR_STREET": "Wait outside the base", "CENTRE": "Hold the middle", "THEIR_STREET": "Stay between the points",
        "THEIR_BASE": "Fall back to the far base", "FLAG_OURS": "Hold the way into {}", "FLAG_THEIRS": "Watch the way into {} from the middle",
        "POINT_FRONT": "Hold the front of {}", "POINT_OURS": "Hold one side of {}", "POINT_THEIRS": "Hold the other side of {}", "POINT_BACK": "Hold the back of {}",
        "OUR_WAY": "Go round to {}", "THEIR_WAY": "Hold the back way to {}",
    }

    def __init__(self, nav: Any, mapdata: Any, cover: Iterable[Sequence[float]], name: str = "") -> None:
        self.nav, self.path, self.name = nav, nav.path, name
        self.bases = [tuple(float(v) for v in b) for b in (mapdata.red_base, mapdata.blue_base)]
        self.base = self.bases[ATTACKERS]
        self.flags, self.points = ([tuple(float(v) for v in p) for p in places] for places in (mapdata.flag_stands, mapdata.capture_points))
        self.flags_at_home = False
        self.length = math.dist(self.bases[0][:2], self.bases[1][:2])
        self.half_width = self.path.half_width
        self._all, self._seen = [tuple(p) for p in cover], {}
        self._traits, self._kept = {}, {}
        # The ways to a point from each base, and what to look at from there
        coming = [[self._ways(base, p) for p in self.points] for base in self.bases]
        self._enemy_ways = [[[p for p, _ in self._outlooks(self.points[end], coming[1 - team][end])] for end in End] for team in (0, 1)]
        self._holding = [self._sheltered(self.points[end]) for end in End]
        self._spots: List[List[Point]] = []
        self._centres: List[Point] = []
        self._worth: List[List[List[List[Point]]]] = []  # the ways to keep an eye on, by place and team
        self._views: List[List[List[List[Tuple[Point, Sequence[Point]]]]]] = []  # by place, team and spot
        for place, (x, y, z) in self._targets().items():
            end = end_of(place)
            worth = [coming[1 - team][end] if end is not None and self.at_point(place) else self._ways_out((x, y, z), self.bases[1 - team]) for team in (0, 1)]
            near = sorted((p for p in self._all if math.dist(p[:2], (x, y)) <= 8.0 and abs(p[2] - z) < 5.0),
                          key=lambda p: (-len(self._outlooks(p, worth[1 - ATTACKERS])), self._in_view(p)))
            spots: List[Point] = []
            for p in near:
                if len(spots) < SPOTS and all(math.dist(p, q) >= 3.0 for q in spots):
                    spots.append(p)
            spots = spots or [self._floor((x, y, z))]
            self._spots.append(spots)
            self._worth.append(worth)
            self._views.append([[self._outlooks(p, worth[team]) for p in spots] for team in (0, 1)])
            self._centres.append((x, y, spots[0][2]))

    def _floor(self, p: Point) -> Point:
        cell = self.nav.nearest(p, reach=20)
        return self.nav.point(cell) if cell is not None else self.base

    def _ways_out(self, spot: Point, base: Point) -> List[List[Point]]:
        """Return the first stretch of each way from a place to a base, in steps. Whoever comes from there takes the same."""
        ways = []
        for lane in (-1, 0, 1):
            here, way = self._floor(spot), []
            for pos in [*(s.pos for s in self.nav.route(here, base, lane)), base]:
                steps = max(1, round(math.dist(here, pos) / 2.0))
                way.extend(tuple(a + (b - a) * i / steps for a, b in zip(here, pos)) for i in range(1, steps + 1))
                here = pos
                if len(way) >= STRETCH:
                    break
            ways.append([(x, y, z + 1.2) for x, y, z in way[:STRETCH]])
        return ways

    def _on_the_way(self, start: Point, goal: Point, lane: int, share: float = 1.0, before: float = 0.0) -> Point:
        """Return a place on the way to somewhere: after a share of it, and so many metres before that."""
        steps = [start, *(s.pos for s in self.nav.route(start, goal, lane)), goal]
        left = max(0.0, share * sum(math.dist(a, b) for a, b in zip(steps, steps[1:])) - before)
        for a, b in zip(steps, steps[1:]):
            leg = math.dist(a, b)
            if leg >= left > 0.0:
                return tuple(p + (q - p) * left / leg for p, q in zip(a, b))  # type: ignore[return-value]
            left -= leg
        return goal if left > 0.0 else start

    def _targets(self) -> Dict[int, Point]:  # type: ignore[override]
        """Return the middle of every place."""
        west, east = self.bases[ATTACKERS], self.bases[1 - ATTACKERS]
        middle = self._floor((*self.path.points[len(self.path.points) // 2], 1.0))
        out = {Place["OUR_BASE"]: west, Place["OUR_STREET"]: self._on_the_way(west, middle, 0, 0.5), Place["CENTRE"]: middle,
               Place["THEIR_STREET"]: self._on_the_way(self.points[0], self.points[1], 0, 0.5), Place["THEIR_BASE"]: east}
        for end in End:
            point, lane = self.points[end], (1 - LANES[end]) * self.side(ATTACKERS)
            front, back = self._on_the_way(west, point, lane, before=AROUND), self._on_the_way(east, point, 0, before=AROUND)
            dx, dy = (front[0] - point[0]) / AROUND, (front[1] - point[1]) / AROUND
            for name, spot in (
                ("FLAG_OURS", self._on_the_way(west, point, lane, before=APPROACH)), ("FLAG_THEIRS", self._on_the_way(middle, point, 0, before=APPROACH)),
                ("POINT_FRONT", front), ("POINT_OURS", (point[0] - dy * AROUND, point[1] + dx * AROUND, point[2])),
                ("POINT_THEIRS", (point[0] + dy * AROUND, point[1] - dx * AROUND, point[2])), ("POINT_BACK", back),
                ("OUR_WAY", self._on_the_way(west, point, lane, 0.55)), ("THEIR_WAY", self._on_the_way(east, point, 0, 0.5)),
            ):
                out[at(end, name)] = spot
        return dict(sorted(out.items()))

    # ---------- Not turned for anyone ----------
    @staticmethod
    def side(team: int) -> int:
        return 1  # on the left, going from the attackers' base to the defenders', is north

    def spot(self, team: int, number: int, turn: int = 0) -> Point:
        return self._spots[number][turn % len(self._spots[number])]

    def seen_by(self, team: int, x: float, y: float, z: float) -> Point:
        return x, y, z

    def holding(self, team: int, end: int) -> Point:
        return self._holding[end]

    def ways_in(self, team: int, end: int) -> List[Point]:
        return self._enemy_ways[team][end]

    def look_out(self, team: int, order: Order, turn: int, coming: Optional[Sequence[float]] = None) -> Optional[Point]:
        if order.watch >= 0 or order.spot < 0:
            return super().look_out(team, order, turn, coming)
        key = order.spot, order.place, team
        if key not in self._kept:
            self._kept[key] = self._outlooks(self.spots.stand(team, order.spot), self._worth[order.place][team])
        return self._pick(team, self._kept[key], order.place + turn, coming)

    def watch(self, team: int, number: int, turn: int = 0, coming: Optional[Sequence[float]] = None) -> Optional[Point]:
        views = self._views[number][team]
        return self._pick(team, views[turn % len(views)], number + turn, coming)

    def _pick(self, team: int, options: Sequence[Tuple[Point, Sequence[Point]]], turn: int, coming: Optional[Sequence[float]]) -> Optional[Point]:
        if not options:
            return None
        if coming is not None and turn % 2 == 0:
            return min(options, key=lambda o: min(math.dist(p[:2], coming[:2]) for p in o[1]))[0]
        return options[turn % len(options)][0]

    def traits(self, end: End) -> Tuple[float, float, float, float]:
        """Return what sets a point apart: how far it is from each base and from the other point, and how open it is."""
        if end not in self._traits:
            def way(a: Point, b: Point) -> float:
                return self.nav.route_length(a, self.nav.route(a, b)) / self.length

            x, y, z = self._holding[end]
            near = [p for p in self._all if math.dist(p[:2], (x, y)) < 25.0]
            seen = sum(open_between(self.nav.solid, self.nav.cube, (p[0], p[1], p[2] + 1.5), (x, y, z + 0.9)) for p in near)
            traits = (way(self.bases[0], self.points[end]), way(self.bases[1], self.points[end]), way(self.points[end], self.points[end.other]), seen / max(1, len(near)))
            self._traits = {**self._traits, end: traits}  # a new one, as copies share the old
        return self._traits[end]


# ---------- Commanders ----------
RUN, COVER, AHEAD, FEINT = "run", "cover", "ahead", "feint"
# How to attack: who plays what, in order, and how long to gather before going in, as a share of the round.
ATTACKS: Dict[str, Tuple[Sequence[str], float]] = {
    "rush": ((RUN, AHEAD, AHEAD, COVER, AHEAD), 0.0),  # before they have settled in
    "together": ((RUN, COVER, AHEAD, COVER, AHEAD), 0.10),
    "feint": ((RUN, FEINT, AHEAD, FEINT, AHEAD), 0.22),  # noise at one point, and the flag goes to the other
    "split": ((RUN, AHEAD, COVER, AHEAD, AHEAD), 0.14),  # in from two sides at once
    "probe": ((RUN, FEINT, AHEAD, COVER, AHEAD), 0.26),  # look at both first, and choose the emptier one
}
# How to defend: how many at each point, how many between them; one more robot goes to the first that is short.
DEFENCES: Dict[str, Tuple[int, int, int]] = {
    "even": (2, 2, 1),
    "stack": (3, 1, 1),  # a guess at where they will go
    "scout": (2, 2, 1),  # the one in between goes to the middle first, to see where they are going
    "retake": (2, 1, 2),  # most wait between the points, and come as soon as it is clear which one it is
}
POSTS = ("POINT_BACK", "POINT_OURS", "POINT_THEIRS", "POINT_FRONT")
STYLES: Mapping[str, Tuple[Mapping[str, float], Mapping[str, float]]] = {  # how fond each commander is of them
    "Comet": ({"rush": 1.0}, {"scout": 0.5, "stack": 0.5}),
    "Warden": ({"together": 0.7, "probe": 0.3}, {"even": 0.6, "stack": 0.4}),
    "Shade": ({"probe": 0.7, "feint": 0.3}, {"retake": 0.4, "even": 0.6}),
    "Convoy": ({"together": 1.0}, {"stack": 1.0}),
    "Vulture": ({"split": 1.0}, {"stack": 0.7, "scout": 0.3}),
    "Gambit": ({"split": 0.5, "rush": 0.5}, {"stack": 0.5, "retake": 0.5}),
    "Jester": ({"feint": 1.0}, {"retake": 0.6, "even": 0.4}),
    "Drifter": ({name: 1.0 for name in ATTACKS}, {name: 1.0 for name in DEFENCES}),
}
ABOUT: Mapping[str, Tuple[str, str]] = {  # what they are like when they attack, and when they defend
    "Comet": ("Straight to a point with the flag, and shoots whatever is in between.", "Runs out to see which way you are going."),
    "Warden": ("In no hurry. Its robots arrive together, and all at the same point.", "Lets you do the work. Both points are already full of its robots."),
    "Shade": ("Has a look at both points, and takes the one you left.", "Waits between the points until you have made up your mind."),
    "Convoy": ("Everyone together, one street at a time.", "Bets on one point, and puts nearly everyone there."),
    "Vulture": ("Comes in from two sides at once.", "Guesses which point it will be, and is often waiting there."),
    "Gambit": ("Rushes one round, and comes from two sides in the next.", "Risks leaving a point nearly empty, and comes to take it back."),
    "Jester": ("All that noise at one point? The flag is at the other.", "Lets you think that a point is free."),
    "Drifter": ("Another plan every round, and none of them yours.", "Never waits in the same place twice."),
}
# How well each blaster suits a part, in the order of BLASTERS
SUITS = {RUN: (2.0, 1.5, 0.2), COVER: (2.0, 1.0, 0.6), AHEAD: (1.5, 2.0, 0.4), FEINT: (1.0, 0.5, 2.0), "guard": (1.5, 1.5, 1.2), "between": (2.0, 1.0, 1.0)}
LATEST = 0.45  # share of the round that is left when attackers go in, whatever the plan was
ALARM = 1.5  # how much more there has to be at one point before defenders leave the other; one with the flag is enough
SIGHT = 42.0  # metres from a point within which enemies are taken to be going there
SETTLED = 7.0  # seconds without a sign of them after which defenders go back to their posts


class AssaultCommander:
    def __init__(self, personality: PointPersonality, seed: Optional[float] = None) -> None:
        self.personality, self.name = personality, personality.name
        self._dice = random.Random(random.random() if seed is None else seed)
        self.reset()

    def reset(self) -> None:
        self.plan = ""
        self.arms: Dict[int, str] = {}
        self._round: Optional[int] = None
        self._scheme = ""
        self._parts: Dict[int, str] = {}
        self._stances: Dict[int, Stance] = {}
        self._throwers: Set[int] = set()
        self._united = False
        self._goal = End.A  # where attackers mean to go, or where defenders expect them
        self._way = Route.MIDDLE
        self._going = False  # in, rather than gathering
        self._alarm: Tuple[Optional[End], float] = (None, 0.0)  # where defenders last had signs of an attack, and when
        self._team_size = 0

    # ---------- Planning ----------
    def _new_round(self, s: Situation) -> None:
        d, p = self._dice, self.personality
        attack, defence = STYLES[p.name]
        fond = attack if s.team == ATTACKERS else defence
        self._scheme = d.choices(list(fond), list(fond.values()))[0]
        self._round, self._going, self._alarm = s.round, False, (None, 0.0)
        self._goal = d.choice(list(End))
        self._way = LANES[self._goal] if d.random() < 0.6 else Route.MIDDLE
        bots = sorted(s.bots, key=lambda m: (-(m.skill.wits + m.skill.aim), m.pid))
        self._team_size = len(s.mates)
        if s.team == ATTACKERS:
            roles = ATTACKS[self._scheme][0]
            self._parts = {m.pid: roles[min(i, len(roles) - 1)] for i, m in enumerate(bots)}
        else:
            here, there, between = DEFENCES[self._scheme]
            seats = [self._goal.name, self._goal.other.name] * min(here, there) + [self._goal.name] * (here - there) + ["between"] * between
            self._parts = {m.pid: seats[i % len(seats)] for i, m in enumerate(bots)}
        likes = [p.arms.get(b, 1.0) if p.name != "Drifter" else d.random() + 0.2 for b in BLASTERS]
        self.arms = {}
        for m in bots:
            suits = SUITS.get(self._parts[m.pid], SUITS["guard"])
            self.arms[m.pid] = d.choices(BLASTERS, [a * b for a, b in zip(suits, likes)])[0]
        self._stances = {m.pid: Stance.RUSH if d.random() < p.boldness else Stance.STEADY for m in bots}
        self._throwers = {m.pid for m in bots if d.random() < max(p.grenades, 0.3)}
        self._united = d.random() < p.unity or self._scheme == "split"

    def _stance(self, m: Mate) -> Stance:
        return self._stances.get(m.pid, Stance.STEADY)

    def decide(self, s: Situation) -> Dict[int, Order]:
        if s.round != self._round:
            self._new_round(s)
        bots = [m for m in s.bots if m.alive]
        if not bots:
            return {}
        return self._attack(s, bots) if s.team == ATTACKERS else self._defend(s, bots)

    @staticmethod
    def _crowd(s: Situation, end: End, reach: float = 26.0, within: float = 10.0) -> int:
        """Return how many enemies are known to be near a point."""
        return sum(math.dist(e.spot[:2], s.ground.points[end][:2]) < reach for e in s.known_enemies(within))

    # ---------- Attacking ----------
    def _attack(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        if s.flag in (FlagState.HOME, FlagState.LOOSE):
            return self._get_it(s, bots)
        carrier = s.carrier
        if carrier is None:
            return {}
        elapsed, wait = 1.0 - s.time_left, ATTACKS[self._scheme][1]
        fallen = sum(not m.alive for m in s.mates)
        near = min(End, key=lambda e: math.dist(carrier.spot[:2], s.ground.points[e][:2]))
        away = {e: math.dist(carrier.spot[:2], s.ground.points[e][:2]) for e in End}
        if not carrier.ours_to_order:  # a person goes where they like
            self._going, self._goal = self._going or away[near] < 45.0 or elapsed > wait, near if away[near] < 45.0 else self._goal
        if not self._going and (elapsed >= wait or fallen >= 2 or s.time_left < LATEST):
            self._going = True
            crowd = {e: self._crowd(s, e) for e in End}
            if self._scheme == "probe" or crowd[self._goal] >= crowd[self._goal.other] + 2:
                self._goal = min(End, key=lambda e: (crowd[e], e is not self._goal))
        elif self._going and carrier.ours_to_order and away[self._goal] > 35.0 and s.time_left > 0.4 and self._dice.random() < self.personality.cunning:
            if self._crowd(s, self._goal) >= self._crowd(s, self._goal.other) + 3:
                self._goal = self._goal.other  # it is a trap
        return self._go_in(s, bots, carrier, away) if self._going else self._gather(s, bots, carrier)

    def _get_it(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        spot = s.flag_spot
        runners = [min(bots, key=lambda m: math.dist(m.spot[:2], spot[:2]))]
        first = next((m for m in bots if self._parts.get(m.pid) == RUN), None)
        out: Dict[int, Order] = {}
        if s.flag is FlagState.HOME:
            self.plan = f"{self._scheme}: get the flag"
            runners = [first] if first is not None else runners
            out = {pid: order for pid, order in self._gather(s, bots, runners[0]).items() if pid != runners[0].pid}
        else:
            self.plan = f"{self._scheme}: pick up the flag"
            for m in bots:
                out[m.pid] = flag_job(Job.TAKE if s.time_left < 0.2 else Job.ESCORT, self._goal, self._stance(m), Route.MIDDLE)
        for m in runners:
            out[m.pid] = flag_job(Job.TAKE, self._goal, Stance.RUSH, Route.MIDDLE)
        return out

    def _gather(self, s: Situation, bots: List[Mate], carrier: Mate) -> Dict[int, Order]:
        """Get ready outside the point, or look as if it were the other one."""
        goal, other = self._goal, self._goal.other
        if ATTACKS[self._scheme][1] == 0.0:
            return self._go_in(s, bots, carrier, {e: 99.0 for e in End})
        self.plan = f"{self._scheme}: get ready"
        quiet = self._scheme in ("probe", "feint")
        out = {}
        for i, m in enumerate(sorted(bots, key=lambda m: m.pid)):
            part = self._parts.get(m.pid, COVER)
            if m is carrier or part == COVER:
                place = Place["OUR_STREET"] if quiet else at(goal, "OUR_WAY")
                out[m.pid] = go(place, Stance.STEADY, Route.MIDDLE if quiet else self._way)
            elif part == FEINT:
                order = go(at(other, "FLAG_OURS"), Stance.STEADY, LANES[other])
                out[m.pid] = Order(order.job, order.place, order.lane, order.stance, grenade=True)
            elif self._scheme == "split" and i % 2:
                out[m.pid] = go(at(goal, "FLAG_THEIRS"), Stance.STEADY, Route.MIDDLE)
            else:
                out[m.pid] = go(Place["CENTRE"] if quiet else at(goal, "FLAG_OURS"), Stance.STEADY, self._way)
        return out

    def _go_in(self, s: Situation, bots: List[Mate], carrier: Mate, away: Mapping[End, float]) -> Dict[int, Order]:
        goal = self._goal
        holding = s.capture_in is not None
        self.plan = f"{self._scheme}: " + (f"hold point {End(s.capture_at).name}" if holding else f"bring it to {goal.name}")
        if holding:
            goal = End(s.capture_at)
        out: Dict[int, Order] = {}
        if carrier.ours_to_order and carrier in bots:
            out[carrier.pid] = flag_job(Job.TAKE, goal, Stance.RUSH, self._way)
        rest = [m for m in sorted(bots, key=lambda m: m.pid) if m.pid not in out]
        for i, m in enumerate(rest):
            part = self._parts.get(m.pid, COVER)
            if part == FEINT and away[goal] > 40.0:
                order = go(at(goal.other, "FLAG_OURS"), Stance.STEADY, LANES[goal.other])
            elif part == COVER and not holding and away[goal] > 10.0:
                order = flag_job(Job.ESCORT, goal, self._stance(m), self._way)
            else:
                way = Route.MIDDLE if self._scheme == "split" and i % 2 else self._way
                order = go(at(goal, POSTS[i % len(POSTS)]), Stance.STEADY if holding else self._stance(m), way)
            throws = m.pid in self._throwers and not holding and order.job is Job.GO
            out[m.pid] = Order(order.job, order.place, order.lane, order.stance, grenade=throws, together=self._united and not holding)
        return out

    # ---------- Defending ----------
    def _signs(self, s: Situation) -> Dict[End, float]:
        """Weigh what speaks for an attack on each point. The flag counts for more than others."""
        signs = {end: 0.0 for end in End}
        for e in s.known_enemies(6.0):
            near = min(End, key=lambda end: math.dist(e.spot[:2], s.ground.points[end][:2]))
            if math.dist(e.spot[:2], s.ground.points[near][:2]) < SIGHT:
                signs[near] += 2.5 if e.carrying else 1.0
        return signs

    def _defend(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        p = self.personality
        if s.capture_in is not None:
            end = End(s.capture_at)
            self.plan = f"{self._scheme}: stop the capture at {end.name}"
            return {m.pid: flag_job(Job.HUNT, end) for m in bots}
        signs = self._signs(s)
        end = max(End, key=lambda e: signs[e])
        if signs[end] >= signs[end.other] + ALARM:
            self._alarm = end, s.now
        if s.flag is FlagState.LOOSE and math.dist(s.flag_spot[:2], s.ground.flags[0][:2]) > 12.0:
            return self._guard_the_flag(s, bots)
        alarm, when = self._alarm
        if alarm is not None and s.now - when < SETTLED:
            return self._reinforce(s, bots, alarm)
        out = self._posts(s, bots)
        if self._scheme == "scout" and s.time_left > 0.8:
            for m in bots:
                if self._parts.get(m.pid) == "between":
                    self.plan = "scout: see where they are going"
                    out[m.pid] = go(Place["CENTRE"], Stance.AMBUSH if p.boldness < 0.6 else Stance.STEADY, Route.MIDDLE)
        return out

    def _posts(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        """Have everyone at their post. If a point has nobody left, somebody else takes it over."""
        self.plan = f"{self._scheme}: guard both points"
        parts = {m.pid: self._parts.get(m.pid, "between") for m in bots}
        for end in End:
            if end.name not in parts.values() and len(bots) > 1:
                spare = [m for m in bots if parts[m.pid] == "between"] or [m for m in bots if list(parts.values()).count(parts[m.pid]) > 1]
                if spare:
                    parts[min(spare, key=lambda m: math.dist(m.spot[:2], s.ground.points[end][:2])).pid] = end.name
        out, count = {}, {end.name: 0 for end in End}
        for m in sorted(bots, key=lambda m: m.pid):
            part = parts[m.pid]
            if part == "between":
                out[m.pid] = go(Place["THEIR_STREET"], Stance.AMBUSH)
                continue
            out[m.pid] = go(at(End[part], POSTS[(count[part] + (s.round if s.round else 0)) % len(POSTS)]), Stance.AMBUSH)
            count[part] += 1
        return out

    def _reinforce(self, s: Situation, bots: List[Mate], end: End) -> Dict[int, Order]:
        self.plan = f"{self._scheme}: they are coming to {end.name}"
        point = s.ground.points[end][:2]
        by_way = sorted(bots, key=lambda m: math.dist(m.spot[:2], point))
        carrier_known = any(e.carrying and math.dist(e.spot[:2], point) < SIGHT for e in s.known_enemies(4.0))
        # Without the flag they can do nothing at the other point. Until it is seen, this may be a feint.
        stay = 0 if carrier_known else min(max(1, self.personality.hedge), max(0, len(bots) - 3))
        out = {m.pid: go(at(end.other, "POINT_BACK"), Stance.AMBUSH) for m in by_way[len(by_way) - stay:]} if stay else {}
        going = [m for m in by_way if m.pid not in out]
        hunters = min(self.personality.hunters, len(going) - 1) if carrier_known else 0
        for i, m in enumerate(going):
            if m.grenade >= 1.0 and self._crowd_near(s, m) >= 2:  # they come close together, which is what grenades are for
                out[m.pid] = replace(flag_job(Job.HUNT, end, Stance.STEADY), grenade=True)
            else:
                out[m.pid] = flag_job(Job.HUNT, end) if i < hunters else go(at(end, POSTS[i % len(POSTS)]), Stance.STEADY)
        return out

    @staticmethod
    def _crowd_near(s: Situation, m: Mate) -> int:
        """Return how many enemies are known to be within a throw."""
        return sum(6.0 < math.dist(e.spot[:2], m.spot[:2]) < 26.0 for e in s.known_enemies(2.0))

    def _guard_the_flag(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        """The attackers have to come back for it, so most wait around where it lies."""
        self.plan = f"{self._scheme}: they have to come back for the flag"
        places = sorted(Place, key=lambda n: math.dist(s.flag_spot[:2], s.ground.centre(n)[:2]))[:2]
        by_way = sorted(bots, key=lambda m: math.dist(m.spot[:2], s.flag_spot[:2]))
        most = max(1, round(0.8 * len(bots)))
        out = {m.pid: go(places[i % 2], Stance.AMBUSH) for i, m in enumerate(by_way[:most])}
        end = s.ground.nearest_end(*s.flag_spot[:2])
        for i, m in enumerate(by_way[most:]):
            out[m.pid] = go(at(end if i % 2 == 0 else end.other, "POINT_BACK"), Stance.AMBUSH)
        return out
