"""Commanders that follow rules, for rounds with one flag, one capture point and no respawns.

At the start of a round a commander picks one of the plans it is fond of, and
gives every bot a part in it: runners get the flag, the cover goes with them,
guards wait around the capture point, and lurkers hide until the flag gets
there, to come in from behind. What each part means changes with who has the
flag; the parts themselves stay, unless too few are left to play them.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence

from .orders import Job, Lane, Order, Stance
from .point_ground import Place, Route, go
from .situation import FlagState, Mate, Situation

RUN, COVER, GUARD, LURK = "run", "cover", "guard", "lurk"
# Who plays what, in order. The last one is repeated for everyone else.
PLANS: Dict[str, Sequence[str]] = {
    "fetch": (RUN, RUN, COVER),
    "convoy": (RUN, COVER),
    "split": (RUN, COVER, GUARD),
    "trap": (GUARD,),
    "lurk": (RUN, LURK, COVER),
    "cut off": (GUARD, RUN, COVER),  # holds the crossing first, and takes the flag when it is quiet
}
POSTS = (Place.POINT_OURS, Place.POINT_THEIRS, Place.POINT_BACK, Place.POINT_FRONT)
OUTNUMBERED = 2  # how many fewer are left before chasing the flag gives way to defending the point
CLOSE = 12.0  # metres from the point at which a carrier has as good as arrived


@dataclass(frozen=True)
class PointPersonality:
    name: str
    about: str
    plans: Mapping[str, float]  # how fond it is of each
    boldness: float = 0.5  # how often a bot keeps running rather than stopping to shoot
    escorts: int = 2  # how many stay with the carrier; the rest go ahead and clear the point
    hunters: int = 2  # how many go after an enemy with the flag; the rest wait at the point
    detours: float = 0.4  # how often it goes round by a side rather than through the middle
    patience: float = 0.5  # share of the round that a trap waits before someone gets the flag


POINT_PERSONALITIES = {p.name: p for p in (
    PointPersonality("Comet", "Gets the flag first, and thinks about the rest on the way.", {"fetch": 0.85, "split": 0.15},
                     boldness=0.9, escorts=1, hunters=4, detours=0.4),
    PointPersonality("Warden", "Lets you do the work. The point is already full of its bots.", {"trap": 0.85, "split": 0.15},
                     boldness=0.1, escorts=2, hunters=0, detours=0.4, patience=0.55),
    PointPersonality("Shade", "You counted four of them. Where is the fifth?", {"lurk": 1.0},
                     boldness=0.5, escorts=2, hunters=2, detours=0.6),
    PointPersonality("Convoy", "Everyone together, one street at a time.", {"convoy": 1.0},
                     boldness=0.3, escorts=4, hunters=3, detours=0.3),
    PointPersonality("Vulture", "Waits where your carrier has to pass, and picks up what is dropped.", {"cut off": 1.0},
                     boldness=0.3, escorts=2, hunters=3, detours=0.7),
    PointPersonality("Gambit", "Half of them fetch, half of them have already arrived.", {"split": 0.7, "lurk": 0.3},
                     boldness=0.6, escorts=1, hunters=2, detours=0.5),
    PointPersonality("Drifter", "Another plan every round, and none of them yours.", {plan: 1.0 for plan in PLANS}),
)}


class PointCommander:
    def __init__(self, personality: PointPersonality, seed: Optional[float] = None) -> None:
        self.personality, self.name = personality, personality.name
        self._dice = random.Random(random.random() if seed is None else seed)
        self.reset()

    def reset(self) -> None:
        self.plan = ""
        self._round: Optional[int] = None
        self._mood = self.personality
        self._scheme = ""
        self._parts: Dict[int, str] = {}
        self._stances: Dict[int, Stance] = {}
        self._there, self._back = Route.MIDDLE, None  # ways to the flag, and from it to the point

    # ---------- Planning ----------
    def _new_round(self, s: Situation) -> None:
        d, p = self._dice, self.personality
        self._mood = p if p.name != "Drifter" else replace(
            p, boldness=d.random(), escorts=d.randint(1, 4), hunters=d.randint(0, 4), detours=d.random(), patience=d.uniform(0.2, 0.7))
        self._scheme = d.choices(list(p.plans), list(p.plans.values()))[0]
        self._round = s.round
        roles = PLANS[self._scheme]
        # Those who react and aim best get the flag and lurk. Guards can take their time.
        bots = sorted(s.bots, key=lambda m: (-(m.skill.wits + m.skill.aim), m.pid))
        self._parts = {m.pid: roles[min(i, len(roles) - 1)] for i, m in enumerate(bots)}
        self._stances = {m.pid: Stance.RUSH if d.random() < self._mood.boldness else Stance.STEADY for m in bots}
        self._there = Route.OURS if d.random() < 0.5 + 0.5 * self._mood.detours else Route.MIDDLE
        self._back = None

    @staticmethod
    def _behind(s: Situation) -> bool:
        return sum(e.alive for e in s.enemies) - sum(m.alive for m in s.mates) >= OUTNUMBERED

    def _fall_back(self, bots: Sequence[Mate]) -> Dict[int, Order]:
        """Make the others come to us: they need the point, and we only need them to walk into it."""
        self.plan = f"{self._scheme}: lie in wait at the point"
        out: Dict[int, Order] = {}
        self._post(out, bots, Stance.AMBUSH)
        return out

    def _part(self, part: str, bots: Sequence[Mate]) -> List[Mate]:
        return [m for m in bots if self._parts.get(m.pid, COVER) == part]

    def decide(self, s: Situation) -> Dict[int, Order]:
        if s.round != self._round:
            self._new_round(s)
        bots = [m for m in s.bots if m.alive]
        if not bots:
            return {}
        if s.flag is FlagState.OURS:
            return self._bring_it(s, bots)
        self._back = None
        if s.flag is FlagState.THEIRS:
            return self._stop_them(s, bots)
        return self._get_it(s, bots)

    # ---------- Nobody has it ----------
    def _get_it(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        lying = s.flag is FlagState.LOOSE
        if self._behind(s) and s.time_left > 0.35:
            return self._fall_back(bots)
        waiting = self._scheme == "trap" and not lying and s.time_left > 1.0 - self._mood.patience
        runners = self._part(RUN, bots)
        if not runners and not waiting:
            runners = [min(bots, key=lambda m: math.dist(m.spot[:2], s.flag_spot[:2]))]
        if lying:  # whoever is next to it takes it
            nearest = min(bots, key=lambda m: math.dist(m.spot[:2], s.flag_spot[:2]))
            if nearest not in runners:
                runners.append(nearest)
        if self._scheme == "cut off" and not lying and s.time_left > 0.8:
            self.plan = "cut off: wait for them to pass"
            posts = (Place.CROSSING, Place.FLAG_FRONT, Place.THEIR_WAY_TO_FLAG, Place.POINT_FRONT)
            return {m.pid: go(posts[i % len(posts)], Stance.AMBUSH, self._there) for i, m in enumerate(bots)}
        self.plan = f"{self._scheme}: " + ("wait at the point" if waiting else "pick it up" if lying else "get the flag")
        out = {m.pid: Order(Job.TAKE, lane=Lane(int(self._there)), stance=self._stance(m)) for m in runners}
        for m in bots:
            if m.pid in out:
                continue
            part = self._parts.get(m.pid, COVER)
            if part == COVER:
                out[m.pid] = Order(Job.ESCORT, lane=Lane(int(self._there)), stance=self._stance(m))
            elif part == LURK:
                out[m.pid] = go(Place.OUR_WAY_TO_POINT, Stance.AMBUSH, Route.OURS)
        self._post(out, bots, Stance.AMBUSH)
        return out

    def _stance(self, m: Mate) -> Stance:
        return self._stances.get(m.pid, Stance.STEADY)

    @staticmethod
    def _post(out: Dict[int, Order], bots: Sequence[Mate], stance: Stance) -> None:
        """Spread everyone without an order around the capture point."""
        for i, m in enumerate(m for m in bots if m.pid not in out):
            out[m.pid] = go(POSTS[i % len(POSTS)], stance, Route.OURS)

    # ---------- We have it ----------
    def _bring_it(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        carrier = s.carrier
        if self._back is None:
            self._back = self._quiet_way(s) if self._dice.random() < self._mood.detours else Route.MIDDLE
        way, point = self._back, s.ground.point
        away = math.dist(carrier.spot[:2], point[:2])
        self.plan = f"{self._scheme}: " + ("hold the point" if s.capture_in is not None else f"bring it by {('our side', 'the middle', 'their side')[int(way)]}")
        out = {carrier.pid: Order(Job.TAKE, lane=Lane(int(way)), stance=Stance.RUSH)} if carrier.ours_to_order else {}
        for m in self._part(LURK, bots):
            if m.pid not in out:  # out of hiding when the others are about to get there
                out[m.pid] = go(Place.POINT_BACK, Stance.RUSH, Route.OURS) if away < 4 * CLOSE else go(Place.OUR_WAY_TO_POINT, Stance.AMBUSH, Route.OURS)
        if s.capture_in is None and away > CLOSE:
            others = sorted((m for m in bots if m.pid not in out and self._parts.get(m.pid) != GUARD),
                            key=lambda m: math.dist(m.spot[:2], carrier.spot[:2]))
            for i, m in enumerate(others):
                if i < self._mood.escorts:
                    out[m.pid] = Order(Job.ESCORT, lane=Lane(int(way)), stance=self._stance(m))
                else:
                    out[m.pid] = go(Place.POINT_FRONT, self._stance(m), way)
        self._post(out, bots, Stance.STEADY)
        return out

    def _quiet_way(self, s: Situation) -> Route:
        """Return the way to the point with the fewest enemies known to be on it."""
        def on(route: Route) -> int:
            reach = 0.2 * s.ground.length
            return sum((Route.OURS if e.spot[0] < -reach else Route.THEIRS if e.spot[0] > reach else Route.MIDDLE) is route for e in s.known_enemies(10.0))

        routes = [Route.OURS, Route.THEIRS, Route.MIDDLE]
        return min(routes, key=lambda r: (on(r), self._dice.random()))

    # ---------- They have it ----------
    def _stop_them(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        hunt = Order(Job.HUNT, lane=Lane(int(Route.MIDDLE)), stance=Stance.RUSH)
        if s.capture_in is not None:
            self.plan = f"{self._scheme}: stop the capture"
            return {m.pid: hunt for m in bots}
        near = math.dist(s.flag_spot[:2], s.ground.point[:2]) < 2 * CLOSE
        if self._behind(s) or near:  # they are about to walk into it, so keep still
            return self._fall_back(bots)
        self.plan = f"{self._scheme}: stop the carrier"
        theirs = sum(e.alive for e in s.enemies)
        hunters = self._mood.hunters + max(0, len(bots) - theirs)  # with more bots left there is less to fear
        free = sorted((m for m in bots if self._parts.get(m.pid) != GUARD), key=lambda m: math.dist(m.spot[:2], s.flag_spot[:2]))
        out = {m.pid: hunt for m in free[:hunters]}
        self._post(out, bots, Stance.AMBUSH)
        return out
