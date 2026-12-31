"""Commanders that follow rules, for rounds with two flags, two capture points and no respawns.

At the start of a round a commander picks one of the plans it is fond of, and
gives every bot a part in it: runners get a flag, a second party goes for the
other one, the cover goes with the runners, guards wait at the capture points,
and lurkers hide near the point where nobody expects them. What each part means
changes with who has a flag; the parts themselves stay, unless too few are left
to play them.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Set

from game.blasters import BLASTERS, LONGSHOT, PULSE, SCATTER

from .orders import Job, Order, Stance
from .point_ground import End, Place, Route, at, flag_job, go
from .situation import FlagState, Mate, Situation, draw_blasters

RUN, OTHER, COVER, GUARD, LURK = "run", "other", "cover", "guard", "lurk"
# Who plays what, in order. The last one is repeated for everyone else.
PLANS: Dict[str, Sequence[str]] = {
    "fetch": (RUN, RUN, COVER),
    "convoy": (RUN, COVER),
    "both flags": (RUN, OTHER, COVER, OTHER, COVER),
    "split": (RUN, COVER, GUARD),
    "trap": (GUARD,),
    "lurk": (RUN, LURK, COVER),
    "cut off": (GUARD, RUN, COVER),  # waits by the flags first, and takes one when it is quiet
}
# How well each blaster suits a part, in the order of BLASTERS
SUITS = {RUN: (2.0, 1.5, 0.3), OTHER: (2.0, 1.5, 0.3), COVER: (2.0, 1.0, 1.0), GUARD: (1.0, 1.5, 1.5), LURK: (1.0, 2.0, 0.5)}
POSTS = ("POINT_OURS", "POINT_THEIRS", "POINT_BACK", "POINT_FRONT")
OUTNUMBERED = 2  # how many fewer are left before chasing a flag gives way to defending
CLOSE = 12.0  # metres from the point at which a carrier has as good as arrived


@dataclass(frozen=True)
class PointPersonality:
    name: str
    about: str
    plans: Mapping[str, float]  # how fond it is of each
    boldness: float = 0.5  # how often a bot keeps running rather than stopping to shoot
    escorts: int = 2  # how many stay with the carrier; the rest go ahead and clear the point
    hunters: int = 2  # how many go after an enemy with a flag; the rest wait where they think it is going
    detours: float = 0.4  # how often it goes round by a side rather than through the middle
    patience: float = 0.5  # share of the round that a trap waits before someone gets a flag
    cunning: float = 0.5  # how often it takes a flag to the far point, and shows itself at the near one
    hedge: int = 1  # how many guard the point that the enemy does not seem to be going to
    grenades: float = 0.4  # how often a bot sends one ahead to where it is going
    unity: float = 0.3  # how often those who go to the same place wait for each other
    arms: Mapping[str, float] = field(default_factory=dict)  # which blasters it likes more than others do, or less


POINT_PERSONALITIES = {p.name: p for p in (
    PointPersonality("Comet", "Takes the nearest flag to the nearest point, and shoots whatever is in between.", {"fetch": 1.0},
                     boldness=0.9, escorts=1, hunters=4, detours=0.1, cunning=0.0, hedge=0, grenades=0.0, unity=0.0, arms={PULSE: 2.0, LONGSHOT: 0.0}),
    PointPersonality("Warden", "Lets you do the work. Both points are already full of its bots.", {"trap": 0.85, "split": 0.15},
                     boldness=0.1, escorts=2, hunters=0, detours=0.4, patience=0.55, cunning=0.3, hedge=2, grenades=0.7, arms={LONGSHOT: 1.5}),
    PointPersonality("Shade", "You counted four of them. Where is the fifth?", {"lurk": 1.0},
                     boldness=0.5, escorts=2, hunters=2, detours=0.6, cunning=0.6, arms={SCATTER: 2.0}),
    PointPersonality("Convoy", "Everyone together, one street at a time.", {"convoy": 1.0},
                     boldness=0.3, escorts=4, hunters=3, detours=0.3, cunning=0.4, hedge=0, grenades=0.6, unity=1.0, arms={SCATTER: 1.5}),
    PointPersonality("Vulture", "Waits where your carrier has to pass, and then goes for the next flag.", {"cut off": 1.0},
                     boldness=0.3, escorts=2, hunters=3, detours=0.7, cunning=0.4, arms={LONGSHOT: 2.5}),
    PointPersonality("Gambit", "Goes for both flags at once, and decides later which one it wanted.", {"both flags": 0.8, "split": 0.2},
                     boldness=0.6, escorts=1, hunters=2, detours=0.5, cunning=0.5),
    PointPersonality("Jester", "All that noise at the near point? That was not the flag.", {"fetch": 0.5, "convoy": 0.5},
                     boldness=0.5, escorts=1, hunters=2, detours=0.6, cunning=1.0, grenades=0.8),
    PointPersonality("Drifter", "Another plan every round, and none of them yours.", {plan: 1.0 for plan in PLANS}),
)}


class PointCommander:
    def __init__(self, personality: PointPersonality, seed: Optional[float] = None) -> None:
        self.personality, self.name = personality, personality.name
        self._dice = random.Random(random.random() if seed is None else seed)
        self.reset()

    def reset(self) -> None:
        self.plan = ""
        self.arms: Dict[int, str] = {}  # the blaster for each bot
        self._round: Optional[int] = None
        self._mood = self.personality
        self._scheme = ""
        self._parts: Dict[int, str] = {}
        self._stances: Dict[int, Stance] = {}
        self._throwers: Set[int] = set()  # who sends grenades ahead
        self._united = False
        self._want = End.A  # the flag to get
        self._there, self._back = Route.MIDDLE, Route.MIDDLE  # ways to the flag, and from it to the point
        self._goal: Optional[End] = None  # the point to bring it to, once we have it

    # ---------- Planning ----------
    def _new_round(self, s: Situation) -> None:
        d, p = self._dice, self.personality
        self._mood = p if p.name != "Drifter" else replace(
            p, boldness=d.random(), escorts=d.randint(1, 4), hunters=d.randint(0, 4), detours=d.random(), patience=d.uniform(0.2, 0.7),
            cunning=d.random(), hedge=d.randint(0, 2), grenades=d.random(), unity=d.random(), arms={b: d.random() for b in BLASTERS})
        self._scheme = d.choices(list(p.plans), list(p.plans.values()))[0]
        self._round, self._goal = s.round, None
        roles = PLANS[self._scheme]
        # Those who react and aim best get the flag and lurk. Guards can take their time.
        bots = sorted(s.bots, key=lambda m: (-(m.skill.wits + m.skill.aim), m.pid))
        self._parts = {m.pid: roles[min(i, len(roles) - 1)] for i, m in enumerate(bots)}
        likes = [self._mood.arms.get(b, 1.0) for b in BLASTERS]
        self.arms = draw_blasters(d, {m.pid: [suits * like for suits, like in zip(SUITS[self._part(m)], likes)] for m in bots}, s.blasters_left)
        self._stances = {m.pid: Stance.RUSH if d.random() < self._mood.boldness else Stance.STEADY for m in bots}
        self._throwers = {m.pid for m in bots if d.random() < self._mood.grenades}
        self._united = d.random() < self._mood.unity
        self._want = d.choice(list(End))
        self._there = Route.OURS if d.random() < self._mood.detours else Route.MIDDLE

    def _part(self, m: Mate) -> str:
        return self._parts.get(m.pid, COVER)

    def _stance(self, m: Mate) -> Stance:
        return self._stances.get(m.pid, Stance.STEADY)

    def decide(self, s: Situation) -> Dict[int, Order]:
        if s.round != self._round:
            self._new_round(s)
        bots = [m for m in s.bots if m.alive]
        if not bots:
            return {}
        if s.flag is FlagState.OURS:
            return self._finish(s, self._bring_it(s, bots))
        self._goal = None
        if s.flag is FlagState.THEIRS:
            return self._stop_them(s, bots)
        return self._finish(s, self._get_one(s, bots))

    def _finish(self, s: Situation, orders: Dict[int, Order]) -> Dict[int, Order]:
        """Add who sends a grenade ahead, and who waits for whom. Those lying in wait do neither."""
        out = {}
        for pid, order in orders.items():
            attacks = order.stance is not Stance.AMBUSH and (s.ground.at_point(order.place) if order.job is Job.GO else order.job is Job.TAKE and s.flag is not FlagState.OURS)
            moves = attacks or (order.job is Job.TAKE and pid != getattr(s.carrier, "pid", None))
            out[pid] = replace(order, grenade=attacks and pid in self._throwers, together=moves and self._united)
        return out

    @staticmethod
    def _behind(s: Situation) -> bool:
        return sum(e.alive for e in s.enemies) - sum(m.alive for m in s.mates) >= OUTNUMBERED

    @staticmethod
    def _enemies_near(s: Situation, x: float, y: float, reach: float = 24.0) -> int:
        return sum(math.dist(e.spot[:2], (x, y)) < reach for e in s.known_enemies(10.0))

    @staticmethod
    def _post(out: Dict[int, Order], bots: Sequence[Mate], end: End, stance: Stance, by: Route = Route.OURS) -> None:
        """Spread everyone without an order around the capture point at an end."""
        for i, m in enumerate(m for m in bots if m.pid not in out):
            out[m.pid] = go(at(end, POSTS[i % len(POSTS)]), stance, by)

    def _spread(self, bots: Sequence[Mate]) -> Dict[int, Order]:
        """Wait at both points, half at each. The same half every time."""
        out: Dict[int, Order] = {}
        for end in End:
            half = [m for i, m in enumerate(sorted(bots, key=lambda m: m.pid)) if i % 2 == end]
            part: Dict[int, Order] = {}
            self._post(part, half, end, Stance.AMBUSH)
            out.update(part)
        return out

    # ---------- Nobody has one ----------
    def _get_one(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        lying = [End(i) for i, (state, _) in enumerate(s.flags) if state is FlagState.LOOSE]
        if self._behind(s) and s.time_left > 0.35:
            self.plan = f"{self._scheme}: lie in wait at both points"
            return self._spread(bots)
        if self._scheme == "trap" and not lying and s.time_left > 1.0 - self._mood.patience:
            self.plan = "trap: wait at both points"
            return self._spread(bots)
        if self._scheme == "cut off" and not lying and s.time_left > 0.8:
            self.plan = "cut off: wait for them by the flags"
            posts = [at(end, name) for name in ("FLAG_OURS", "POINT_FRONT") for end in End] + [Place["OUR_STREET"]]
            return {m.pid: go(posts[i % len(posts)], Stance.AMBUSH, self._there) for i, m in enumerate(bots)}
        if lying:
            # One that was dropped is worth having, unless they are all standing round it. Then the other is free.
            here = lying[0]
            x, y, _ = s.flags[here][1]
            ours = sum(math.dist(m.spot[:2], (x, y)) < 24.0 for m in bots)
            self._want = here.other if self._enemies_near(s, x, y) > ours and s.flags[here.other][0] is FlagState.HOME else here
        want = self._want
        spot = s.flags[want][1]
        self.plan = f"{self._scheme}: {'pick up' if want in lying else 'get'} flag {want.name}"
        if s.ground.flags_at_home:  # any will do, and the end is only where to bring it
            spot = min((at for _, at in s.flags), key=lambda at: min(math.dist(m.spot[:2], at[:2]) for m in bots))
            self.plan = f"{self._scheme}: get a flag to {want.name}"
        out: Dict[int, Order] = {}
        runners = [m for m in bots if self._part(m) == RUN] or [min(bots, key=lambda m: math.dist(m.spot[:2], spot[:2]))]
        if want in lying:  # whoever is next to it takes it
            nearest = min(bots, key=lambda m: math.dist(m.spot[:2], spot[:2]))
            if nearest not in runners:
                runners.append(nearest)
        for m in runners:
            out[m.pid] = flag_job(Job.TAKE, want, self._stance(m), self._there)
        for m in bots:
            if m.pid in out:
                continue
            part = self._part(m)
            if part == OTHER:
                out[m.pid] = flag_job(Job.TAKE, want.other, self._stance(m), self._there)
            elif part == COVER:
                out[m.pid] = flag_job(Job.ESCORT, want, self._stance(m), self._there)
            elif part == LURK:
                out[m.pid] = go(at(want.other, "OUR_WAY"), Stance.AMBUSH, Route.OURS)
        if len(out) < len(bots):  # guards
            self._post(out, bots, want, Stance.AMBUSH)
        return out

    # ---------- We have one ----------
    def _choose_goal(self, s: Situation, carrier: Mate) -> None:
        """Pick a point to bring the flag to, and a way there."""
        d, near = self._dice, s.ground.nearest_end(*carrier.spot[:2])
        crowd = {end: self._enemies_near(s, *s.ground.points[end][:2]) for end in End}
        if d.random() < self._mood.cunning or crowd[near] > crowd[near.other] + 1:
            self._goal = near.other
        else:
            self._goal = near
        routes = [Route.OURS, Route.THEIRS] if self._goal is not near else [Route.OURS, Route.THEIRS, Route.MIDDLE]
        self._back = min(routes, key=lambda r: (self._on(s, r), d.random())) if d.random() < self._mood.detours else Route.MIDDLE

    @staticmethod
    def _on(s: Situation, route: Route) -> int:
        """Return how many enemies are known to be on a way."""
        reach = 0.2 * s.ground.length
        return sum((Route.OURS if e.spot[0] < -reach else Route.THEIRS if e.spot[0] > reach else Route.MIDDLE) is route for e in s.known_enemies(10.0))

    def _bring_it(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        carrier = s.carrier
        if self._goal is None:
            self._choose_goal(s, carrier)
        if not carrier.ours_to_order:  # a person goes where they like
            self._goal = s.ground.nearest_end(*carrier.spot[:2])
        goal, way = self._goal, self._back
        away = math.dist(carrier.spot[:2], s.ground.points[goal][:2])
        if away > 3 * CLOSE and carrier.ours_to_order and self._mood.cunning > 0.0:
            # Turn round if the other one looks better by now.
            crowd = {end: self._enemies_near(s, *s.ground.points[end][:2]) for end in End}
            if crowd[goal] >= crowd[goal.other] + 2:
                goal = self._goal = goal.other
        self.plan = f"{self._scheme}: " + (f"hold point {goal.name}" if s.capture_in is not None else f"bring it to {goal.name} by {('our side', 'the middle', 'their side')[int(way)]}")
        out = {carrier.pid: flag_job(Job.TAKE, goal, Stance.RUSH, way)} if carrier.ours_to_order else {}
        for m in bots:
            if m.pid not in out and self._part(m) == LURK:  # out of hiding when the others are about to get there
                out[m.pid] = go(at(goal, "POINT_BACK"), Stance.RUSH, Route.OURS) if away < 4 * CLOSE else go(at(goal, "OUR_WAY"), Stance.AMBUSH, Route.OURS)
        if s.capture_in is None and away > CLOSE:
            others = sorted((m for m in bots if m.pid not in out and self._part(m) != GUARD), key=lambda m: math.dist(m.spot[:2], carrier.spot[:2]))
            show = goal is not s.ground.nearest_end(*carrier.spot[:2]) and self._mood.cunning > 0.5
            for i, m in enumerate(others):
                if i < self._mood.escorts:
                    out[m.pid] = flag_job(Job.ESCORT, goal, self._stance(m), way)
                elif show and i % 2:  # make them look the wrong way
                    out[m.pid] = go(at(goal.other, "POINT_FRONT"), Stance.STEADY, Route.MIDDLE)
                else:
                    out[m.pid] = go(at(goal, "POINT_FRONT"), self._stance(m), way)
        self._post(out, bots, goal, Stance.STEADY)
        return out

    # ---------- They have one ----------
    def _stop_them(self, s: Situation, bots: List[Mate]) -> Dict[int, Order]:
        if s.capture_in is not None:
            end = End(s.capture_at)
            self.plan = f"{self._scheme}: stop the capture at {end.name}"
            return {m.pid: flag_job(Job.HUNT, end) for m in bots}
        end = s.ground.nearest_end(*s.flag_spot[:2])
        theirs = sum(e.alive for e in s.enemies)
        hunters = 0 if self._behind(s) else self._mood.hunters + max(0, len(bots) - theirs)  # with more left there is less to fear
        self.plan = f"{self._scheme}: " + (f"stop them on the way to {end.name}" if hunters else f"expect them at {end.name}")
        free = sorted((m for m in bots if self._part(m) != GUARD), key=lambda m: math.dist(m.spot[:2], s.flag_spot[:2]))
        out = {m.pid: flag_job(Job.HUNT, end) for m in free[:hunters]}
        # Whoever is nearest to the other point keeps an eye on it, in case they are only pretending.
        rest = sorted((m for m in bots if m.pid not in out), key=lambda m: math.dist(m.spot[:2], s.ground.points[end.other][:2]))
        stay = min(self._mood.hedge, len(rest) - 1)
        for i, m in enumerate(rest[:max(0, stay)]):
            out[m.pid] = go(at(end.other, POSTS[i % len(POSTS)]), Stance.AMBUSH, Route.OURS)
        self._post(out, bots, end, Stance.AMBUSH, Route.MIDDLE)
        return out
