"""Commanders that play by hand-written plans, each with a personality of its own.

With the flag free, a commander picks a plan it is fond of, gathers as many
bots as it likes to have, and goes. With the flag taken, it brings it home or
stops whoever has it, again in its own way.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Sequence, Set

from .orders import DEPTH_SHARES, Job, Lane, Order, Stance, depth_of, go
from .situation import FlagState, Mate, Situation

OUR_BASE, OUR_SIDE, MIDDLE, THEIR_SIDE, THEIR_BASE = range(5)
SIDES = (Lane.LEFT, Lane.RIGHT)
EVERY_LANE = (Lane.CENTRE, Lane.LEFT, Lane.RIGHT)
WAVE_SECONDS = 30.0  # before an attack that got nowhere is called off
RUN = 7.0  # metres a second


@dataclass(frozen=True)
class Personality:
    name: str
    about: str
    plans: Mapping[str, float]  # how fond it is of each plan
    group: int = 3  # bots to gather before attacking
    patience: float = 6.0  # seconds to wait for them
    takers: int = 2  # how many go for the flag itself
    escorts: int = 2
    hunters: int = 3
    sides: float = 0.5  # how often it goes round by a side rather than the middle
    boldness: float = 0.5  # how often it keeps running rather than stopping to shoot
    waits_for_escort: bool = False


PERSONALITIES = {p.name: p for p in (
    Personality("Blitz", "Everyone, everywhere, now.", {"rush": 1.0},
                group=1, patience=0.0, takers=5, escorts=1, hunters=5, sides=0.6, boldness=1.0),
    Personality("Hammer", "Gathers the whole team, then hits one lane with all of it.", {"storm": 1.0},
                group=5, patience=9.0, takers=2, escorts=4, hunters=3, sides=0.5, boldness=0.6),
    Personality("Pincer", "Two squads, two lanes, one moment.", {"pincer": 0.85, "storm": 0.15},
                group=4, patience=8.0, takers=2, escorts=2, hunters=3, sides=1.0, boldness=0.5),
    Personality("Spider", "Lets you take the flag. Has already picked where you will drop it.", {"trap": 0.8, "control": 0.2},
                group=3, patience=14.0, takers=1, escorts=2, hunters=1, sides=0.7, boldness=0.1),
    Personality("Shepherd", "Slow and safe. The carrier never walks alone.", {"control": 0.6, "storm": 0.4},
                group=4, patience=9.0, takers=1, escorts=4, hunters=2, sides=0.3, boldness=0.2, waits_for_escort=True),
    Personality("Ghost", "Makes a noise on one side and slips in on the other.", {"sneak": 1.0},
                group=2, patience=5.0, takers=1, escorts=1, hunters=2, sides=1.0, boldness=0.7),
    Personality("Maverick", "Even it does not know what comes next.",
                {"rush": 1, "storm": 1, "pincer": 1, "trap": 1, "control": 1, "sneak": 1}),
)}


@dataclass
class _Wave:
    """One attempt at the flag: gather, then go."""

    plan: str
    lane: Lane
    began: float
    gone_at: Optional[float] = None
    bots: Set[int] = field(default_factory=set)  # who went


class ScriptedCommander:
    def __init__(self, personality: Personality, seed: Optional[float] = None) -> None:
        self.personality, self.name = personality, personality.name
        self._dice = random.Random(random.random() if seed is None else seed)
        self.reset()

    def reset(self) -> None:
        self.plan = ""
        self._mood = self.personality
        self._wave: Optional[_Wave] = None
        self._home_lane: Optional[Lane] = None
        self._stances: Dict[int, Stance] = {}

    # ---------- Deciding ----------
    def decide(self, s: Situation) -> Dict[int, Order]:
        if s.flag is not FlagState.OURS:
            self._home_lane = None
        if s.flag is FlagState.OURS:
            self._wave = None
            return self._bring_it_home(s)
        if s.flag is FlagState.THEIRS:
            self._wave = None
            return self._stop_them(s)
        orders = self._get_the_flag(s)
        if s.flag_returns_in > 0.0:
            # Everyone will be waiting for it. One of those who go for it has something for them.
            taker = next((pid for pid, o in sorted(orders.items()) if o.job is Job.TAKE), None)
            if taker is not None:
                orders[taker] = replace(orders[taker], grenade=True)
        return orders

    def _stance(self) -> Stance:
        return Stance.RUSH if self._dice.random() < self._mood.boldness else Stance.STEADY

    @staticmethod
    def _nearest(bots: Sequence[Mate], spot: Sequence[float]) -> List[Mate]:
        return sorted(bots, key=lambda m: ((m.spot[0] - spot[0]) ** 2 + (m.spot[1] - spot[1]) ** 2, m.pid))

    # ---------- Nobody has it ----------
    def _new_wave(self, s: Situation) -> _Wave:
        if self.personality.name == "Maverick":
            d = self._dice
            self._mood = replace(
                self.personality, group=d.randint(1, 5), patience=d.uniform(2, 12), takers=d.randint(1, 3),
                escorts=d.randint(1, 4), hunters=d.randint(1, 5), sides=d.random(), boldness=d.random(),
            )
        plans = self._mood.plans
        plan = self._dice.choices(list(plans), weights=list(plans.values()))[0]
        lane = Lane.CENTRE
        if self._dice.random() < self._mood.sides:
            lane = s.quietest_lane(tuple(self._dice.sample(SIDES, 2)))
        return _Wave(plan, lane, s.now)

    def _get_the_flag(self, s: Situation) -> Dict[int, Order]:
        wave = self._wave
        if wave is not None and wave.gone_at is not None:
            left = sum(m.alive and m.pid in wave.bots for m in s.bots)
            if s.now - wave.gone_at > WAVE_SECONDS or left * 3 <= len(wave.bots):
                wave = None
        if wave is None:
            wave = self._wave = self._new_wave(s)
            self._stances = {}
        gather, attack = {
            "rush": (self._on_our_side, self._rush), "storm": (self._on_our_side, self._storm),
            "pincer": (self._on_both_sides, self._pincer), "sneak": (self._decoys, self._sneak),
            "control": (self._around_the_flag, self._storm), "trap": (self._trap, self._storm),
        }[wave.plan]
        waiting = gather(s, wave)
        if wave.gone_at is None:
            if not self._ready(s, wave, waiting):
                self.plan = f"{wave.plan}: gathering"
                return waiting
            wave.gone_at, wave.bots = s.now, {m.pid for m in s.bots if m.alive}
        self.plan = f"{wave.plan}: go"
        # Those who respawn meanwhile gather for the next one. A rush waits for nobody.
        team = [m for m in s.bots if m.alive and (m.pid in wave.bots or self._mood.group <= 1)]
        return {**waiting, **attack(s, wave, self._nearest(team, s.flag_spot))}

    def _ready(self, s: Situation, wave: _Wave, waiting: Mapping[int, Order]) -> bool:
        ground, living = s.ground, [m for m in s.bots if m.alive]
        if self._mood.group <= 1 or not living:
            return bool(living)
        close = max(7.0, 0.08 * ground.length)
        there = 0
        for m in living:
            x, y, _ = ground.centre(waiting[m.pid].place)
            there += (m.spot[0] - x) ** 2 + (m.spot[1] - y) ** 2 <= close * close
        deepest = max(DEPTH_SHARES[depth_of(waiting[m.pid].place)] for m in living)
        travel = deepest * ground.length * 1.2 / RUN
        if s.flag is FlagState.HOME and s.flag_returns_in > abs(0.5 - deepest) * ground.length / RUN:
            return False  # there is no flag to get yet
        return there >= min(self._mood.group, len(s.bots)) or s.now - wave.began > travel + self._mood.patience

    def _on_our_side(self, s: Situation, wave: _Wave) -> Dict[int, Order]:
        return {m.pid: go(OUR_SIDE, wave.lane) for m in s.bots}

    def _on_both_sides(self, s: Situation, wave: _Wave) -> Dict[int, Order]:
        return {m.pid: go(OUR_SIDE, SIDES[i % 2]) for i, m in enumerate(s.bots)}

    def _around_the_flag(self, s: Situation, wave: _Wave) -> Dict[int, Order]:
        return {m.pid: go(MIDDLE, EVERY_LANE[i % 3], Stance.STEADY) for i, m in enumerate(s.bots)}

    def _trap(self, s: Situation, wave: _Wave) -> Dict[int, Order]:
        posts = ((MIDDLE, Lane.LEFT), (MIDDLE, Lane.RIGHT), (THEIR_SIDE, wave.lane), (OUR_SIDE, Lane.CENTRE), (THEIR_SIDE, Lane.CENTRE))
        return {m.pid: go(*posts[i % len(posts)], Stance.AMBUSH) for i, m in enumerate(s.bots)}

    def _decoys(self, s: Situation, wave: _Wave) -> Dict[int, Order]:
        """One bot waits on the quiet side while the others make themselves seen."""
        loud = Lane.RIGHT if wave.lane is Lane.LEFT else Lane.LEFT
        order = {m.pid: go(MIDDLE, (loud, Lane.CENTRE)[i % 2], Stance.STEADY, by=loud) for i, m in enumerate(s.bots)}
        if s.bots:
            order[s.bots[-1].pid] = go(OUR_SIDE, wave.lane, Stance.AMBUSH)
        return order

    def _keep_stance(self, m: Mate) -> Stance:
        """Choose once in each attack, so that nobody dithers."""
        if m.pid not in self._stances:
            self._stances[m.pid] = self._stance()
        return self._stances[m.pid]

    def _rush(self, s: Situation, wave: _Wave, team: Sequence[Mate]) -> Dict[int, Order]:
        return {m.pid: Order(Job.TAKE, lane=Lane((m.pid + int(wave.began)) % 3), stance=self._keep_stance(m)) for m in team}

    def _storm(self, s: Situation, wave: _Wave, team: Sequence[Mate]) -> Dict[int, Order]:
        out = {}
        for i, m in enumerate(team):
            stance = self._keep_stance(m)
            if i < self._mood.takers:
                out[m.pid] = Order(Job.TAKE, lane=wave.lane, stance=stance)
            elif (i - self._mood.takers) % 2 == 0:
                out[m.pid] = Order(Job.ESCORT, lane=wave.lane, stance=stance)
            else:
                out[m.pid] = go(MIDDLE, wave.lane, Stance.STEADY)
        return out

    def _pincer(self, s: Situation, wave: _Wave, team: Sequence[Mate]) -> Dict[int, Order]:
        out, seen = {}, {lane: 0 for lane in SIDES}
        for m in team:
            lane = SIDES[[b.pid for b in s.bots].index(m.pid) % 2]
            first = seen[lane] == 0
            seen[lane] += 1
            out[m.pid] = Order(Job.TAKE, lane=lane, stance=self._keep_stance(m)) if first else go(MIDDLE, lane, self._keep_stance(m))
        return out

    def _sneak(self, s: Situation, wave: _Wave, team: Sequence[Mate]) -> Dict[int, Order]:
        out = {pid: order for pid, order in self._decoys(s, wave).items() if any(m.pid == pid for m in team)}
        runner = next((m for m in team if m.pid == s.bots[-1].pid), team[0] if team else None)
        if runner is not None:
            out[runner.pid] = Order(Job.TAKE, lane=wave.lane, stance=Stance.RUSH)
        return out

    # ---------- We have it ----------
    def _bring_it_home(self, s: Situation) -> Dict[int, Order]:
        carrier = s.carrier
        if self._home_lane is None:
            choices = EVERY_LANE if self._dice.random() > self._mood.sides else (*self._dice.sample(SIDES, 2), Lane.CENTRE)
            self._home_lane = s.quietest_lane(tuple(choices))
        lane = self._home_lane
        self.plan = "bring it home"
        out: Dict[int, Order] = {}
        others = [m for m in s.bots if m.pid != carrier.pid]
        for i, m in enumerate(self._nearest([m for m in others if m.alive], carrier.spot)):
            if i < self._mood.escorts:
                out[m.pid] = Order(Job.ESCORT, lane=lane, stance=self._keep_stance(m))
            else:  # hold them up behind the carrier
                out[m.pid] = go(MIDDLE, lane if i % 2 else Lane.CENTRE, Stance.STEADY)
        for m in others:  # those who respawn come to meet the carrier
            if not m.alive:
                out[m.pid] = go(OUR_SIDE, lane, Stance.STEADY)
        if carrier.ours_to_order:
            order = Order(Job.TAKE, lane=lane, stance=Stance.RUSH)
            if self._mood.waits_for_escort and self._alone(s, carrier) and carrier.spot[0] < 0.0:
                order = go(OUR_SIDE, lane, Stance.STEADY)
                self.plan = "wait for the escort"
            out[carrier.pid] = order
        return out

    @staticmethod
    def _alone(s: Situation, carrier: Mate) -> bool:
        """Return True if help is on its way but not there, and nobody is near who would mind the wait."""
        def near(spot, reach):
            return (spot[0] - carrier.spot[0]) ** 2 + (spot[1] - carrier.spot[1]) ** 2 < reach * reach

        helpers = [m for m in s.mates if m.alive and m.pid != carrier.pid]
        return bool(helpers) and not any(near(m.spot, 10.0) for m in helpers) and not any(near(e.spot, 25.0) for e in s.known_enemies())

    # ---------- They have it ----------
    def _stop_them(self, s: Situation) -> Dict[int, Order]:
        self.plan = "stop the carrier"
        out: Dict[int, Order] = {}
        living = self._nearest([m for m in s.bots if m.alive], s.flag_spot)
        waiting = Stance.AMBUSH if self._mood.boldness < 0.4 else Stance.STEADY
        for i, m in enumerate(living):
            ahead = m.spot[0] > s.flag_spot[0]  # between the carrier and their base
            if i < self._mood.hunters:
                out[m.pid] = Order(Job.HUNT, lane=Lane.CENTRE, stance=Stance.RUSH)
            elif ahead:
                out[m.pid] = go(THEIR_BASE, EVERY_LANE[i % 3], waiting)
            else:  # too late to catch up; be ready when it is dropped
                out[m.pid] = go(MIDDLE, EVERY_LANE[i % 3], Stance.STEADY)
        for m in s.bots:
            if not m.alive:
                out[m.pid] = go(OUR_SIDE, Lane.CENTRE)
        return out
