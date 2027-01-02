"""Learned commanders that make a plan for the team, stick to it for a while, choose blasters, and remember how earlier rounds went."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from game.blasters import BLASTERS
from game.gadgets import GADGETS

from . import spot_features as finer
from .features import Layout
from .orders import Job, Lane, Order, Stance
from .point_ground import End, Place, end_of
from .policy import _layer, _log_shares
from .situation import FlagState, Situation
from .spot_policy import SpotCommander

PLANS = ("open", "go A", "go B", "both ends", "hold A", "hold B", "rush", "wait")
_SWAPPED = (0, 2, 1, 3, 5, 4, 6, 7)  # the same plans with the two ends swapped
HOLD = 8.0  # seconds that a plan lasts, unless a flag changes hands
NOTE = 8  # numbers about a round
NOTES = 2 * NOTE  # about the last one, and all of them together
FINER = len(PLANS) + 4 + 2 * len(GADGETS)  # more about a round: our plans, which points were tried and taken, and what the enemy threw near each
FINER_NOTES = 2 * FINER + len(PLANS)  # the same two, and how each plan has worked out
ARMS = len(BLASTERS)
NEVER = -1e9
PLAN_COLUMN, PLANNED_COLUMN = finer.WATCH_COLUMN + 1, finer.WATCH_COLUMN + 2  # of an action; the second is 1 for the first bot if the plan is new
ARM_COLUMN, ARMED_COLUMN = PLANNED_COLUMN + 1, PLANNED_COLUMN + 2  # the blaster for each bot, and 1 if it can still get one
LEFT_COLUMN, GADGET_COLUMN = ARMED_COLUMN + 1, ARMED_COLUMN + 2  # which blasters were left when it was its turn, as the sum of 1, 2 and 4, and its gadget
LAND_COLUMN, AIM_COLUMN = GADGET_COLUMN + 1, GADGET_COLUMN + 2  # the spot where its gadget should go off, and the one that the robot is going to; NOWHERE for none
AIM_NEAR = -25.0  # how much less they like to throw things an arena's length from where the robot is going, to begin with
WHOLE = finer.plain.WHOLE + NOTES + len(PLANS) + 1 + 2 * ARMS + 1 + 4 + FINER_NOTES  # after the plan is what the enemy had in earlier rounds, whether bots can still get blasters, our sensors and any smoke near both ends, and finer notes
MATE, ENEMY = finer.MATE + ARMS + len(GADGETS), finer.plain.ENEMY + ARMS
PLAN_LAYERS = {"arm": (finer.HIDDEN, ARMS), "gadget": (finer.HIDDEN, len(GADGETS)), "plan": (finer.HIDDEN, len(PLANS)), "lob": (finer.HIDDEN, finer.KEY), "aimed": (1, 1), "plan_in": (len(PLANS), finer.HIDDEN), "plan_says": (len(PLANS), sum(finer.HEADS.values()))}
READY = finer.plain.MATE - 3  # the number that says whether a mate has something to throw


def see(s: Situation, mirror: bool = False) -> finer.SpotView:
    """The same as spot_features.see, with everyone's blaster, and the gadgets of our own."""
    def which(robots: Sequence[Any]) -> np.ndarray:
        return np.array([[float(r.blaster == b) for b in BLASTERS] for r in robots], np.float32).reshape(len(robots), ARMS)

    view = finer.see(s, mirror)
    mates = sorted(s.mates, key=lambda m: (not (m.ours_to_order and m.alive), m.pid))  # as there
    gadgets = np.array([[float(m.gadget == g) for g in GADGETS] for m in mates], np.float32).reshape(len(mates), len(GADGETS))
    return replace(view, mates=np.concatenate([view.mates, which(mates), gadgets], axis=1), enemies=np.concatenate([view.enemies, which(s.enemies)], axis=1))


def to_order(action: Sequence[int], current: Optional[Order], mirror: bool = False, now: float = 0.0) -> Order:
    order = finer.to_order(action, current, mirror, now)
    if action[0] and current is not None:
        return order
    return replace(order, land=int(action[LAND_COLUMN])) if order.grenade and action[LAND_COLUMN] >= 0 else order


LAYOUT = Layout("rounds", 8, finer.HEADS, MATE, ENEMY, WHOLE, see, to_order, finer.plain.to_action, finer.plain.describe,
                finer.MATTERS, only_alive=True, more={**finer.MAP_LAYERS, **PLAN_LAYERS})


def lying_about(s: Situation, mirror: bool) -> np.ndarray:
    """Return how many of our sensors are nearer to each end, and how much smoke."""
    out = np.zeros(4, np.float32)
    for first, places in ((0, s.sensors), (2, s.smoke)):
        for spot in places:
            out[first + (int(s.ground.nearest_end(*spot[:2])) ^ int(mirror))] += 0.5
    return out


def leanings() -> np.ndarray:
    """Return what each plan makes likelier to begin with, for every output: a push, not a rule. Learning does the rest."""
    out = np.zeros((LAYOUT.outputs, len(PLANS)), np.float32)

    def push(plan: str, head: str, which: Any, by: float) -> None:
        out[LAYOUT.slices[head].start + int(which), PLANS.index(plan)] += by

    for end, other in ((End.A, End.B), (End.B, End.A)):
        push(f"go {end.name}", "end", int(end), 1.2)
        push(f"hold {end.name}", "end", int(end), 1.2)
        push(f"hold {end.name}", "job", Job.GO, 1.0)
        push(f"hold {end.name}", "stance", Stance.AMBUSH, 0.8)
        for p in Place:
            if end_of(p) is end:
                push(f"go {end.name}", "place", p, 1.0)
                push(f"hold {end.name}", "place", p, 1.5 if p.name.startswith("POINT") else 0.3)
            elif end_of(p) is other:
                push(f"go {end.name}", "place", p, -0.8)
                push(f"hold {end.name}", "place", p, -1.0)
    for lane in (Lane.LEFT, Lane.RIGHT):
        push("both ends", "lane", lane, 0.6)
    push("rush", "stance", Stance.RUSH, 1.0)
    push("rush", "job", Job.TAKE, 0.7)
    push("wait", "stance", Stance.AMBUSH, 0.8)
    push("wait", "job", Job.GO, 0.6)
    for p in ("OUR_BASE", "OUR_STREET", "FLAG_OURS_A", "FLAG_OURS_B"):
        push("wait", "place", Place[p], 0.8)
    return out


def _with_ends_swapped() -> np.ndarray:
    """Return where each of the finer notes is found when the two ends are swapped. Plans are as the commander sees them already."""
    first = len(PLANS)
    one = [*range(first), *(first + (i ^ 1) for i in range(FINER - first))]
    return np.array([*one, *(FINER + i for i in one), *range(2 * FINER, FINER_NOTES)])


_TURNED = _with_ends_swapped()


class Notebook:
    """What a commander writes down about each round, from what its team got to see."""

    def __init__(self) -> None:
        self.rounds: List[np.ndarray] = []
        self.finer: List[np.ndarray] = []  # the FINER numbers of each round
        self.worked: List[np.ndarray] = []  # the share of each plan, less than nothing if the round was lost
        self.faced: List[np.ndarray] = []  # the share of each blaster among the enemies seen in each round
        self._round, self._score = None, (0, 0)
        self._forget()

    def _forget(self) -> None:
        self._foes, self._ours, self._left = np.zeros(2), np.zeros(2), 1.0
        self._theirs: Dict[int, str] = {}
        self._plans, self._tried, self._thrown = np.zeros(len(PLANS)), np.zeros(2), np.zeros((len(GADGETS), 2))

    def planned(self, plan: int) -> None:
        """Write down which plan the team follows, each time it decides. It is as the commander sees it, who may swap the ends for a whole match."""
        self._plans[plan] += 1.0

    def write(self, s: Situation) -> None:
        if self._round is not None and s.round != self._round:
            won, lost = s.score[0] > self._score[0], s.score[1] > self._score[1]
            foes, ours = (v / max(1.0, v.sum()) for v in (self._foes, self._ours))
            self.rounds.append(np.array([*foes, *ours, won, lost, 1.0 - self._left, 1.0], np.float32))
            taken = [float(s.last_taken == end) for end in (End.A, End.B)]
            plans = self._plans / max(1.0, self._plans.sum())
            self.finer.append(np.array([*plans, *np.maximum(self._tried, taken), *taken, *np.minimum(0.5 * self._thrown, 2.0).ravel()], np.float32))
            self.worked.append((plans * (float(won) - float(lost))).astype(np.float32))
            have = list(self._theirs.values())
            self.faced.append(np.array([have.count(b) / max(1, len(have)) for b in BLASTERS], np.float32))
            self._forget()
        self._theirs.update({e.pid: e.blaster for e in s.enemies if e.blaster})
        self._round, self._score, self._left = s.round, s.score, s.time_left
        if s.capture_in is not None and s.capture_at is not None:
            self._tried[s.capture_at] = 1.0
        self._thrown[:] = 0.0  # those of this round are all still there
        for gadget, spot in s.noticed:
            self._thrown[GADGETS.index(gadget), s.ground.nearest_end(*spot[:2])] += 1.0
        for e in s.known_enemies(within=2.0):
            self._foes[s.ground.nearest_end(*e.spot[:2])] += 1.0
        for m in s.mates:
            if m.alive:
                self._ours[s.ground.nearest_end(*m.spot[:2])] += 1.0

    def numbers(self, mirror: bool) -> np.ndarray:
        if not self.rounds:
            return np.zeros(NOTES, np.float32)
        out = np.concatenate([self.rounds[-1], np.mean(self.rounds, axis=0)])
        return out[[1, 0, 3, 2, 4, 5, 6, 7, 9, 8, 11, 10, 12, 13, 14, 15]] if mirror else out

    def more(self, mirror: bool) -> np.ndarray:
        """Return the finer notes: about the last round, about all of them, and how each plan has worked out."""
        if not self.finer:
            return np.zeros(FINER_NOTES, np.float32)
        out = np.concatenate([self.finer[-1], np.mean(self.finer, axis=0), np.mean(self.worked, axis=0)])
        return out[_TURNED] if mirror else out

    def blasters(self) -> np.ndarray:
        """Return which ones the enemy had, in the last round and in all of them."""
        return np.concatenate([self.faced[-1], np.mean(self.faced, axis=0)]) if self.faced else np.zeros(2 * ARMS, np.float32)


class PlanCommander(SpotCommander):
    def reset(self) -> None:
        super().reset()
        self.arms: Dict[int, str] = {}  # the blaster for each bot, as last chosen
        self.gadgets: Dict[int, str] = {}
        self.notebook = Notebook()
        self._plan, self._since, self._when = 0, -1e9, None

    def forget(self) -> None:
        """Start with an empty notebook, as what went before has nothing to do with what follows."""
        self.notebook = Notebook()

    def look(self, situation: Situation) -> finer.SpotView:
        view = super().look(situation)
        self.notebook.write(situation)
        age = min(1.0, max(0.0, situation.now - self._since) / HOLD) if self._when is not None else 0.0
        current = np.zeros(len(PLANS) + 1, np.float32)
        if self._when is not None:
            current[self._plan], current[-1] = 1.0, age
        return replace(view, whole=np.concatenate([view.whole, self.notebook.numbers(self.mirror), current, self.notebook.blasters(), [np.float32(situation.arming)], lying_about(situation, self.mirror), self.notebook.more(self.mirror)]))

    def decide(self, situation: Situation) -> Dict[int, Order]:
        moment = situation.round, tuple(state for state, _ in situation.flags), situation.capture_at
        self._new = moment != self._when or situation.now >= self._since + HOLD - 0.1
        self._arming, self._left = situation.arming, situation.blasters_left
        self.arms, self.gadgets = {}, {}
        orders = super().decide(situation)
        if orders:
            if self._new:
                self._since = situation.now
            self._when = moment
            self.notebook.planned(self._plan)
            self.plan = f"{PLANS[_SWAPPED[self._plan] if self.mirror else self._plan]}: {self.plan}"
        return orders

    # ---------- What SpotCommander asks ----------
    def _make_plan(self, trunk: np.ndarray) -> Tuple[int, float]:
        """Return the plan, and how likely it was as a logarithm: 0 if it is not a new one."""
        if not self._new:
            return self._plan, 0.0
        logs = _log_shares(_layer(self.weights, "plan", trunk)[None] / max(self.warmth, 1e-3))[0]
        self._plan = int(np.argmax(logs - np.log(-np.log(self._dice.random(len(PLANS)) * (1 - 2e-12) + 1e-12))))
        return self._plan, float(logs[self._plan])

    def _add_plan(self, actions: np.ndarray, likely: np.ndarray, sure: float, pids: Sequence[int], arms: np.ndarray, gadgets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Add the plan, the blasters and the gadgets to what was chosen for each bot, and how likely they were."""
        more = np.zeros((len(actions), 6), actions.dtype)
        more[:, 0], more[0, 1] = self._plan, int(self._new)
        likely = likely.copy()
        likely[0] += sure
        if self._arming:
            # One after the other, as only so many can have the same.
            left = list(self._left) or [len(pids)] * ARMS
            luck = -np.log(-np.log(self._dice.random(arms.shape) * (1 - 2e-12) + 1e-12))
            for i, pid in enumerate(pids):
                some = np.array(left) > 0
                some = some if some.any() else np.ones(ARMS, bool)
                logs = _log_shares(np.where(some, arms[i], NEVER)[None] / max(self.warmth, 1e-3))[0]
                pick = int(np.argmax(logs + luck[i]))
                more[i, 2:5] = pick, 1, int(some @ (1 << np.arange(ARMS)))
                likely[i] += logs[pick]
                self.arms[pid] = BLASTERS[pick]
                left[pick] -= 1
            logs = _log_shares(gadgets / max(self.warmth, 1e-3))
            pick = np.argmax(logs - np.log(-np.log(self._dice.random(logs.shape) * (1 - 2e-12) + 1e-12)), axis=1)
            more[:, 5] = pick
            likely += logs[np.arange(len(pick)), pick]
            self.gadgets = {pid: GADGETS[i] for pid, i in zip(pids, pick)}
        return np.concatenate([actions, more], axis=1), likely

    def _add_landing(self, actions: np.ndarray, likely: np.ndarray, view: finer.SpotView, lob: np.ndarray, spots: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Add where each gadget that is to be thrown should go off: somewhere that this robot can throw it to."""
        n, column = len(actions), {name: i for i, name in enumerate(finer.HEADS)}
        job, end = actions[:, column["job"]], actions[:, column["end"]]
        newest = view.foes[int(np.argmax(view.fresh))] if len(view.foes) else finer.NOWHERE
        goal = np.select([job == int(Job.GO), job == int(Job.TAKE), job == int(Job.HUNT)], [actions[:, finer.SPOT_COLUMN], view.flags[np.minimum(end, 1)], np.full(n, newest)], finer.NOWHERE)
        can = spots.lands[view.mates[:n, -len(GADGETS):].argmax(axis=1), view.at[:n]]
        throws = (actions[:, 0] == 0) & (actions[:, column["grenade"]] == 1) & np.isin(job, finer.MATTERS["grenade"]) & can.any(axis=1) & (view.mates[:n, READY] > 0.99)
        scores = lob + self.weights["aimed.weight"][0, 0] * np.where(goal >= 0, 1.0, 0.0)[:, None] * spots.walk[goal] / spots.length
        logs = _log_shares(np.where(can | ~throws[:, None], scores, NEVER) / max(self.warmth, 1e-3))
        pick = np.argmax(logs - np.log(-np.log(self._dice.random(logs.shape) * (1 - 2e-12) + 1e-12)), axis=1)
        more = np.stack([np.where(throws, pick, finer.NOWHERE), goal], axis=1)
        return np.concatenate([actions, more], axis=1), likely + np.where(throws, logs[np.arange(n), pick], 0.0)
