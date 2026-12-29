"""Learned commanders that make a plan for the team, stick to it for a while, and remember how earlier rounds went."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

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
PLAN_COLUMN, PLANNED_COLUMN = finer.WATCH_COLUMN + 1, finer.WATCH_COLUMN + 2  # of an action; the second is 1 for the first bot if the plan is new
WHOLE = finer.plain.WHOLE + NOTES + len(PLANS) + 1
PLAN_LAYERS = {"plan": (finer.HIDDEN, len(PLANS)), "plan_in": (len(PLANS), finer.HIDDEN), "plan_says": (len(PLANS), sum(finer.HEADS.values()))}

LAYOUT = Layout("rounds", 4, finer.HEADS, finer.MATE, finer.plain.ENEMY, WHOLE, finer.see, finer.to_order, finer.plain.to_action, finer.plain.describe,
                finer.MATTERS, only_alive=True, more={**finer.MAP_LAYERS, **PLAN_LAYERS})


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


class Notebook:
    """What a commander writes down about each round, from what its team got to see."""

    def __init__(self) -> None:
        self.rounds: List[np.ndarray] = []
        self._round, self._score = None, (0, 0)
        self._forget()

    def _forget(self) -> None:
        self._foes, self._ours, self._left = np.zeros(2), np.zeros(2), 1.0

    def write(self, s: Situation) -> None:
        if self._round is not None and s.round != self._round:
            won, lost = s.score[0] > self._score[0], s.score[1] > self._score[1]
            foes, ours = (v / max(1.0, v.sum()) for v in (self._foes, self._ours))
            self.rounds.append(np.array([*foes, *ours, won, lost, 1.0 - self._left, 1.0], np.float32))
            self._forget()
        self._round, self._score, self._left = s.round, s.score, s.time_left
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


class PlanCommander(SpotCommander):
    def reset(self) -> None:
        super().reset()
        self.notebook = Notebook()
        self._plan, self._since, self._when = 0, -1e9, None

    def look(self, situation: Situation) -> finer.SpotView:
        view = super().look(situation)
        self.notebook.write(situation)
        age = min(1.0, max(0.0, situation.now - self._since) / HOLD) if self._when is not None else 0.0
        current = np.zeros(len(PLANS) + 1, np.float32)
        if self._when is not None:
            current[self._plan], current[-1] = 1.0, age
        return replace(view, whole=np.concatenate([view.whole, self.notebook.numbers(self.mirror), current]))

    def decide(self, situation: Situation) -> Dict[int, Order]:
        moment = situation.round, tuple(state for state, _ in situation.flags), situation.capture_at
        self._new = moment != self._when or situation.now >= self._since + HOLD - 0.1
        orders = super().decide(situation)
        if orders:
            if self._new:
                self._since = situation.now
            self._when = moment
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

    def _add_plan(self, actions: np.ndarray, likely: np.ndarray, sure: float) -> Tuple[np.ndarray, np.ndarray]:
        more = np.zeros((len(actions), 2), actions.dtype)
        more[:, 0], more[0, 1] = self._plan, int(self._new)
        likely = likely.copy()
        likely[0] += sure
        return np.concatenate([actions, more], axis=1), likely
