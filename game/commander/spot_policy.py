"""A learned commander that reads the map, and points at spots on it."""
from __future__ import annotations

from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from .features import View
from .orders import Order
from .point_features import _place
from .policy import PolicyCommander, Weights, _layer, _log_shares, _pool, _relu, choose
from .situation import Situation
from .spot_features import HEADS, KEY, NOWHERE, SPOTS, SpotView, moving
from .spots import SpotMap

_EYES, _PLACE = list(HEADS).index("eyes"), list(HEADS).index("place")
ROOT = KEY ** 0.5


class Reading(NamedTuple):
    """What the network made of a situation."""

    outputs: np.ndarray  # for every bot, as without a map
    value: float
    goto: np.ndarray  # how good each spot is for each bot, before its place is known
    eye: np.ndarray  # and each spot as something to watch, before it is known from where
    origin: np.ndarray  # what each spot adds to that as a place to watch from
    arms: Optional[np.ndarray] = None  # each blaster for each bot, for commanders that choose them
    gadgets: Optional[np.ndarray] = None  # the same
    lob: Optional[np.ndarray] = None  # each spot as a place for each bot to throw something to


def learn_map(w: Weights, spots: SpotMap, mirror: bool) -> np.ndarray:
    """Return what the network makes of each spot of an arena. That stays the same, so once is enough."""
    s = _relu(_layer(w, "map1", spots.told(mirror)))
    for n in "23":
        s = _relu(_layer(w, f"map{n}", s) + _layer(w, f"near{n}", spots.near @ s) + _layer(w, f"sight{n}", spots.sight @ s))
    return s


def read(w: Weights, view: SpotView, spots: SpotMap, known: np.ndarray, plan: Optional[Callable[[np.ndarray], int]] = None) -> Reading:
    """Run the network. ``plan`` picks the team's plan, if there is one, from what the network makes of the whole."""
    mates = _relu(_layer(w, "mate2", _relu(_layer(w, "mate1", view.mates))))
    enemies = _relu(_layer(w, "enemy2", _relu(_layer(w, "enemy1", view.enemies))))
    trunk = _relu(_layer(w, "trunk1", np.concatenate(_pool(mates) + _pool(enemies) + [view.whole])))
    trunk = _relu(_layer(w, "trunk2", trunk))
    changes = moving(spots, view.at, view.bound, view.foes, view.fresh, view.flags)
    here = _relu(_layer(w, "now", np.concatenate([known, changes], axis=1)))
    keys = _layer(w, "key", here)
    ours = mates[:len(view.pids)]
    way = spots.walk[view.at[:len(ours)]] / spots.length
    look, go, _ = w["pull.weight"][0]
    share = np.exp(_log_shares(_layer(w, "ask", ours) @ keys.T / ROOT + look * way))
    bots = _layer(w, "bot1", np.concatenate([ours, np.broadcast_to(trunk, (len(ours), len(trunk)))], axis=1))
    bots, says = bots + _layer(w, "told", share @ here), 0.0
    if plan is not None:
        number = plan(trunk)
        bots, says = bots + w["plan_in.weight"][:, number], w["plan_says.weight"][:, number]
    bots = _relu(bots)
    return Reading(
        _layer(w, "orders", bots) + says, float(_layer(w, "value", _relu(_layer(w, "value1", trunk)))[0]),
        _layer(w, "goto", bots) @ keys.T / ROOT + go * way, _layer(w, "eye", bots) @ keys.T / ROOT, _layer(w, "from", here) @ keys.T / ROOT,
        *(_layer(w, name, bots) if f"{name}.weight" in w else None for name in ("arm", "gadget")),
        _layer(w, "lob", bots) @ keys.T / ROOT if "lob.weight" in w else None,
    )


def point(w: Weights, reading: Reading, spots: SpotMap, actions: np.ndarray, mirror: bool, dice: np.random.Generator, warmth: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Pick a spot, and one to watch, to go with each bot's other choices. Returns them and how likely they were."""
    n, picks, likely = len(actions), [], []
    places = [_place(p, mirror) for p in actions[:, _PLACE]]
    goto = reading.goto + w["pull.weight"][0, 2] * spots.pull[places]

    def draw(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        logs = _log_shares(scores / max(warmth, 1e-3))
        pick = np.argmax(logs - np.log(-np.log(dice.random(logs.shape) * (1 - 2e-12) + 1e-12)), axis=1)
        return pick, logs[np.arange(n), pick]

    spot, sure = draw(goto)
    seen = spots.outlook[spot]
    some = seen.any(axis=1)
    watch, rest = draw(np.where(seen | ~some[:, None], reading.eye + reading.origin[spot], -1e9))
    picks, likely = [spot, np.where(some, watch, NOWHERE)], sure + np.where((actions[:, _EYES] == 1) & some, rest, 0.0)
    return np.stack(picks, axis=1), likely


class SpotCommander(PolicyCommander):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._known: Dict[Tuple[str, bool], np.ndarray] = {}

    def decide(self, situation: Situation) -> Dict[int, Order]:
        view = self.look(situation)
        if not view.pids:
            return {}
        spots, key = situation.ground.spots, (view.arena, self.mirror)
        if key not in self._known:
            self._known[key] = learn_map(self.weights, spots, self.mirror)
        current = {m.pid: m.order for m in situation.bots}
        made: List[float] = []

        def plan(trunk: np.ndarray) -> int:
            number, sure = self._make_plan(trunk)
            made.append(sure)
            return number

        reading = read(self.weights, view, spots, self._known[key], plan if "plan" in self.layout.more else None)
        may_keep = np.array([current[pid] is not None for pid in view.pids])
        actions, likely = choose(reading.outputs, may_keep, self._dice, self.warmth, self.layout)
        picks, sure = point(self.weights, reading, spots, actions, self.mirror, self._dice, self.warmth)
        going = (actions[:, 0] == 0) & (actions[:, 1] == int(SPOTS.matters["place"][0]))
        actions, likely = np.concatenate([actions, picks], axis=1), likely + np.where(going, sure, 0.0)
        if made:
            actions, likely = self._add_plan(actions, likely, made[0], view.pids, reading.arms, reading.gadgets)
            actions, likely = self._add_landing(actions, likely, view, reading.lob, spots)
        self.note(view, actions, likely, reading.value)
        orders = {pid: self.layout.to_order(a, current[pid], self.mirror, situation.now) for pid, a in zip(view.pids, actions)}
        self.plan = self.layout.describe(orders)
        return orders
