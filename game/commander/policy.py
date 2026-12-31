"""A commander that has learned what to do. It needs numpy only; training.net has the same network for training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .features import CLASSIC, Layout, View
from .orders import Job, Order
from .point_features import POINTS
from .situation import Situation
from .spot_features import SPOTS

FOLDER = Path(__file__).resolve().parents[2] / "configs" / "commanders"
EACH, TRUNK = 64, 128  # sizes of the network
LAYOUTS = {layout.version: layout for layout in (CLASSIC, POINTS, SPOTS)}
Weights = Dict[str, np.ndarray]


def layout_of(version: Optional[int]) -> Optional[Layout]:
    from .plans import LAYOUT

    return LAYOUT if version == LAYOUT.version else LAYOUTS.get(version)


def layers(layout: Layout) -> Dict[str, Tuple[int, int]]:
    """Return what goes into each layer and what comes out."""
    return {
        "mate1": (layout.mate, EACH), "mate2": (EACH, EACH), "enemy1": (layout.enemy, EACH), "enemy2": (EACH, EACH),
        "trunk1": (4 * EACH + layout.whole, TRUNK), "trunk2": (TRUNK, TRUNK), "bot1": (EACH + TRUNK, TRUNK), "orders": (TRUNK, layout.outputs),
        "value1": (TRUNK, EACH), "value": (EACH, 1), **layout.more,
    }


def _layer(w: Mapping[str, np.ndarray], name: str, x: np.ndarray) -> np.ndarray:
    return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _pool(rows: np.ndarray) -> List[np.ndarray]:
    if not len(rows):
        return [np.zeros(EACH, np.float32)] * 2
    return [rows.mean(axis=0), rows.max(axis=0)]


def run(w: Weights, view: View) -> Tuple[np.ndarray, float]:
    """Return the outputs for every bot to order, and how well the team seems to be doing."""
    mates = _relu(_layer(w, "mate2", _relu(_layer(w, "mate1", view.mates))))
    enemies = _relu(_layer(w, "enemy2", _relu(_layer(w, "enemy1", view.enemies))))
    trunk = _relu(_layer(w, "trunk1", np.concatenate(_pool(mates) + _pool(enemies) + [view.whole])))
    trunk = _relu(_layer(w, "trunk2", trunk))
    ours = mates[:len(view.pids)]
    bots = np.concatenate([ours, np.broadcast_to(trunk, (len(ours), TRUNK))], axis=1)
    outputs = _layer(w, "orders", _relu(_layer(w, "bot1", bots)))
    return outputs, float(_layer(w, "value", _relu(_layer(w, "value1", trunk)))[0])


def _log_shares(outputs: np.ndarray) -> np.ndarray:
    outputs = outputs - outputs.max(axis=-1, keepdims=True)
    return outputs - np.log(np.exp(outputs).sum(axis=-1, keepdims=True))


def choose(outputs: np.ndarray, may_keep: np.ndarray, dice: np.random.Generator, warmth: float = 1.0, layout: Layout = CLASSIC) -> Tuple[np.ndarray, np.ndarray]:
    """Pick an action for every bot, and return how likely each was (as a logarithm).

    Outputs that make no difference do not count: those that do not matter for the
    job, and everything else when the bot keeps the order it has.
    """
    actions = np.zeros((len(outputs), len(layout.heads)), np.int64)
    likely: Dict[str, np.ndarray] = {}
    for i, (name, part) in enumerate(layout.slices.items()):
        logs = _log_shares(outputs[:, part] / max(warmth, 1e-3))
        if name == "keep":
            logs = np.where(may_keep[:, None], logs, np.array([0.0, -np.inf]))
        noise = -np.log(-np.log(dice.random(logs.shape) * (1 - 2e-12) + 1e-12))
        actions[:, i] = np.argmax(logs + noise, axis=1)
        likely[name] = np.take_along_axis(logs, actions[:, i:i + 1], axis=1)[:, 0]
    rest = sum(np.where(np.isin(actions[:, 1], layout.matters[name]), part, 0.0) if name in layout.matters else part
               for name, part in likely.items() if name != "keep")
    return actions, likely["keep"] + np.where(actions[:, 0] == 1, 0.0, rest)


def save(path: Path, weights: Mapping[str, np.ndarray], about: Mapping[str, Any], layout: Layout = CLASSIC) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rest = {**about, "version": layout.version}
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, about=np.array(json.dumps(rest)), **{k: np.asarray(v, np.float32) for k, v in weights.items()})
    partial.replace(path)


def read(path: Path) -> Tuple[Weights, Dict[str, Any]]:
    """Return the weights in a file, whatever version they are for. To play, use ``load``."""
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files if k != "about"}, json.loads(str(data["about"]))


def load(path: Path) -> Tuple[Weights, Dict[str, Any]]:
    weights, about = read(path)
    layout = layout_of(about.get("version"))
    if layout is None:
        raise ValueError(f"{path} was trained for version {about.get('version')} of the commanders, and this game knows {', '.join(map(str, LAYOUTS))}")
    for name, (into, out) in layers(layout).items():
        if weights[f"{name}.weight"].shape != (out, into) or weights[f"{name}.bias"].shape != (out,):
            raise ValueError(f"{path}: {name} has the wrong shape")
    return weights, about


def learned(rounds: bool = False, side: str = "") -> Dict[str, Path]:
    """Return the learned commanders that come with the game, by name. Those for rounds are others.

    Where one team attacks, there are some for each ``side``, "attack" and "defend".
    """
    if side:
        return {p.stem: p for p in sorted((FOLDER / side).glob("*.npz"))}
    return {p.stem: p for p in sorted((FOLDER / "rounds" if rounds else FOLDER).glob("*.npz"))}


class PolicyCommander:
    """``warmth`` below 1 makes it choose what it likes best more often."""

    def __init__(self, name: str, weights: Weights, seed: Optional[int] = None, warmth: float = 1.0, mirror: Optional[bool] = None, about: str = "", layout: Layout = CLASSIC) -> None:
        self.name, self.plan, self.about = name, "", about
        self.weights, self.warmth, self.layout = weights, warmth, layout
        self._dice = np.random.default_rng(seed)
        self._always, self.mirror = mirror, bool(mirror)

    def reset(self) -> None:
        self.plan = ""
        # It learned from both, and it makes two matches in a row less alike.
        self.mirror = bool(self._dice.integers(2)) if self._always is None else self._always

    def look(self, situation: Situation) -> View:
        return self.layout.see(situation, self.mirror)

    def decide(self, situation: Situation) -> Dict[int, Order]:
        view = self.look(situation)
        if not view.pids:
            return {}
        current = {m.pid: m.order for m in situation.bots}
        outputs, value = run(self.weights, view)
        may_keep = np.array([current[pid] is not None for pid in view.pids])
        actions, likely = choose(outputs, may_keep, self._dice, self.warmth, self.layout)
        self.note(view, actions, likely, value)
        orders = {pid: self.layout.to_order(a, current[pid], self.mirror) for pid, a in zip(view.pids, actions)}
        self.plan = self.layout.describe(orders)
        return orders

    def note(self, view: View, actions: np.ndarray, likely: np.ndarray, value: float) -> None:
        """For training to keep a record."""


def command(name: str, weights: Weights, version: int, seed: Optional[int] = None, **more: Any) -> PolicyCommander:
    """Return the kind of commander that a network was made for."""
    from .plans import PlanCommander  # which are made from the one here
    from .spot_policy import SpotCommander

    layout = layout_of(version)
    kind = PlanCommander if "plan" in layout.more else SpotCommander if layout.more else PolicyCommander
    return kind(name, weights, seed, layout=layout, **more)
