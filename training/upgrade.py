"""Gives a commander for rounds a map, and the finer orders that go with it.

    python -m training.upgrade configs/commanders/rounds/Viper.npz upgraded/Viper.npz

It plays almost as before: the new parts say nothing yet, and it mostly gives
the orders it used to. From there it can learn what they are good for.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping

import numpy as np

from game.commander.features import Layout
from game.commander.point_features import POINTS
from game.commander.plans import LAYOUT, PLAN_LAYERS, leanings
from game.commander.policy import layers, load, save
from game.commander.spot_features import SPOTS

LOOK_NEARBY = (-2.0, 0.0, 1.0)  # look around close by, go anywhere, and stay with the place that was named
PLAN_NOTHING = 2.0  # the same for having no plan in particular
USUALLY = 3.0  # how much likelier than each other one the usual option of a new order is, as a logarithm


def usual_orders(layout: Layout = SPOTS) -> np.ndarray:
    """Return what the outputs start from, so that new orders are only given now and then."""
    out = np.zeros(layout.outputs, np.float32)
    for name in ("when", "eyes", "fire"):
        out[layout.slices[name].start] = USUALLY
    return out


def upgrade(weights: Mapping[str, np.ndarray], seed: int = 1, to: Layout = SPOTS) -> Dict[str, np.ndarray]:
    """Return the network for a layout with more to it: SPOTS for one without a map, or for either the one with plans."""
    if to is not SPOTS:
        return _with_plans(weights if "map1.weight" in weights else upgrade(weights, seed), to)
    dice, old, out = np.random.default_rng(seed), layers(POINTS), {}
    for name, (into, to) in layers(SPOTS).items():
        w, b = np.zeros((to, into), np.float32), np.zeros(to, np.float32)
        if name in old:
            before, bias = weights[f"{name}.weight"], weights[f"{name}.bias"]
            w[:before.shape[0], :before.shape[1]], b[:len(bias)] = before, bias
        elif name not in ("told", "goto", "eye", "from", "pull"):
            size = max(into, to)
            w = (np.linalg.qr(dice.normal(size=(size, size)))[0][:to, :into] * 2 ** 0.5).astype(np.float32)
        out[f"{name}.weight"], out[f"{name}.bias"] = w, b
    out["pull.weight"][0] = LOOK_NEARBY
    out["orders.bias"] += usual_orders()
    return out


def _with_plans(weights: Mapping[str, np.ndarray], layout: Layout) -> Dict[str, np.ndarray]:
    out = {k: np.array(v) for k, v in weights.items()}
    for name, (into, to) in layers(layout).items():
        w = np.zeros((to, into), np.float32)
        if name in PLAN_LAYERS:
            out[f"{name}.weight"], out[f"{name}.bias"] = w, np.zeros(to, np.float32)
        elif w.shape != out[f"{name}.weight"].shape:  # new numbers come last, and count for nothing yet
            before = out[f"{name}.weight"]
            w[:before.shape[0], :before.shape[1]] = before
            out[f"{name}.weight"] = w
    out["plan.bias"][0], out["plan_says.weight"] = PLAN_NOTHING, leanings()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("network", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plans", action="store_true", help="and let it make plans")
    args = parser.parse_args()
    weights, about = load(args.network)
    to = LAYOUT if args.plans else SPOTS
    if not POINTS.version <= about["version"] < to.version:
        raise SystemExit("This commander cannot be upgraded to that")
    save(args.out, upgrade(weights, to=to), about, to)


if __name__ == "__main__":
    main()
