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
from game.commander.policy import LAYOUTS, layers, load, save
from game.commander.spot_features import SPOTS

LOOK_NEARBY = (-2.0, 0.0, 1.0)  # look around close by, go anywhere, and stay with the place that was named
USUALLY = 3.0  # how much likelier than each other one the usual option of a new order is, as a logarithm


def usual_orders(layout: Layout = SPOTS) -> np.ndarray:
    """Return what the outputs start from, so that new orders are only given now and then."""
    out = np.zeros(layout.outputs, np.float32)
    for name in ("when", "eyes", "fire"):
        out[layout.slices[name].start] = USUALLY
    return out


def upgrade(weights: Mapping[str, np.ndarray], seed: int = 1) -> Dict[str, np.ndarray]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("network", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    weights, about = load(args.network)
    if LAYOUTS[about["version"]] is not POINTS:
        raise SystemExit("Only commanders for rounds without a map can be upgraded")
    save(args.out, upgrade(weights), about, SPOTS)


if __name__ == "__main__":
    main()
