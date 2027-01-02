"""Gives a commander for rounds a map, and the finer orders that go with it.

    python -m training.upgrade configs/commanders/rounds/Viper.npz upgraded/Viper.npz

With --plans it also gets plans, a choice of blasters and gadgets, and says where those should land. That is what the game
needs of its own commanders, so those from before either can be brought up to date.

It plays almost as before: the new parts say nothing yet, and it mostly gives
the orders it used to. From there it can learn what they are good for.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Mapping

import numpy as np

from game.commander.desk import LIKED
from game.commander.features import Layout
from game.commander.point_features import POINTS
from game.commander.plans import AIM_NEAR, LAYOUT, PLANS, leanings
from game.commander.point_ground import Place
from game.commander.policy import layers, read, save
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
    if "plan.weight" in weights:  # or is up to date. From before there were several blasters, or gadgets, or it could say where they go. It picks at random until it has learned more
        return _wider(weights, to)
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


def _wider(weights: Mapping[str, np.ndarray], layout: Layout) -> Dict[str, np.ndarray]:
    """Make room for what a layout has more: new layers, and numbers that go into others. These come last, and count for nothing yet."""
    out = {k: np.array(v) for k, v in weights.items()}
    for name, (into, to) in layers(layout).items():
        w = np.zeros((to, into), np.float32)
        if f"{name}.weight" not in out:
            out[f"{name}.weight"], out[f"{name}.bias"] = w, np.zeros(to, np.float32)
        elif w.shape != out[f"{name}.weight"].shape:
            before = out[f"{name}.weight"]
            w[:before.shape[0], :before.shape[1]] = before
            out[f"{name}.weight"] = w
    if "aimed.weight" not in weights:
        out["aimed.weight"][0, 0] = AIM_NEAR
    return out


def _with_plans(weights: Mapping[str, np.ndarray], layout: Layout) -> Dict[str, np.ndarray]:
    out = _wider(weights, layout)
    out["plan.bias"][0], out["plan_says.weight"] = PLAN_NOTHING, leanings()
    return out


def with_likes(weights: Mapping[str, np.ndarray], part: str) -> Dict[str, np.ndarray]:
    """Have a commander who has yet to learn about gadgets pick those that suit its part."""
    return {**weights, "gadget.bias": np.log(np.array(LIKED[part], np.float32))}


def sharper(weights: Mapping[str, np.ndarray], warmth: float) -> Dict[str, np.ndarray]:
    """Return a network that chooses as this one does with that ``warmth``, so that it goes on learning from there."""
    out = {k: np.array(v) for k, v in weights.items()}
    for name in ("orders", "plan_says", "plan", "arm", "gadget", "goto", "eye", "from", "lob", "aimed"):
        for part in (f"{name}.weight", f"{name}.bias"):
            if part in out:
                out[part] /= warmth
    if "pull.weight" in out:
        out["pull.weight"][0, 1:] /= warmth  # the first is not about choosing, but about what it looks at
    return out


def for_side(weights: Mapping[str, np.ndarray], part: str, to: Layout = LAYOUT, plans: float = 0.5) -> Dict[str, np.ndarray]:
    """Return the network for one who only attacks or only defends, given plans if it had none.

    A team that agrees on one point does better than one where everyone picks
    for themselves, so ``plans`` makes having none less likely than elsewhere.
    Defenders wait on their own side, not in front of the other base.
    """
    out = with_likes(upgrade(weights, to=to), part)
    out["plan.bias"][0] = plans
    if part == "defend":
        says, wait = out["plan_says.weight"], PLANS.index("wait")
        ours, theirs = (to.slices["place"].start + int(Place[f"{whose}_BASE"]) for whose in ("OUR", "THEIR"))
        for a, b in ((ours, theirs), *((to.slices["place"].start + int(Place[f"FLAG_OURS_{end}"]), to.slices["place"].start + int(Place[f"POINT_BACK_{end}"])) for end in "AB"),
                     (to.slices["place"].start + int(Place["OUR_STREET"]), to.slices["place"].start + int(Place["THEIR_STREET"]))):
            says[[a, b], wait] = says[[b, a], wait]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("network", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plans", action="store_true", help="and let it make plans")
    parser.add_argument("--part", choices=sorted(LIKED), help="with --plans: what it does where one team attacks, for the gadgets that suit that")
    args = parser.parse_args()
    weights, about = read(args.network)
    to = LAYOUT if args.plans else SPOTS
    if not POINTS.version <= about["version"] < to.version:
        raise SystemExit("This commander cannot be upgraded to that")
    weights = upgrade(weights, to=to)
    save(args.out, with_likes(weights, args.part) if args.part and args.plans else weights, about, to)


if __name__ == "__main__":
    main()
