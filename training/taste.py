"""How well a commander's orders suit its style, straight from the chances it gives them.

The style reward in training.rewards comes at the end of a long chain of luck:
next to winning and losing it is too faint to learn from. What a commander is
inclined to order, though, can be read off its network exactly, and nudged.
"""
from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
import torch

from game.commander.features import SLICES
from game.commander.orders import PLACES, Job, Lane, Stance, depth_of

_BACK = [p for p in range(PLACES) if depth_of(p) <= 1]
_FRONT = [p for p in range(PLACES) if depth_of(p) >= 3]


def inclinations(outputs: torch.Tensor, is_bot: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Return how much each decision's new orders lean towards the habits in training.rewards, from 0 to 1."""
    chance = {name: outputs[..., part].softmax(-1) for name, part in SLICES.items()}
    bots = is_bot.float()
    n = bots.sum(1).clamp(min=1)

    def share(p: torch.Tensor) -> torch.Tensor:
        return (p * bots).sum(1) / n

    go = chance["job"][..., int(Job.GO)]
    lanes = (chance["lane"] * bots.unsqueeze(-1)).sum(1) / n.unsqueeze(-1)
    return {
        "rush": share(chance["stance"][..., int(Stance.RUSH)]),
        "ambush": share(chance["stance"][..., int(Stance.AMBUSH)]),
        "together": lanes.pow(2).sum(-1),  # all by the same way
        "sides": share(1.0 - chance["lane"][..., int(Lane.CENTRE)]),
        "forward": share(go * chance["place"][..., _FRONT].sum(-1)),
        "guard": share(go * chance["place"][..., _BACK].sum(-1)),
        "escort": share(chance["job"][..., int(Job.ESCORT)]),
        "hunt": share(chance["job"][..., int(Job.HUNT)]),
        "steadfast": share(chance["keep"][..., 1]),
    }


def taste(outputs: torch.Tensor, is_bot: torch.Tensor, likes: Mapping[str, float]) -> torch.Tensor:
    """Return how much a commander with these likes would enjoy its own orders, at most 1."""
    leaning = inclinations(outputs, is_bot)
    total = sum(abs(v) for v in likes.values()) or 1.0
    return sum(like * leaning[habit].mean() for habit, like in likes.items()) / total


def head_start(weights: Mapping[str, np.ndarray], likes: Mapping[str, float], push: float = 1.5) -> Dict[str, np.ndarray]:
    """Return a copy of a network that is a little more inclined to what it likes.

    What a commander never tries it cannot learn to do well, so a style starts
    with a push, and learning sorts out when it pays.
    """
    out = {k: np.array(v) for k, v in weights.items()}
    bias = out["orders.bias"]

    def more(head: str, which, by: float) -> None:
        bias[SLICES[head].start + np.asarray(which)] += push * by

    for habit, like in likes.items():
        if habit in ("rush", "ambush"):
            more("stance", int(Stance[habit.upper()]), like)
        elif habit in ("escort", "hunt"):
            more("job", int(Job[habit.upper()]), like)
        elif habit in ("forward", "guard"):
            more("place", _FRONT if habit == "forward" else _BACK, like)
            more("job", int(Job.GO), like / 2)
        elif habit in ("sides", "together"):  # the centre is where everyone meets
            more("lane", int(Lane.CENTRE), -like if habit == "sides" else like)
        elif habit == "steadfast":
            more("keep", 1, like)
    return out
