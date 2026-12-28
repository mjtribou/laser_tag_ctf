"""How well a commander's orders suit its style, straight from the chances it gives them.

The style reward in training.rewards comes at the end of a long chain of luck:
next to winning and losing it is too faint to learn from. What a commander is
inclined to order, though, can be read off its network exactly, and nudged.
"""
from __future__ import annotations

from typing import Dict, Mapping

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
