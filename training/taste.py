"""How well a commander's orders suit its style, straight from the chances it gives them.

The style reward in training.rewards comes at the end of a long chain of luck:
next to winning and losing it is too faint to learn from. What a commander is
inclined to order, though, can be read off its network exactly, and nudged.
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Tuple

import numpy as np
import torch

from game.commander.features import CLASSIC, SKILL, Layout
from game.commander.orders import PLACES, Job, Lane, Stance, depth_of
from game.commander.point_ground import End, Place, end_of
from game.commander.situation import FlagState

_AHEAD = [Place["THEIR_STREET"], Place["THEIR_BASE"], *(p for p in Place if p.name.startswith(("FLAG_THEIRS", "POINT_THEIRS", "THEIR_WAY")))]
# Places at the back and in front, by layout
_BACK = {"classic": [p for p in range(PLACES) if depth_of(p) <= 1], "rounds": [int(p) for p in Place if p.name.startswith("POINT")]}
_FRONT = {"classic": [p for p in range(PLACES) if depth_of(p) >= 3], "rounds": [int(p) for p in _AHEAD]}
_AT = [[int(p) for p in Place if end_of(p) is end] for end in End]


def inclinations(outputs: torch.Tensor, is_bot: torch.Tensor, layout: Layout = CLASSIC) -> Dict[str, torch.Tensor]:
    """Return how much each decision's new orders lean towards the habits in training.rewards, from 0 to 1."""
    chance = {name: outputs[..., part].softmax(-1) for name, part in layout.slices.items()}
    bots = is_bot.float()
    n = bots.sum(1).clamp(min=1)

    def share(p: torch.Tensor) -> torch.Tensor:
        return (p * bots).sum(1) / n

    go = chance["job"][..., int(Job.GO)]
    lanes = (chance["lane"] * bots.unsqueeze(-1)).sum(1) / n.unsqueeze(-1)
    apart = torch.zeros_like(lanes[..., 0])
    if "end" in chance:  # how evenly they are divided between the two ends
        to = [go * chance["place"][..., _AT[end]].sum(-1) + (1 - go) * chance["end"][..., end] for end in (0, 1)]
        apart = 2.0 * torch.minimum(share(to[0]), share(to[1]))
    return {
        "rush": share(chance["stance"][..., int(Stance.RUSH)]),
        "ambush": share(chance["stance"][..., int(Stance.AMBUSH)]),
        "together": lanes.pow(2).sum(-1) * (1.0 - 0.5 * apart),  # all by the same way, to the same end
        "apart": apart,
        "sides": share(1.0 - chance["lane"][..., int(Lane.CENTRE)]),
        "forward": share(go * chance["place"][..., _FRONT[layout.name]].sum(-1)),
        "guard": share(go * chance["place"][..., _BACK[layout.name]].sum(-1)),
        "escort": share(chance["job"][..., int(Job.ESCORT)]),
        "hunt": share(chance["job"][..., int(Job.HUNT)]),
        "steadfast": share(chance["keep"][..., 1]),
    }


def taste(outputs: torch.Tensor, is_bot: torch.Tensor, likes: Mapping[str, float], layout: Layout = CLASSIC) -> torch.Tensor:
    """Return how much a commander with these likes would enjoy its own orders, at most 1."""
    leaning = inclinations(outputs, is_bot, layout)
    total = sum(abs(v) for v in likes.values()) or 1.0
    return sum(like * leaning[habit].mean() for habit, like in likes.items()) / total


# Who should do what. The same commander played itself, one side giving each job to its best
# bots and the other to its worst: best on it won 62% for rushing, 57% for taking the flag and
# 41% for holding places ahead, +-4. Hunting made no difference.
STAFFING = {"classic": {"rush": 1.0, "flag": 0.6, "forward": -0.7}, "rounds": {"rush": 1.0, "flag": 0.6}}
WELL_STAFFED = 0.2  # of about 0.8 at most


def staffing(outputs: torch.Tensor, is_bot: torch.Tensor, mates: torch.Tensor, layout: Layout = CLASSIC) -> torch.Tensor:
    """Return how well new orders go to the bots suited to them; 0 if skill makes no difference.

    Everyone shares the reward, so who did the right thing takes very long to
    find out by trial and error.
    """
    bots = is_bot.float()
    n = bots.sum(1, keepdim=True).clamp(min=1)
    skill = mates[..., SKILL].mean(-1)
    better = ((skill - (skill * bots).sum(1, keepdim=True) / n) / 0.2).clamp(-2, 2) * bots
    chance = {name: outputs[..., layout.slices[name]].softmax(-1) for name in ("job", "place", "stance")}
    ahead = [p for p in range(PLACES) if depth_of(p) >= 2]  # only counts in the classic game
    doing = {
        "rush": chance["stance"][..., int(Stance.RUSH)],
        "flag": chance["job"][..., int(Job.TAKE)],
        "forward": chance["job"][..., int(Job.GO)] * chance["place"][..., ahead].sum(-1),
    }
    return sum(by * ((doing[what] * better).sum(1, keepdim=True) / n).mean() for what, by in STAFFING[layout.name].items())


# In point_features.see: how far each robot is from the flag, in halves of the arena's length, and whether its order is to get it
_FLAG_AWAY, _TOLD_TO_TAKE = 5, 17 + int(Job.TAKE)
RARE = 0.02  # below this it makes no difference any more how unlikely it is that someone goes
CLOSE_BY = 0.25  # of those halves, further than the closest one: about 16 m


def neglect(outputs: torch.Tensor, is_bot: torch.Tensor, mates: torch.Tensor, whole: torch.Tensor, may_keep: torch.Tensor, layout: Layout) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return for each decision how likely it is that nobody goes for the flag, and whether it lies about.

    The closest robot counts in full and others less, the further away they are.
    """
    part = layout.slices
    fresh = torch.where(may_keep, outputs[..., part["keep"]].softmax(-1)[..., 0], torch.ones_like(outputs[..., 0]))
    take = fresh * outputs[..., part["job"]].softmax(-1)[..., int(Job.TAKE)] + (1.0 - fresh) * mates[..., _TOLD_TO_TAKE]
    away = mates[..., _FLAG_AWAY].masked_fill(~is_bot, 1e3)
    close = torch.exp(-(away - away.min(1, keepdim=True).values) / CLOSE_BY) * is_bot
    return (1.0 - take * close).prod(1), whole[:, int(FlagState.LOOSE)] * is_bot.any(1)


def regret(left: torch.Tensor) -> torch.Tensor:
    """Return what leaving the flag costs, from 0 to 1, for how likely that is. What is hardly ever tried needs the strongest push."""
    return torch.log(1.0 - left + RARE).clamp(max=0.0) / math.log(RARE)


def head_start(weights: Mapping[str, np.ndarray], likes: Mapping[str, float], push: float = 1.5, layout: Layout = CLASSIC) -> Dict[str, np.ndarray]:
    """Return a copy of a network that is a little more inclined to what it likes.

    What a commander never tries it cannot learn to do well, so a style starts
    with a push, and learning sorts out when it pays.
    """
    out = {k: np.array(v) for k, v in weights.items()}
    bias = out["orders.bias"]

    def more(head: str, which, by: float) -> None:
        bias[layout.slices[head].start + np.asarray(which)] += push * by

    for habit, like in likes.items():
        if habit in ("rush", "ambush"):
            more("stance", int(Stance[habit.upper()]), like)
        elif habit in ("escort", "hunt"):
            more("job", int(Job[habit.upper()]), like)
        elif habit in ("forward", "guard"):
            more("place", (_FRONT if habit == "forward" else _BACK)[layout.name], like)
            more("job", int(Job.GO), like / 2)
        elif habit in ("sides", "together"):  # the centre is where everyone meets
            more("lane", int(Lane.CENTRE), -like if habit == "sides" else like)
        elif habit == "steadfast":
            more("keep", 1, like)
    return out
