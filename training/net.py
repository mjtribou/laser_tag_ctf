"""The commander's network in PyTorch, for training. game/commander/policy.py runs the same weights with numpy."""
from __future__ import annotations

from typing import Dict, Mapping, NamedTuple, Tuple

import numpy as np
import torch
from torch import nn

from game.commander.features import CLASSIC, Layout
from game.commander.orders import Job
from game.commander.policy import layers


class Batch(NamedTuple):
    mates: torch.Tensor  # decisions x robots x numbers, padded
    is_mate: torch.Tensor
    enemies: torch.Tensor
    is_enemy: torch.Tensor
    whole: torch.Tensor


class Net(nn.Module):
    def __init__(self, layout: Layout = CLASSIC) -> None:
        super().__init__()
        self.layout = layout
        for name, (into, out) in layers(layout).items():
            layer = nn.Linear(into, out)
            nn.init.orthogonal_(layer.weight, 0.01 if name == "orders" else 1.0 if name == "value" else 2 ** 0.5)
            nn.init.zeros_(layer.bias)
            setattr(self, name, layer)

    @staticmethod
    def _pool(rows: torch.Tensor, real: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = real.unsqueeze(-1)
        mean = (rows * mask).sum(1) / mask.sum(1).clamp(min=1)
        most = rows.masked_fill(~mask, 0.0).max(1).values  # rows are never negative
        return mean, most

    def forward(self, b: Batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the outputs for every robot, and the value of every decision."""
        mates = self.mate2(self.mate1(b.mates).relu()).relu()
        enemies = self.enemy2(self.enemy1(b.enemies).relu()).relu()
        trunk = self.trunk1(torch.cat([*self._pool(mates, b.is_mate), *self._pool(enemies, b.is_enemy), b.whole], -1)).relu()
        trunk = self.trunk2(trunk).relu()
        bots = torch.cat([mates, trunk.unsqueeze(1).expand(-1, mates.shape[1], -1)], -1)
        return self.orders(self.bot1(bots).relu()), self.value(self.value1(trunk).relu()).squeeze(-1)

    def weights(self) -> Dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}

    def set_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        self.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()})


def judge(outputs: torch.Tensor, actions: torch.Tensor, may_keep: torch.Tensor, layout: Layout = CLASSIC) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return how likely each bot's action was, and how open its choice, both as in policy.choose."""
    slices = layout.slices
    logs = {name: outputs[..., part].log_softmax(-1) for name, part in slices.items()}
    likely = {name: logs[name].gather(-1, actions[..., i:i + 1]).squeeze(-1) for i, name in enumerate(slices)}
    open_ = {name: -(lg.exp() * lg).sum(-1) for name, lg in logs.items()}
    keep = torch.where(may_keep, likely["keep"], torch.zeros_like(likely["keep"]))
    going = (actions[..., 1] == int(Job.GO)).float()
    rest = likely["job"] + likely["lane"] + likely["stance"] + going * likely["place"]
    if "end" in likely:
        rest = rest + (1 - going) * likely["end"]
    total = keep + (1 - actions[..., 0].float()) * rest
    p_new = torch.where(may_keep, logs["keep"][..., 0].exp(), torch.ones_like(keep))
    p_go = logs["job"][..., int(Job.GO)].exp()
    choice = open_["job"] + open_["lane"] + open_["stance"] + p_go * open_["place"]
    if "end" in open_:
        choice = choice + (1 - p_go) * open_["end"]
    return total, may_keep.float() * open_["keep"] + p_new * choice
