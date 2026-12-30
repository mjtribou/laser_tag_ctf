"""The fighters' network in PyTorch, and how it learns. game/fighter.py runs the same weights with numpy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from game.fighter import FOES, LAYERS, MOST, Look, Pace, Scene, mirrored

MATES = 7  # room for
SIZES = {"mates": MATES, "foes": FOES, "options": MOST}
USUALLY = 4.0  # how strongly a new one leans towards what the plain rules say: it does so 85% of the time


class FighterNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name, (into, out) in LAYERS.items():
            layer = nn.Linear(into, out)
            nn.init.orthogonal_(layer.weight, 0.01 if name in ("score", "pace") else 1.0 if name == "value" else 2 ** 0.5)
            nn.init.zeros_(layer.bias)
            setattr(self, name, layer)
        self.lean = nn.Parameter(torch.zeros(len(Look)))
        with torch.no_grad():
            self.lean[Look.USUAL] = USUALLY
            self.pace.bias[Pace.USUAL] = USUALLY

    @staticmethod
    def _pool(rows: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        mask = real.unsqueeze(-1)
        return torch.cat([(rows * mask).sum(-2) / mask.sum(-2).clamp(min=1), rows.masked_fill(~mask, 0.0).amax(-2)], -1)

    def _once(self, scene: Scene, real: Scene) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parts = [self.me(scene.me).relu(), self._pool(self.mates(scene.mates).relu(), real.mates), self._pool(self.foes(scene.foes).relu(), real.foes)]
        trunk = self.trunk2(self.trunk(torch.cat(parts, -1)).relu()).relu()
        options = torch.cat([scene.options, trunk.unsqueeze(-2).expand(*scene.options.shape[:-1], -1)], -1)
        scores = self.score(self.option(options).relu()).squeeze(-1) + scene.options[..., :len(Look)] @ self.lean
        return scores, self.pace(trunk), self.value(self.value1(trunk).relu()).squeeze(-1)

    def forward(self, scene: Scene, real: Scene) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a score for each option and each pace, and the value. ``real`` tells rows from padding."""
        other = Scene(*(mirrored(name, rows) for name, rows in zip(Scene._fields, scene)))
        scores, paces, values = ((a + b) / 2 for a, b in zip(self._once(scene, real), self._once(other, real)))
        return scores.masked_fill(~real.options, -1e9), paces, values

    def judged(self, b: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return how likely each choice was, how open it was, and the value."""
        scene = Scene(*(b[name].float() for name in Scene._fields))
        real = Scene(None, scene.mates[..., -1] > 0.5, scene.foes[..., -1] > 0.5, scene.options[..., :len(Look)].sum(-1) > 0.5)
        scores, paces, values = self(scene, real)
        look, pace, moving = scores.log_softmax(-1), paces.log_softmax(-1), b["moving"].float()
        likely = look.gather(-1, b["look"].long()[:, None])[:, 0] + moving * pace.gather(-1, b["pace"].long()[:, None])[:, 0]
        open_ = -(look.exp() * look.clamp(min=-50)).sum(-1) - moving * (pace.exp() * pace).sum(-1)
        return likely, open_, values

    @staticmethod
    def chosen(data: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        """Return how many choices there are, and the share of each kind."""
        n = len(data["look"])
        kinds = data["options"][np.arange(n), data["look"], :len(Look)].argmax(-1)
        moving = data["moving"] > 0
        return {"choices": n,
                "looks": {k.name.lower(): round(float((kinds == k).mean()), 3) for k in Look},
                "paces": {k.name.lower(): round(float((data["pace"][moving] == k).sum() / max(1, moving.sum())), 3) for k in Pace}}

    def weights(self) -> Dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}

    def set_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        self.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()})


@dataclass
class FighterRecipe:
    rate: float = 1e-3
    rounds: int = 4  # times over the same choices
    size: int = 4096
    clip: float = 0.2
    openness: float = 0.003
    value: float = 0.5
    enough: float = 0.02


def together(parts: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def improve_fighter(net: Any, optimiser: torch.optim.Optimizer, data: Mapping[str, np.ndarray], recipe: FighterRecipe) -> Dict[str, Any]:
    """Do more of what went better than expected (PPO). For a FighterNet or a DuelNet."""
    device = next(net.parameters()).device
    gain = data["gain"]
    tensors = {k: torch.from_numpy(v).to(device) for k, v in {**data, "gain": (gain - gain.mean()) / (gain.std() + 1e-6)}.items()}
    n, log, done = len(gain), {k: [] for k in ("change", "clipped", "value_miss", "openness")}, 0
    for _ in range(recipe.rounds):
        for pick in torch.randperm(n, device=device).split(recipe.size):
            if 4 * len(pick) < min(recipe.size, n):
                continue
            b = {k: v[pick] for k, v in tensors.items()}
            likely, open_, values = net.judged(b)
            shift = likely - b["likely"]
            ratio, gains = shift.exp(), b["gain"]
            policy = -torch.min(ratio * gains, ratio.clamp(1 - recipe.clip, 1 + recipe.clip) * gains).mean()
            miss = (values - b["returns"]).pow(2).mean()
            optimiser.zero_grad()
            (policy + recipe.value * miss - recipe.openness * open_.mean()).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimiser.step()
            for k, v in (("change", ((ratio - 1) - shift).mean()), ("clipped", ((ratio - 1).abs() > recipe.clip).float().mean()), ("value_miss", miss), ("openness", open_.mean())):
                log[k].append(float(v.detach()))
        done += 1
        if np.mean(log["change"][-8:]) > recipe.enough:
            break
    out = {k: round(float(np.mean(v)), 5) for k, v in log.items()}
    return {**out, "rounds": done, "explained": round(1 - out["value_miss"] / max(1e-6, float(data["returns"].var())), 3), **net.chosen(data)}
