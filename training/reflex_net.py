"""The network for what robots do by themselves in PyTorch, and how it learns. game/reflexes.py runs the same weights with numpy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from game.reflexes import IN_VIEW, LAYERS, LEANS, LISTS, PARTS, PLAIN, TRIGGERS_IN_USE, WHOM, Look, Move, Pace, Scene, Trigger, leanings, mirrored

ROWS = {"look": "looks", "move": "moves", "throw": "throws"}  # which of a scene's tables each list is about


class ReflexNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        scores = ("trigger", *PLAIN, *(name for name in LAYERS if name.endswith("_score")))
        for name, (into, out) in LAYERS.items():
            layer = nn.Linear(into, out)
            nn.init.orthogonal_(layer.weight, 0.01 if name in scores else 1.0 if name == "value" else 2 ** 0.5)
            nn.init.zeros_(layer.bias)
            setattr(self, name, layer)
        for name, many in LEANS.items():
            setattr(self, name, nn.Parameter(torch.zeros(many)))
        with torch.no_grad():
            for name, some in leanings().items():
                self.get_parameter(name).copy_(torch.from_numpy(some))

    @staticmethod
    def _pool(rows: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        mask = real.unsqueeze(-1)
        return torch.cat([(rows * mask).sum(-2) / mask.sum(-2).clamp(min=1), rows.masked_fill(~mask, 0.0).amax(-2)], -1)

    def _once(self, scene: Scene) -> Dict[str, torch.Tensor]:
        parts = [self.me(scene.me).relu(), *(self._pool(getattr(self, name)(getattr(scene, name)).relu(), getattr(scene, name)[..., -1] > 0.5) for name in ("mates", "foes"))]
        trunk = self.trunk2(self.trunk(torch.cat(parts, -1)).relu()).relu()

        def beside(name: str, rows: torch.Tensor) -> torch.Tensor:
            return getattr(self, name)(torch.cat([rows, trunk.unsqueeze(-2).expand(*rows.shape[:-1], -1)], -1)).relu()

        out = {name: getattr(self, f"{name}_score")(beside(name, rows)).squeeze(-1) + rows[..., :LEANS[f"{name}_lean"]] @ getattr(self, f"{name}_lean")
               for name in LISTS if (rows := getattr(scene, ROWS[name])).shape[-2]}
        foes = beside("target", scene.foes)
        out["target"] = self.target_score(foes).squeeze(-1) + scene.foes[..., WHOM] * self.target_lean
        out["trigger"] = self.trigger(foes)[..., :TRIGGERS_IN_USE]
        return {**out, **{name: getattr(self, name)(trunk) for name in PLAIN}, "value": self.value(self.value1(trunk).relu()).squeeze(-1)}

    def forward(self, scene: Scene) -> Dict[str, torch.Tensor]:
        """Return a score for everything that can be chosen, by part, and the value. Rows without a 1 at the end are padding."""
        one, other = self._once(scene), self._once(Scene(*(mirrored(name, rows) for name, rows in zip(Scene._fields, scene))))
        out = {name: (one[name] + other[name]) / 2 for name in one}
        for name in LISTS:
            if name in out:
                out[name] = out[name].masked_fill(getattr(scene, ROWS[name])[..., -1] < 0.5, -1e9)
        out["target"] = out["target"].masked_fill(scene.foes[..., IN_VIEW] < 0.5, -1e9)
        return out

    def judged(self, b: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return how likely each choice was, how open it was, and the value. A part that had no choice is -1."""
        scores = self(Scene(*(b[name].float() for name in Scene._fields)))
        likely = open_ = torch.zeros_like(scores["value"])
        for i, part in enumerate(PARTS):
            picked = b["picks"][:, i].long()
            if part not in scores or not (picked >= 0).any():
                continue
            there, at, logs = (picked >= 0).float(), picked.clamp(min=0)[:, None], scores[part]
            if part == "trigger":  # with whoever it is about
                whom = b["picks"][:, PARTS.index("target")].long().clamp(min=0)
                logs = logs.gather(1, whom[:, None, None].expand(-1, 1, logs.shape[-1]))[:, 0]
            logs = logs.log_softmax(-1)
            likely = likely + there * logs.gather(-1, at)[:, 0]
            open_ = open_ - there * (logs.exp() * logs.clamp(min=-50)).sum(-1)
        return likely, open_, scores["value"]

    def weights(self) -> Dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()}

    def set_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        self.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in weights.items()})


def chosen(data: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    """Return how many choices there are, and the share of each kind."""
    picks = {part: data["picks"][:, i] for i, part in enumerate(PARTS)}

    def shares(part: str, kinds: Any, some: np.ndarray) -> Dict[str, float]:
        return {k.name.lower(): round(float((some == k).mean()), 4) if len(some) else 0.0 for k in kinds}

    def listed(part: str) -> np.ndarray:
        there = np.flatnonzero(picks[part] >= 0)
        return data[ROWS[part]][there, picks[part][there], :LISTS[part]].argmax(-1)

    shot = np.flatnonzero(picks["target"] >= 0)
    several = shot[(data["foes"][shot][..., IN_VIEW] > 0.5).sum(-1) > 1]
    return {
        "choices": len(data["picks"]), "in_fights": int(data["busy"].sum()),
        "looks": shares("look", Look, listed("look")), "paces": shares("pace", Pace, picks["pace"][picks["pace"] >= 0]), "moves": shares("move", [m for m in Move if m is not Move.PEEK], listed("move")),
        "others": round(float((data["foes"][several, picks["target"][several], WHOM] < 0.5).mean()), 4) if len(several) else 0.0,  # shot at someone else than the rules would, if there was one
        "held": round(float((picks["trigger"][picks["trigger"] >= 0] == Trigger.HOLD).mean()), 4) if (picks["trigger"] >= 0).any() else 0.0,
    }


@dataclass
class ReflexRecipe:
    rate: float = 1e-3
    rounds: int = 4  # times over the same choices
    size: int = 4096
    clip: float = 0.2
    openness: float = 0.003
    value: float = 0.5
    enough: float = 0.02


def together(parts: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def improve(net: ReflexNet, optimiser: torch.optim.Optimizer, data: Mapping[str, np.ndarray], recipe: ReflexRecipe) -> Dict[str, Any]:
    """Do more of what went better than expected (PPO)."""
    device = next(net.parameters()).device
    gain = data["gain"].copy()
    for some in (data["busy"] > 0, data["busy"] == 0):  # fights are more eventful, but the rest counts as much
        if some.any():
            gain[some] = (gain[some] - gain[some].mean()) / (gain[some].std() + 1e-6)
    tensors = {k: torch.from_numpy(v).to(device) for k, v in {**data, "gain": gain}.items()}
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
    return {**out, "rounds": done, "explained": round(1 - out["value_miss"] / max(1e-6, float(data["returns"].var())), 3), **chosen(data)}
