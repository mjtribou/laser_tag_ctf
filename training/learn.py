"""Learning from recorded matches: by imitation, and by trial and error (PPO)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator

import numpy as np
import torch

from .net import Batch, Net, judge


@dataclass
class Recipe:
    rate: float = 3e-4
    rounds: int = 4  # times over the same matches
    size: int = 512  # decisions at a time
    clip: float = 0.2
    openness: float = 0.004  # reward for keeping an open mind, for each bot
    value: float = 0.5
    enough: float = 0.03  # stop early once the network has changed this much


def _batches(data: Dict[str, np.ndarray], size: int) -> Iterator[Dict[str, torch.Tensor]]:
    tensors = {k: torch.from_numpy(v) for k, v in data.items()}
    n = len(data["whole"])
    for pick in torch.randperm(n).split(size):
        if len(pick) >= min(64, n):
            yield {k: v[pick] for k, v in tensors.items()}


def _look(net: Net, b: Dict[str, torch.Tensor]):
    outputs, values = net(Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"]))
    likely, choice = judge(outputs, b["actions"], b["may_keep"])
    return likely, choice, values


def imitate(net: Net, optimiser: torch.optim.Optimizer, data: Dict[str, np.ndarray], size: int = 512, train: bool = True) -> Dict[str, float]:
    """Go once over the matches, learning to give the same orders. Returns how surprised it was."""
    totals = []
    for b in _batches(data, size):
        with torch.set_grad_enabled(train):
            likely, _, values = _look(net, b)
            bots = b["is_bot"].float()
            surprise = -(likely * bots).sum() / bots.sum()
            miss = (values - b["returns"]).pow(2).mean()
        if train:
            optimiser.zero_grad()
            (surprise + 0.5 * miss).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
        totals.append((float(surprise.detach()), float(miss.detach())))
    surprise, miss = np.mean(totals, axis=0)
    return {"surprise": round(float(surprise), 4), "value_miss": round(float(miss), 4)}


def improve(net: Net, optimiser: torch.optim.Optimizer, data: Dict[str, np.ndarray], recipe: Recipe) -> Dict[str, float]:
    """Do more of what went better than expected, and less of what went worse."""
    gain = data["gain"]
    data = {**data, "gain": (gain - gain.mean()) / (gain.std() + 1e-6)}
    log: Dict[str, list] = {k: [] for k in ("policy", "value_miss", "openness", "change", "clipped")}
    done = 0
    for _ in range(recipe.rounds):
        for b in _batches(data, recipe.size):
            likely, choice, values = _look(net, b)
            bots = b["is_bot"].float()
            n = bots.sum()
            shift = likely - b["likely"]
            ratio = shift.exp()
            gain_ = b["gain"].unsqueeze(1)
            policy = -(torch.min(ratio * gain_, ratio.clamp(1 - recipe.clip, 1 + recipe.clip) * gain_) * bots).sum() / n
            miss = (values - b["returns"]).pow(2).mean()
            openness = (choice * bots).sum() / n
            optimiser.zero_grad()
            (policy + recipe.value * miss - recipe.openness * openness).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimiser.step()
            with torch.no_grad():
                log["change"].append(float((((ratio - 1) - shift) * bots).sum() / n))
                log["clipped"].append(float((((ratio - 1).abs() > recipe.clip) * bots).sum() / n))
            for k, v in (("policy", policy), ("value_miss", miss), ("openness", openness)):
                log[k].append(float(v.detach()))
        done += 1
        if np.mean(log["change"][-8:]) > recipe.enough:
            break
    spread = float(np.var(data["returns"]))
    out = {k: round(float(np.mean(v)), 4) for k, v in log.items()}
    return {**out, "rounds": done, "explained": round(1 - out["value_miss"] / max(spread, 1e-6), 3)}
