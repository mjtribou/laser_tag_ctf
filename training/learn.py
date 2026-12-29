"""Learning from recorded matches: by imitation, and by trial and error (PPO)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

import numpy as np
import torch

from game.commander.plans import PLAN_COLUMN

from .net import Batch, MapNet, Maps, Net, judge, judge_spots
from .rewards import Style
from .taste import WELL_STAFFED, staffing, taste


@dataclass
class Recipe:
    rate: float = 3e-4
    rounds: int = 8  # times over the same matches
    size: int = 512  # decisions at a time
    clip: float = 0.2
    openness: float = 0.004  # reward for keeping an open mind, for each bot
    value: float = 0.5
    taste: float = 0.15  # how much a style matters; 0.02 is lost in the noise, 0.4 takes over
    staffing: float = 0.25  # how much it matters that the right bots do the right jobs
    effort: float = 0.01  # what it costs to give a bot another order, when winning a round is worth 1 and losing it as much less
    enough: float = 0.03  # stop early once the network has changed this much


def _batches(data: Dict[str, np.ndarray], size: int, device: Any = "cpu") -> Iterator[Dict[str, torch.Tensor]]:
    data = dict(data)
    maps = {k: torch.from_numpy(v).to(device) for k, v in data.pop("maps", {}).items()}  # the same for all
    tensors = {k: torch.from_numpy(v).to(device) for k, v in data.items()}
    n = len(data["whole"])
    for pick in torch.randperm(n).to(device).split(size):
        if len(pick) >= min(64, n):
            yield {**{k: v[pick] for k, v in tensors.items()}, **maps}


def _look(net: Net, b: Dict[str, torch.Tensor]):
    seen = Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"])
    if isinstance(net, MapNet):
        maps = Maps(*(b[name] for name in Maps._fields))
        reading = net.read(seen, maps, b["actions"][:, 0, PLAN_COLUMN] if "plan" in net.layout.more else None)
        return *judge_spots(net, reading, maps, b["actions"], b["may_keep"]), reading.values, reading.outputs
    outputs, values = net(seen)
    likely, choice = judge(outputs, b["actions"], b["may_keep"], net.layout)
    return likely, choice, values, outputs


def imitate(net: Net, optimiser: torch.optim.Optimizer, data: Dict[str, np.ndarray], size: int = 512, train: bool = True) -> Dict[str, float]:
    """Go once over the matches, learning to give the same orders. Returns how surprised it was."""
    totals = []
    for b in _batches(data, size, next(net.parameters()).device):
        with torch.set_grad_enabled(train):
            likely, _, values, _ = _look(net, b)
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


def improve(net: Net, optimiser: torch.optim.Optimizer, data: Dict[str, np.ndarray], recipe: Recipe,
            style: Optional[Style] = None, indulge: float = 1.0) -> Dict[str, float]:
    """Do more of what went better than expected, and less of what went worse.

    ``indulge``, from 0 to 1, is how much it may lean towards its ``style``. That
    and staffing push only until there is plenty of it. Without that limit they
    took over: only the best bots ever got the flag, and commanders got weaker.
    """
    gain = data["gain"]
    # What new orders cost is known when they are given. Taken from the reward it would be the
    # same on average, but next to the luck of winning and losing it takes too long to notice.
    price = recipe.effort / max(0.1, float(gain.std()))  # as gains are counted below; usually they differ by about 0.5
    data = {**data, "gain": (gain - gain.mean()) / (gain.std() + 1e-6)}
    log: Dict[str, list] = {k: [] for k in ("policy", "value_miss", "openness", "change", "clipped", "taste", "staffing")}
    done, device = 0, next(net.parameters()).device
    for _ in range(recipe.rounds):
        for b in _batches(data, recipe.size, device):
            likely, choice, values, outputs = _look(net, b)
            bots = b["is_bot"].float()
            n = bots.sum()
            shift = likely - b["likely"]
            ratio = shift.exp()
            gain_ = b["gain"].unsqueeze(1)
            policy = -(torch.min(ratio * gain_, ratio.clamp(1 - recipe.clip, 1 + recipe.clip) * gain_) * bots).sum() / n
            miss = (values - b["returns"]).pow(2).mean()
            openness = (choice * bots).sum() / n
            liking = taste(outputs, b["is_bot"], style.likes, net.layout) if style else torch.zeros((), device=device)
            fresh = outputs[..., net.layout.slices["keep"]].softmax(-1)[..., 0]
            effort = price * (fresh * b["may_keep"] * bots).sum() / n
            staffed = staffing(outputs, b["is_bot"], b["mates"], net.layout)
            optimiser.zero_grad()
            (policy + effort + recipe.value * miss - recipe.openness * openness - recipe.taste * indulge * liking.clamp(max=style.plenty if style else 0.0)
             - recipe.staffing * staffed.clamp(max=WELL_STAFFED)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimiser.step()
            with torch.no_grad():
                log["change"].append(float((((ratio - 1) - shift) * bots).sum() / n))
                log["clipped"].append(float((((ratio - 1).abs() > recipe.clip) * bots).sum() / n))
            for k, v in (("policy", policy), ("value_miss", miss), ("openness", openness), ("taste", liking), ("staffing", staffed)):
                log[k].append(float(v.detach()))
        done += 1
        if np.mean(log["change"][-8:]) > recipe.enough:
            break
    spread = float(np.var(data["returns"]))
    out = {k: round(float(np.mean(v)), 4) for k, v in log.items()}
    return {**out, "rounds": done, "explained": round(1 - out["value_miss"] / max(spread, 1e-6), 3)}
