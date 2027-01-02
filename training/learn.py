"""Learning from recorded matches: by imitation, and by trial and error (PPO)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from game.commander.plans import PLAN_COLUMN

from .net import Batch, Choir, MapNet, Maps, Net, all_parameters, choir, judge, judge_spots
from .rewards import Style
from .rollout import join
from .taste import WELL_STAFFED, neglect, regret, staffing, taste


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
    duty: float = 0.0  # what it costs attackers to leave the flag lying with nobody sent for it, each time they decide, as with effort
    enough: float = 0.03  # stop early once the network has changed this much


def _batches(data: Dict[str, np.ndarray], size: int, device: Any = "cpu") -> Iterator[Dict[str, torch.Tensor]]:
    data = dict(data)
    maps = {k: torch.as_tensor(v, device=device) for k, v in data.pop("maps", {}).items()}  # the same for all
    tensors = {k: torch.as_tensor(v, device=device) for k, v in data.items()}
    n = len(data["whole"])
    for pick in torch.randperm(n).to(device).split(size):
        if len(pick) >= min(64, n):
            yield {**{k: v[pick] for k, v in tensors.items()}, **maps}


def _look(net: Net, b: Dict[str, torch.Tensor]):
    seen = Batch(b["mates"], b["is_mate"], b["enemies"], b["is_enemy"], b["whole"])
    if isinstance(net, MapNet):
        maps = Maps(*(b[name] for name in Maps._fields))
        reading = net.read(seen, maps, b["actions"][:, 0, PLAN_COLUMN] if "plan" in net.layout.more else None)
        return *judge_spots(net, reading, maps, b["actions"], b["may_keep"], b["mates"]), reading.values, reading.outputs
    outputs, values = net(seen)
    likely, choice = judge(outputs, b["actions"], b["may_keep"], net.layout)
    return likely, choice, values, outputs


def _look_together(net: Choir, b: Dict[str, torch.Tensor], maps: Dict[str, torch.Tensor]) -> List[Tuple[torch.Tensor, ...]]:
    """Return what _look does for each of those who sing in a choir."""
    count, many = len(b["which"]) // net.size, len(maps["facts"])
    whose = torch.arange(net.size, device=b["which"].device).repeat_interleave(count)
    found = _look(net, {**b, **{k: v.repeat(net.size, *[1] * (v.dim() - 1)) for k, v in maps.items()}, "which": b["which"] + many * whose})
    return list(zip(*(v.split(count) for v in found)))


def imitate(net: Net, optimiser: torch.optim.Optimizer, data: Dict[str, np.ndarray], size: int = 512, train: bool = True) -> Dict[str, float]:
    """Go once over the matches, learning to give the same orders. Returns how surprised it was.

    If the matches say which decisions to ``copy``, the others only teach it how good a situation is.
    """
    totals = []
    for b in _batches(data, size, next(net.parameters()).device):
        with torch.set_grad_enabled(train):
            likely, _, values, _ = _look(net, b)
            bots = b["is_bot"].float()
            if "copy" in b:
                bots = bots * b["copy"].unsqueeze(1)
            surprise = -(likely * bots).sum() / bots.sum().clamp(min=1.0)
            miss = (values - b["returns"]).pow(2).mean()
        if train:
            optimiser.zero_grad()
            (surprise + 0.5 * miss).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
        totals.append((float(surprise.detach()), float(miss.detach())))
    surprise, miss = np.mean(totals, axis=0)
    return {"surprise": round(float(surprise), 4), "value_miss": round(float(miss), 4)}


@dataclass
class Pupil:
    """A commander, and what it has to learn from."""

    net: Net
    data: Dict[str, np.ndarray]
    style: Optional[Style] = None
    indulge: float = 1.0
    attacks: bool = False  # so that the flag is its to fetch


def improve(net: Net, optimiser: torch.optim.Optimizer, data: Dict[str, np.ndarray], recipe: Recipe,
            style: Optional[Style] = None, indulge: float = 1.0) -> Dict[str, float]:
    """Do more of what went better than expected, and less of what went worse.

    ``indulge``, from 0 to 1, is how much it may lean towards its ``style``. That
    and staffing push only until there is plenty of it. Without that limit they
    took over: only the best bots ever got the flag, and commanders got weaker.
    """
    return improve_all([Pupil(net, data, style, indulge)], optimiser, recipe)[0]


def improve_all(pupils: Sequence[Pupil], optimiser: torch.optim.Optimizer, recipe: Recipe) -> List[Dict[str, float]]:
    """The same for several whose networks share weights: every step goes the way that suits them all."""
    prices, datas = [], []
    for p in pupils:
        gain = p.data["gain"]
        # What new orders cost is known when they are given. Taken from the reward it would be the
        # same on average, but next to the luck of winning and losing it takes too long to notice.
        prices.append(1.0 / max(0.1, float(gain.std())))  # as gains are counted below; usually they differ by about 0.5
        datas.append({**p.data, "gain": (gain - gain.mean()) / (gain.std() + 1e-6)})
    logs: List[Dict[str, list]] = [{k: [] for k in ("policy", "value_miss", "openness", "change", "clipped", "taste", "staffing", "neglect")} for _ in pupils]
    parameters, done, device = all_parameters([p.net for p in pupils]), 0, next(pupils[0].net.parameters()).device
    counts, all_ = [len(d["whole"]) for d in datas], join(datas)
    maps = {k: torch.as_tensor(v, device=device) for k, v in all_.pop("maps", {}).items()}
    rows, together = {k: torch.as_tensor(v, device=device) for k, v in all_.items()}, choir([p.net for p in pupils])
    for _ in range(recipe.rounds):
        picks = [(torch.randperm(n) + sum(counts[:i])).split(recipe.size) for i, n in enumerate(counts)]
        for some in zip(*([pick for pick in each if len(pick) >= min(64, n)] for each, n in zip(picks, counts))):
            b, sizes = {k: v[torch.cat(some).to(device)] for k, v in rows.items()}, [len(pick) for pick in some]
            batches = [{**dict(zip(b, parts)), **maps} for parts in zip(*(v.split(sizes) for v in b.values()))]
            if together is not None and len(set(sizes)) == 1:
                looks = _look_together(together, b, maps)
            else:
                looks = [_look(p.net, one) for p, one in zip(pupils, batches)]
            optimiser.zero_grad()
            (sum(_loss(p, one, look, price, recipe, log) for p, one, look, price, log in zip(pupils, batches, looks, prices, logs)) / len(pupils)).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 0.5)
            optimiser.step()
        done += 1
        if torch.stack([v for log in logs for v in log["change"][-8:]]).mean() > recipe.enough:
            break
    out = []
    logs = [{k: [x for x in torch.stack(v).tolist() if x == x] if v else [] for k, v in log.items()} for log in logs]  # all at once, as asking the graphics card for a number means waiting for it
    for p, log in zip(pupils, logs):
        spread, means = float(np.var(p.data["returns"])), {k: round(float(np.mean(v)), 4) for k, v in log.items() if v}
        out.append({**means, "rounds": done, "explained": round(1 - means["value_miss"] / max(spread, 1e-6), 3)})
    return out


def _loss(p: Pupil, b: Dict[str, torch.Tensor], look: Tuple[torch.Tensor, ...], price: float, recipe: Recipe, log: Dict[str, list]) -> torch.Tensor:
    net, style = p.net, p.style
    likely, choice, values, outputs = look
    bots = b["is_bot"].float()
    n = bots.sum()
    shift = likely - b["likely"]
    ratio = shift.exp()
    gain = b["gain"].unsqueeze(1)
    policy = -(torch.min(ratio * gain, ratio.clamp(1 - recipe.clip, 1 + recipe.clip) * gain) * bots).sum() / n
    miss = (values - b["returns"]).pow(2).mean()
    openness = (choice * bots).sum() / n
    liking = taste(outputs, b["is_bot"], style.likes, net.layout) if style else torch.zeros((), device=values.device)
    fresh = outputs[..., net.layout.slices["keep"]].softmax(-1)[..., 0]
    effort = price * recipe.effort * (fresh * b["may_keep"] * bots).sum() / n
    duty = torch.zeros((), device=values.device)
    if p.attacks:  # whether anyone is sent is known when orders are given, too
        left, loose = neglect(outputs, b["is_bot"], b["mates"], b["whole"], b["may_keep"], net.layout)
        duty = price * recipe.duty * (regret(left) * loose).sum() / n
        log["neglect"].append(((left * loose).sum() / loose.sum()).detach())  # not a number if it never does
    staffed = staffing(outputs, b["is_bot"], b["mates"], net.layout)
    with torch.no_grad():
        log["change"].append((((ratio - 1) - shift) * bots).sum() / n)
        log["clipped"].append((((ratio - 1).abs() > recipe.clip) * bots).sum() / n)
    for k, v in (("policy", policy), ("value_miss", miss), ("openness", openness), ("taste", liking), ("staffing", staffed)):
        log[k].append(v.detach())
    return (policy + effort + duty + recipe.value * miss - recipe.openness * openness - recipe.taste * p.indulge * liking.clamp(max=style.plenty if style else 0.0)
            - recipe.staffing * staffed.clamp(max=WELL_STAFFED))
