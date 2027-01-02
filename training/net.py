"""The commander's network in PyTorch, for training. game/commander/policy.py runs the same weights with numpy."""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from game.commander.features import CLASSIC, Layout
from game.commander.orders import Job
from game.commander.plans import AIM_COLUMN, AIM_NEAR, ARM_COLUMN, ARMED_COLUMN, ARMS, GADGET_COLUMN, LAND_COLUMN, LEFT_COLUMN, NEVER, PLAN_COLUMN, PLANNED_COLUMN, READY, leanings
from game.commander.policy import layers
from game.gadgets import GADGETS
from game.commander.spot_features import KEY, SPOT_COLUMN, SPOTS, WATCH_COLUMN

from .upgrade import LOOK_NEARBY, PLAN_NOTHING, usual_orders

ROOT = KEY ** 0.5
OPEN_SPOTS = 0.3  # how much an open mind about spots counts next to one about orders: there are far more of them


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


def share(nets: Sequence[Net]) -> None:
    """Have several networks use the weights of the first one, from now on. What each adds to them, its biases, stays its own.

    A bias is the same whatever is going on, so that is where a commander's
    style is, and what they have in common they learn from all their matches.
    Each can still be saved, and played with, like any other network.
    """
    for net in nets[1:]:
        for (_, first), (_, layer) in zip(nets[0].named_children(), net.named_children()):
            layer.weight = first.weight


def shared(weights: Sequence[Mapping[str, np.ndarray]]) -> bool:
    """Return whether these are of networks that share."""
    return all(np.array_equal(w[k], weights[0][k]) for w in weights[1:] for k in w if k.endswith(".weight"))


def all_parameters(nets: Sequence[Net]) -> List[nn.Parameter]:
    """Return the parameters of several networks, those that they share only once."""
    return list(dict.fromkeys(p for net in nets for p in net.parameters()))


@lru_cache(maxsize=None)
def _among(some: Tuple[int, ...], many: int, device: torch.device) -> torch.Tensor:
    """Return 1 for some numbers and 0 for the others. Kept, as sending a list to the graphics card takes as long as a lot of sums there."""
    return torch.tensor([float(i in some) for i in range(many)], device=device)


def judge(outputs: torch.Tensor, actions: torch.Tensor, may_keep: torch.Tensor, layout: Layout = CLASSIC) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return how likely each bot's action was, and how open its choice, both as in policy.choose.

    There is more to choose for a new order than for keeping one. That must not
    be a reason to give new orders, or commanders keep changing their minds, so
    an open choice counts for what is chosen and not for choosing anew.
    """
    slices = layout.slices
    logs = {name: outputs[..., part].log_softmax(-1) for name, part in slices.items()}
    likely = {name: logs[name].gather(-1, actions[..., i:i + 1]).squeeze(-1) for i, name in enumerate(slices)}
    open_ = {name: -(lg.exp() * lg).sum(-1) for name, lg in logs.items()}
    p_job = logs["job"].exp()
    rest, choice = torch.zeros_like(likely["job"]), torch.zeros_like(likely["job"])
    for name in likely:
        if name == "keep":
            continue
        if name not in layout.matters:  # it does for every job
            rest, choice = rest + likely[name], choice + open_[name]
            continue
        counts = _among(tuple(int(j) for j in layout.matters[name]), p_job.shape[-1], p_job.device)
        rest = rest + counts[actions[..., 1]] * likely[name]
        choice = choice + (p_job @ counts) * open_[name]
    keep = torch.where(may_keep, likely["keep"], torch.zeros_like(likely["keep"]))
    total = keep + (1 - actions[..., 0].float()) * rest
    p_new = torch.where(may_keep, logs["keep"][..., 0].exp(), torch.ones_like(keep))
    return total, may_keep.float() * open_["keep"] + p_new.detach() * choice


class MapNet(Net):
    """The network that reads the map as well. game/commander/spot_policy.py is the same with numpy."""

    def __init__(self, layout: Layout = SPOTS) -> None:
        super().__init__(layout)
        for name in ("told", "goto", "eye", "from"):  # silent at first, so that it plays as without a map
            nn.init.zeros_(getattr(self, name).weight)
        with torch.no_grad():
            self.pull.weight.copy_(torch.tensor([LOOK_NEARBY]))
            self.orders.bias.copy_(torch.from_numpy(usual_orders(layout)))
            if "plan" in layout.more:
                for part in (self.plan, self.plan_in, self.plan_says, self.arm, self.gadget, self.lob):
                    part.weight.zero_()
                self.aimed.weight.fill_(AIM_NEAR)
                self.plan.bias[0] = PLAN_NOTHING
                self.plan_says.weight.copy_(torch.from_numpy(leanings()))

    def read(self, b: Batch, m: "Maps", plan: Optional[torch.Tensor] = None) -> "Reading":
        mates = self.mate2(self.mate1(b.mates).relu()).relu()
        enemies = self.enemy2(self.enemy1(b.enemies).relu()).relu()
        trunk = self.trunk1(torch.cat([*self._pool(mates, b.is_mate), *self._pool(enemies, b.is_enemy), b.whole], -1)).relu()
        trunk = self.trunk2(trunk).relu()
        s = self.map1(m.facts).relu()
        for n in "23":
            s = (getattr(self, f"map{n}")(s) + getattr(self, f"near{n}")(m.near @ s) + getattr(self, f"sight{n}")(m.sight @ s)).relu()
        here = self.now(torch.cat([s[m.which], m.moving], -1)).relu()  # decisions x spots x numbers
        keys = self.key(here).transpose(1, 2) / ROOT
        way = m.walk[m.which.unsqueeze(1), m.at.clamp(min=0)]  # decisions x robots x spots
        look, go, _ = self.pull.weight[0]
        share = (self.ask(mates) @ keys + look * way).softmax(-1)
        bots = self.bot1(torch.cat([mates, trunk.unsqueeze(1).expand(-1, mates.shape[1], -1)], -1))
        bots, says, plans = bots + self.told(share @ here), 0.0, None
        if plan is not None:
            bots, says = bots + self.plan_in.weight.T[plan].unsqueeze(1), self.plan_says.weight.T[plan].unsqueeze(1)
            plans = self.plan(trunk).log_softmax(-1)
        bots = bots.relu()
        return Reading(self.orders(bots) + says, self.value(self.value1(trunk).relu()).squeeze(-1), self.goto(bots) @ keys + go * way,
                       self.eye(bots) @ keys, getattr(self, "from")(here), keys, plans,
                       *(getattr(self, name)(bots).log_softmax(-1) if plan is not None else None for name in ("arm", "gadget")),
                       self.lob(bots) @ keys if plan is not None else None)


class Maps(NamedTuple):
    """The arenas that a batch was played on, each once, and what goes with every decision."""

    facts: torch.Tensor  # arenas x spots x numbers
    near: torch.Tensor
    sight: torch.Tensor
    walk: torch.Tensor  # in lengths of the arena
    outlook: torch.Tensor
    pull: torch.Tensor  # arenas x places x spots
    lands: torch.Tensor  # arenas x gadgets x spots x spots
    which: torch.Tensor  # the arena of each decision
    moving: torch.Tensor  # decisions x spots x numbers
    at: torch.Tensor  # decisions x robots


class Reading(NamedTuple):
    outputs: torch.Tensor
    values: torch.Tensor
    goto: torch.Tensor
    eye: torch.Tensor
    origin: torch.Tensor  # decisions x spots x KEY: with the keys, what each spot adds as a place to watch from
    keys: torch.Tensor
    plans: Optional[torch.Tensor] = None  # decisions x plans, as logarithms
    arms: Optional[torch.Tensor] = None  # decisions x robots x blasters, the same
    gadgets: Optional[torch.Tensor] = None
    lob: Optional[torch.Tensor] = None  # decisions x robots x spots


def spot_chances(net: MapNet, r: Reading, m: Maps, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return how likely each spot is to go to and to watch, as logarithms, for the place and the spot that were picked, and whether anything can be seen from there."""
    rows, spot = torch.arange(len(actions), device=actions.device).unsqueeze(1), actions[..., SPOT_COLUMN]
    pull = m.pull[m.which.unsqueeze(1), actions[..., list(net.layout.slices).index("place")]]
    seen = m.outlook[m.which.unsqueeze(1), spot]
    some = seen.any(-1)
    eye = (r.eye + r.origin[rows, spot] @ r.keys).masked_fill(~(seen | ~some.unsqueeze(-1)), -1e9).log_softmax(-1)
    return (r.goto + net.pull.weight[0, 2] * pull).log_softmax(-1), eye, some


def landing_chances(net: MapNet, r: Reading, m: Maps, actions: torch.Tensor, mates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return how likely each spot is for a gadget to be thrown to, as logarithms, and whether there is any. As in PlanCommander._add_landing."""
    goal = actions[..., AIM_COLUMN]
    can = m.lands[m.which.unsqueeze(1), mates[..., -len(GADGETS):].argmax(-1), m.at.clamp(min=0)]
    some = can.any(-1) & (mates[..., READY] > 0.99) & (m.at >= 0)
    scores = r.lob + net.aimed.weight[0, 0] * (goal >= 0).unsqueeze(-1) * m.walk[m.which.unsqueeze(1), goal.clamp(min=0)]
    return scores.masked_fill(~(can | ~some.unsqueeze(-1)), NEVER).log_softmax(-1), some


def judge_spots(net: MapNet, r: Reading, m: Maps, actions: torch.Tensor, may_keep: torch.Tensor, mates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The same as judge, with the spots that were picked."""
    likely, choice = judge(r.outputs, actions, may_keep, net.layout)
    slices, column = net.layout.slices, {name: i for i, name in enumerate(net.layout.slices)}
    going = (actions[..., column["job"]] == int(Job.GO)).float() * (1 - actions[..., column["keep"]].float())
    spot, watch = actions[..., SPOT_COLUMN], actions[..., WATCH_COLUMN]
    goto, eye, some = spot_chances(net, r, m, actions)
    sure = goto.gather(-1, spot.unsqueeze(-1)).squeeze(-1)
    watching = ((actions[..., column["eyes"]] == 1) & some).float()
    sure = sure + watching * eye.gather(-1, watch.clamp(min=0).unsqueeze(-1)).squeeze(-1)

    def chance(head: str, option: int) -> torch.Tensor:
        return r.outputs[..., slices[head]].softmax(-1)[..., option]

    open_goto, open_eye = (-(lg.exp() * lg.clamp(min=-50.0)).sum(-1) for lg in (goto, eye))
    new = torch.where(may_keep, chance("keep", 0), torch.ones_like(sure)).detach()  # as in judge
    finer = open_goto + chance("eyes", 1) * some.float() * open_eye
    likely, choice = likely + going * sure, choice + OPEN_SPOTS * new * chance("job", int(Job.GO)) * finer
    if r.plans is not None:  # the first bot stands for the team
        planned = actions[..., PLANNED_COLUMN].float()
        likely = likely + planned * r.plans.gather(-1, actions[:, :1, PLAN_COLUMN])
        choice = choice - planned * (r.plans.exp() * r.plans).sum(-1, keepdim=True)
        armed = actions[..., ARMED_COLUMN].float()
        left = (actions[..., LEFT_COLUMN:LEFT_COLUMN + 1] >> torch.arange(ARMS, device=actions.device)) & 1
        arms = r.arms.masked_fill((left == 0) & (armed == 1).unsqueeze(-1), NEVER).log_softmax(-1)
        likely = likely + armed * arms.gather(-1, actions[..., ARM_COLUMN:ARM_COLUMN + 1]).squeeze(-1)
        choice = choice - armed * (arms.exp() * arms.clamp(min=-50.0)).sum(-1)
        likely = likely + armed * r.gadgets.gather(-1, actions[..., GADGET_COLUMN:GADGET_COLUMN + 1]).squeeze(-1)
        choice = choice - armed * (r.gadgets.exp() * r.gadgets).sum(-1)
        land, some = landing_chances(net, r, m, actions, mates)
        pick = actions[..., LAND_COLUMN]
        likely = likely + (pick >= 0) * land.gather(-1, pick.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        throws = chance("grenade", 1) * some * sum(chance("job", int(j)) for j in net.layout.matters["grenade"])
        choice = choice - OPEN_SPOTS * new * throws * (land.exp() * land.clamp(min=-50.0)).sum(-1)
    return likely, choice


def network(layout: Layout) -> Net:
    return MapNet(layout) if layout.more else Net(layout)


# ---------- Several at once ----------
class _Voices(nn.Module):
    """A layer of several networks that share its weights: of the rows that go in, each gets as many, one after the other."""

    def __init__(self, each: Sequence[nn.Linear]) -> None:
        super().__init__()
        self.each = nn.ModuleList(each)

    @property
    def weight(self) -> nn.Parameter:
        return self.each[0].weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        biases = torch.stack([one.bias for one in self.each]).repeat_interleave(len(x) // len(self.each), 0)
        return nn.functional.linear(x, self.weight) + biases.view(len(x), *[1] * (x.dim() - 2), -1)


class Choir(MapNet):
    """Several networks that share weights, as one. It takes little longer than one of them, as most of the work is in starting each sum.

    What goes in is that of the first, then as much of the second and so on. So are the maps, with all of them for each.
    """

    def __init__(self, nets: Sequence[MapNet]) -> None:
        nn.Module.__init__(self)
        self.layout, self.size = nets[0].layout, len(nets)
        for name, _ in nets[0].named_children():
            setattr(self, name, _Voices([getattr(net, name) for net in nets]))


def choir(nets: Sequence[Net]) -> Optional[Choir]:
    """Return several networks as one, or None if they do not share weights, or there is only one."""
    if len(nets) < 2 or not all(isinstance(net, MapNet) for net in nets):
        return None
    return Choir(nets) if all(layer.weight is getattr(nets[0], name).weight for net in nets for name, layer in net.named_children()) else None
