"""The network for fights in PyTorch. game/duel.py runs the same weights with numpy, and training.fighter_net has how it learns."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np
import torch
from torch import nn

from game.duel import FOES, IN_VIEW, LAYERS, MOST, SAME, WHOM, Fight, Move, Trigger, mirrored

from .fighter_net import MATES, FighterNet

SIZES = {"mates": MATES, "foes": FOES, "moves": MOST}
USUALLY = 3.0  # how strongly a new one leans towards what the plain rules say
GOES_ON = 3.0  # and towards what it is doing already, as nothing comes of a move that ends at once


class DuelNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name, (into, out) in LAYERS.items():
            layer = nn.Linear(into, out)
            nn.init.orthogonal_(layer.weight, 0.01 if name in ("score", "target", "trigger") else 1.0 if name == "value" else 2 ** 0.5)
            nn.init.zeros_(layer.bias)
            setattr(self, name, layer)
        self.lean = nn.Parameter(torch.zeros(SAME + 1))
        self.whom = nn.Parameter(torch.full((1,), USUALLY))
        with torch.no_grad():
            self.lean[Move.USUAL], self.lean[SAME] = USUALLY, GOES_ON
            self.trigger.bias[Trigger.USUAL] = USUALLY

    def _once(self, fight: Fight, real: Fight) -> Tuple[torch.Tensor, ...]:
        parts = [self.me(fight.me).relu(), *(FighterNet._pool(getattr(self, name)(getattr(fight, name)).relu(), getattr(real, name)) for name in ("mates", "foes"))]
        trunk = self.trunk2(self.trunk(torch.cat(parts, -1)).relu()).relu()

        def beside(layer: nn.Module, rows: torch.Tensor) -> torch.Tensor:
            return layer(torch.cat([rows, trunk.unsqueeze(-2).expand(*rows.shape[:-1], -1)], -1)).relu()

        moves, foes = beside(self.move, fight.moves), beside(self.foe, fight.foes)
        scores = self.score(moves).squeeze(-1) + fight.moves[..., :SAME + 1] @ self.lean
        targets = self.target(foes).squeeze(-1) + fight.foes[..., WHOM] * self.whom
        return scores, targets, self.trigger(foes), self.value(self.value1(trunk).relu()).squeeze(-1)

    def forward(self, fight: Fight, real: Fight) -> Tuple[torch.Tensor, ...]:
        """Return a score for each move, enemy and trigger, and the value. ``real`` tells rows from padding."""
        other = Fight(*(mirrored(name, rows) for name, rows in zip(Fight._fields, fight)))
        scores, targets, triggers, values = ((a + b) / 2 for a, b in zip(self._once(fight, real), self._once(other, real)))
        return scores.masked_fill(~real.moves, -1e9), targets.masked_fill(fight.foes[..., IN_VIEW] < 0.5, -1e9), triggers, values

    def judged(self, b: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return how likely each choice was, how open it was, and the value."""
        fight = Fight(*(b[name].float() for name in Fight._fields))
        scores, targets, triggers, values = self(fight, Fight(None, *(rows[..., -1] > 0.5 for rows in fight[1:])))
        whom = b["whom"].long()
        there, at = (whom >= 0).float(), whom.clamp(min=0)[:, None]
        move, target = scores.log_softmax(-1), targets.log_softmax(-1)
        trigger = triggers.gather(1, at[..., None].expand(-1, 1, len(Trigger)))[:, 0].log_softmax(-1)

        def openness(logs: torch.Tensor) -> torch.Tensor:
            return -(logs.exp() * logs.clamp(min=-50)).sum(-1)

        likely = move.gather(-1, b["move"].long()[:, None])[:, 0] + there * (target.gather(-1, at)[:, 0] + trigger.gather(-1, b["trigger"].long()[:, None])[:, 0])
        return likely, openness(move) + there * (openness(target) + openness(trigger)), values

    @staticmethod
    def chosen(data: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        """Return how many choices there are, and the share of each kind."""
        n = len(data["move"])
        kinds = data["moves"][np.arange(n), data["move"], :len(Move)].argmax(-1)
        there, several = data["whom"] >= 0, (data["foes"][..., IN_VIEW] > 0.5).sum(-1) > 1
        other = data["foes"][np.arange(n), np.maximum(data["whom"], 0), WHOM] < 0.5
        return {"choices": n, "moves": {k.name.lower(): round(float((kinds == k).mean()), 3) for k in Move},
                "others": round(float(other[several].mean()), 3) if several.any() else 0.0,  # shot at someone else than the rules would, if there was one
                "held": round(float((data["trigger"][there] == Trigger.HOLD).mean()), 3) if there.any() else 0.0}

    weights, set_weights = FighterNet.weights, FighterNet.set_weights
