"""The agent that robots share, which learns alongside the commanders. See game.reflexes."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

from game.reflexes import load, save

from . import journal
from .reflex_net import ReflexNet, ReflexRecipe, chosen, improve, together


class Apprentice:
    """The agent in a league. The league's state has its latest file and how often it has learned."""

    def __init__(self, folder: Path, state: Any, device: str) -> None:
        self.recipe, self.folder, self.state = ReflexRecipe(), folder, state
        self.net = ReflexNet()
        if self.file:
            self.net.set_weights(load(self.file))
        self.net.to(device)
        self.optimiser = torch.optim.Adam(self.net.parameters(), self.recipe.rate, eps=1e-5)
        if self.file:
            self.optimiser.load_state_dict(torch.load(folder / "reflex.pt", weights_only=True))
            for group in self.optimiser.param_groups:
                group["lr"] = self.recipe.rate  # it also remembers how fast it was
        else:
            self._write()

    @property
    def file(self) -> str:
        return self.state.reflex

    @property
    def updates(self) -> int:
        return self.state.reflex_updates

    def _write(self) -> None:
        file = self.folder / "weights" / f"reflex-{self.updates:04d}.npz"
        save(file, self.net.weights(), {"updates": self.updates})
        torch.save(self.optimiser.state_dict(), self.folder / "reflex.pt")
        self.state.reflex = str(file)

    def adopt(self, file: Path) -> None:
        """Start from what another league's robots have learned."""
        device = next(self.net.parameters()).device
        self.net.set_weights(load(file))
        self.net.to(device)
        self._write()

    def learn(self, number: int, found: Sequence[Dict[str, Any]], entries: List[Dict[str, Any]], sure: bool) -> None:
        """Learn from a round, and write down how teams that have the agent fared against those that do not."""
        found = [f for f in found if f]
        if not found:
            return
        if sure:
            log = {"sure": True, **chosen(together(found))}
        else:
            log = improve(self.net, self.optimiser, together(found), self.recipe)
            self.state.reflex_updates += 1
            self._write()
        side = "reflexes"
        alone = [e for e in entries if side in e and not all(e[side]) and not e.get("drill")]

        def share(what: str) -> List[int]:
            return [sum(e[what][i if e[side][0] else 1 - i] for e in alone) for i in (0, 1)]

        journal.add(self.folder / "reflex.jsonl", {"round": number, "hours": round(self.state.seconds / 3600, 3), "update": self.updates,
                                                    "alone": len(alone), "won": share("captures"), "tags": share("tags"), **log})
