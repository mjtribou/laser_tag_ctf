"""The agents that robots share, which learn alongside the commanders: where to look, and what to do in a fight."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import torch

from game import duel, fighter

from . import journal
from .duel_net import DuelNet
from .fighter_net import FighterNet, FighterRecipe, improve_fighter, together


@dataclass(frozen=True)
class School:
    side: str  # where the plan, a match and its results have it: the share of matches, and each team's file
    net: Callable[[], Any]
    save: Callable[..., None]
    load: Callable[..., Any]
    recipe: FighterRecipe = field(default_factory=FighterRecipe)


SCHOOLS = {"fighter": School("fighters", FighterNet, fighter.save, fighter.load), "duel": School("duels", DuelNet, duel.save, duel.load)}


class Apprentice:
    """One of these agents in a league. The league's state has its latest file and how often it has learned."""

    def __init__(self, name: str, folder: Path, state: Any, device: str) -> None:
        self.name, self.school, self.folder, self.state = name, SCHOOLS[name], folder, state
        self.net = self.school.net()
        if self.file:
            self.net.set_weights(self.school.load(self.file))
        self.net.to(device)
        self.optimiser = torch.optim.Adam(self.net.parameters(), self.school.recipe.rate, eps=1e-5)
        if self.file:
            self.optimiser.load_state_dict(torch.load(folder / f"{name}.pt", weights_only=True))
            for group in self.optimiser.param_groups:
                group["lr"] = self.school.recipe.rate  # it also remembers how fast it was
        else:
            self._write()

    @property
    def file(self) -> str:
        return getattr(self.state, self.name)

    @property
    def updates(self) -> int:
        return getattr(self.state, f"{self.name}_updates")

    def _write(self) -> None:
        file = self.folder / "weights" / f"{self.name}-{self.updates:04d}.npz"
        self.school.save(file, self.net.weights(), {"updates": self.updates})
        torch.save(self.optimiser.state_dict(), self.folder / f"{self.name}.pt")
        setattr(self.state, self.name, str(file))

    def learn(self, number: int, found: Sequence[Dict[str, Any]], entries: List[Dict[str, Any]], sure: bool) -> None:
        """Learn from a round, and write down how teams that have the agent fared against those that do not."""
        found = [f for f in found if f]
        if not found:
            return
        if sure:
            log = {"sure": True, **self.net.chosen(together(found))}
        else:
            log = improve_fighter(self.net, self.optimiser, together(found), self.school.recipe)
            setattr(self.state, f"{self.name}_updates", self.updates + 1)
            self._write()
        side = self.school.side
        alone = [e for e in entries if side in e and not all(e[side]) and not e.get("drill")]

        def share(what: str) -> List[int]:
            return [sum(e[what][i if e[side][0] else 1 - i] for e in alone) for i in (0, 1)]

        journal.add(self.folder / f"{self.name}.jsonl", {"round": number, "hours": round(self.state.seconds / 3600, 3), "update": self.updates,
                                                         "alone": len(alone), "won": share("captures"), "tags": share("tags"), **log})
