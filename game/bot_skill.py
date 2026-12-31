"""How good a bot is: how soon it notices someone, how well it aims and turns, and how much it sees."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple


BURST = 2.4  # seconds from one time that a child-friendly bot starts shooting to the next


def _between(worst: float, best: float, share: float) -> float:
    return worst + (best - worst) * share


@dataclass(frozen=True)
class BotSkill:
    """Each trait goes from 0, a beginner, to 1, as good as a bot gets.

    Down to -1 is for children: such bots take their time, miss a lot, and stop shooting now and then.
    """

    wits: float = 1.0
    aim: float = 1.0
    eyes: float = 1.0

    @property
    def reaction(self) -> float:
        """Seconds to notice someone near and in the open."""
        return 0.0 if self.wits >= 1.0 else _between(0.7, 0.08, self.wits)

    @property
    def aim_error(self) -> float:
        """Degrees off target, typically."""
        return 0.0 if self.aim >= 1.0 else _between(4.5, 0.4, self.aim)

    @property
    def turning(self) -> float:
        """Share of the fastest turning speed."""
        return max(0.15, _between(0.4, 1.0, 0.5 * (self.wits + self.aim)))

    @property
    def view(self) -> float:
        """Share of the full field of view."""
        return _between(0.75, 1.0, self.eyes)

    def shoots(self, now: float, phase: float = 0.0) -> bool:
        """Return whether it has its finger on the trigger. Bots below 0 let go now and then, for longer the worse they are."""
        return self.aim >= 0.0 or (now + phase) % BURST < BURST * (1.0 + 0.7 * self.aim)

    def known(self) -> "BotSkill":
        """Return this as commanders know it. They were never told of anything below 0."""
        return self if min(self.wits, self.aim, self.eyes) >= 0.0 else BotSkill(*(max(0.0, v) for v in (self.wits, self.aim, self.eyes)))


PERFECT = BotSkill()
LOWEST = -1.0


def roll(cfg: Optional[Mapping[str, Any]], dice: Any = random) -> BotSkill:
    """Return a bot's skills. ``cfg`` has the average "level" and the "spread" around it.

    A good bot tends to be good at everything, but not always.
    """
    if not cfg:
        return PERFECT
    level, spread = float(cfg.get("level", 0.6)), float(cfg.get("spread", 0.2))
    talent, lowest = dice.gauss(level, spread), 0.0 if level >= 0.0 else LOWEST

    def trait() -> float:
        return round(max(lowest, min(0.99, dice.gauss(talent, 0.6 * spread))), 2)

    return BotSkill(trait(), trait(), trait())
