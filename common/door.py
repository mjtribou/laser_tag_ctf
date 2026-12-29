"""Who may come in, and how much they may say once inside. For servers that strangers can reach."""
from __future__ import annotations

import asyncio
import hmac
import json
import time
from collections import Counter
from typing import Any, Dict, Optional


class Allowance:
    """Something that comes back at a steady rate, and of which some can be saved up."""

    def __init__(self, rate: float, most: float) -> None:
        self.rate, self.most = rate, most
        self._left, self._checked = most, time.monotonic()

    def spend(self, amount: float) -> float:
        """Spend some, and return after how many seconds it will be made up for. 0 means that there was enough."""
        now = time.monotonic()
        self._left = min(self.most, self._left + (now - self._checked) * self.rate) - amount
        self._checked = now
        return max(0.0, -self._left / self.rate)

    @property
    def full(self) -> bool:
        return self._left + (time.monotonic() - self._checked) * self.rate >= self.most


class Door:
    PATIENCE = 5.0  # seconds to say hello in
    MOST_WAITING = 60  # connections that have not said hello yet
    FROM_ONE_ADDRESS = 30  # of those
    VISITS, VISITS_AT_ONCE = 2.0, 40.0  # connections a second from one address, and how many can be saved up

    def __init__(self, code: str = "", players: int = 10, spectators: int = 10) -> None:
        self.code, self.players, self.spectators = code, players, spectators
        self._visits: Dict[str, Allowance] = {}
        self._waiting: Counter = Counter()

    def knock(self, address: str) -> bool:
        """Return whether to listen to a new connection at all. If so, call ``answered`` afterwards."""
        if len(self._visits) > 1000:
            self._visits = {a: v for a, v in self._visits.items() if not v.full}
        visits = self._visits.setdefault(address, Allowance(self.VISITS, self.VISITS_AT_ONCE))
        if visits.spend(1.0) or self._waiting.total() >= self.MOST_WAITING or self._waiting[address] >= self.FROM_ONE_ADDRESS:
            visits.spend(-1.0)  # being turned away costs nothing, or a busy house would never get in again
            return False
        self._waiting[address] += 1
        return True

    def answered(self, address: str) -> None:
        self._waiting[address] -= 1
        if self._waiting[address] <= 0:
            del self._waiting[address]

    def refusal(self, hello: Dict[str, Any], playing: int, watching: int) -> Optional[str]:
        """Return why someone may not come in, or None if they may."""
        if self.code and not hmac.compare_digest(str(hello.get("code") or "").strip().encode("utf-8", "replace"), self.code.encode("utf-8")):
            return "code"
        return "full" if (watching >= self.spectators if hello.get("spectator") else playing >= self.players) else None


class Listener:
    """Reads a client's messages, no faster than a real one would send them."""

    MESSAGES, BYTES = 500, 1_000_000  # a second

    def __init__(self, reader: asyncio.StreamReader) -> None:
        self._reader, self._time = reader, Allowance(1.0, 1.0)

    async def read(self) -> Any:
        """Return the next message, or nothing at the end. Raises ValueError for anything that is not one."""
        line = await self._reader.readline()
        wait = self._time.spend(1.0 / self.MESSAGES + len(line) / self.BYTES)
        if wait > 0.0:
            await asyncio.sleep(wait)
        return json.loads(line.decode("utf-8")) if line else {}


def clean_name(name: Any) -> str:
    """Return a name that can be shown and printed anywhere."""
    shown = "".join(c for c in name[:200] if c.isprintable()) if isinstance(name, str) else ""
    return " ".join(shown.split())[:32] or "Player"
