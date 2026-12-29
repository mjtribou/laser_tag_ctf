"""The connection to one client: keeps what is sent small and fresh, and notes how well it works.

A client that says ``packed`` in its hello gets everything as one zlib stream,
which is some twenty times smaller. One that says in its messages which update
it has ``seen`` is not sent more while too much is still on its way, so that a
slow connection brings fewer updates and not old ones.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
import zlib
from typing import Any, Dict, List, Optional


class PackedReader:
    """Reads lines from a stream that the server packs."""

    def __init__(self, reader: asyncio.StreamReader) -> None:
        self._reader, self._unzip, self._rest = reader, zlib.decompressobj(), b""

    async def readline(self) -> bytes:
        while b"\n" not in self._rest:
            data = await self._reader.read(65536)
            if not data:
                return b""
            self._rest += self._unzip.decompress(data)
        line, _, self._rest = self._rest.partition(b"\n")
        return line + b"\n"


class Link:
    ON_THE_WAY = 0.5  # seconds of updates that may be under way before some are skipped
    GIVE_UP = 10.0  # seconds before a client that takes nothing any more is dropped
    SILENCE = 20.0  # and one that used to say what it has seen, but says nothing now
    NEVER_A_WORD = 60.0  # and one that never said anything
    NOTE_EVERY = 10.0  # seconds

    def __init__(self, writer: asyncio.StreamWriter, name: str, packed: bool = False) -> None:
        self.writer, self.name = writer, name
        self._zip = zlib.compressobj(6) if packed else None
        self._seen: Optional[float] = None  # server time of the newest update that the client has
        self._sent = self._last = 0.0  # server time of the newest update sent, and bytes in it
        self._full_since: Optional[float] = None
        self._heard = self._noted = time.time()
        self._pull_told = 0.0
        self._start_counting()

    def _start_counting(self) -> None:
        self._updates = self._skipped = self._bytes = 0
        self._answers: List[float] = []
        self._pulls: List[float] = []
        self._quiet = 0.0

    # ---------- To the client ----------
    def write(self, text: str) -> None:
        data = (text + "\n").encode("utf-8")
        if self._zip is not None:
            data = self._zip.compress(data) + self._zip.flush(zlib.Z_SYNC_FLUSH)
        self._last = len(data)
        self._bytes += len(data)
        self.writer.write(data)

    def send_update(self, shared: str, extra: Dict[str, Any], stamp: float) -> bool:
        """Send an update already in JSON with a few more fields, or skip it if the client is behind.

        Never waits, so that a phone without coverage does not stop the game for
        the rest. Returns False once the client is gone.
        """
        now = time.time()
        if self.writer.is_closing():
            return False
        if now - self._heard > (self.NEVER_A_WORD if self._seen is None else self.SILENCE):
            print(f"[net] {self.name} has gone silent")
            return False
        full = self.writer.transport.get_write_buffer_size() > 2 * self._last
        if not full:
            self._full_since = None
        elif self._full_since is None:
            self._full_since = now
        elif now - self._full_since > self.GIVE_UP:
            print(f"[net] {self.name} has stopped listening")
            return False
        if full or (self._seen is not None and self._sent - self._seen > self.ON_THE_WAY and stamp - self._sent < 1.0):
            self._skipped += 1
            return True
        self.write(shared[:-1] + (", " + json.dumps(extra)[1:] if extra else "}"))
        self._sent, self._updates = stamp, self._updates + 1
        return True

    # ---------- From the client ----------
    def heard(self, message: Dict[str, Any], where: str = "") -> None:
        """Take note of what an untrusted message says about the connection."""
        now = time.time()
        self._quiet, self._heard = max(self._quiet, now - self._heard), now
        seen = finite(message.get("seen"))
        if seen is not None and seen <= self._sent and (self._seen is None or seen > self._seen):
            if self._seen is not None:  # the first may be about anything
                self._answers.append(now - seen)
            self._seen = seen
        for pull in message["pulled"][:5] if isinstance(message.get("pulled"), list) else ():
            metres, moves, waited = (finite(v) for v in pull) if isinstance(pull, list) and len(pull) == 3 else (None,) * 3
            if metres is None or moves is None or waited is None:
                continue
            self._pulls.append(metres)
            if metres >= 0.5 and now - self._pull_told >= 1.0:
                self._pull_told = now
                print(f"[net] {self.name} was pulled back {metres:.1f} m{where}: {moves:.0f} moves without an answer, last update {1000 * waited:.0f} ms before")

    def note(self, moves: str = "") -> None:
        """Every now and then, print how the connection is doing."""
        now = time.time()
        span = now - self._noted
        if span < self.NOTE_EVERY:
            return
        answers = sorted(self._answers)
        print(
            f"[net] {self.name}: {self._updates / span:.0f} updates/s, {self._skipped} skipped, {self._bytes / span / 1000:.0f} KB/s; "
            + (f"answers in {1000 * answers[len(answers) // 2]:.0f} ms, at worst {1000 * answers[-1]:.0f}; " if answers else "")
            + f"silent for {1000 * self._quiet:.0f} ms at most{moves}"
            + (f"; pulled back {len(self._pulls)}x, at most {max(self._pulls):.1f} m" if self._pulls else "")
        )
        self._noted = now
        self._start_counting()


def finite(value: Any) -> Optional[float]:
    """Return an untrusted value as an ordinary number, or None if it is not one."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None
