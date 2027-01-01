"""A device's visit to the lobby of a ladder. The Android app has the same in Ladder.kt."""
from __future__ import annotations

import json
import random
import re
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import secret as sec

PORT = 50008
LONGEST = 1_000_000  # bytes in a message
WHY = {
    "account": "This code does not fit the account", "full": "All places are taken. Try again in a minute", "busy": "Your last match is not over yet",
    "group": "There is no group with this code", "start": "The match did not start. Try again",
}


@dataclass(frozen=True)
class State:
    """How things are between a player and the lobby.

    ``kind`` is "connecting", "new" for someone without an account, "home", "go"
    when a match is ready, "lost" when the lobby is out of reach, or "forgotten"
    after an account was deleted.
    """

    kind: str
    you: Optional[Mapping[str, Any]] = None  # how the player stands, as in Account.shown
    last: Optional[Mapping[str, Any]] = None  # the match before, if there was one
    group: Optional[Mapping[str, Any]] = None
    waiting: bool = False  # for a match to be ready
    notice: str = ""  # why something did not work
    go: Optional[Mapping[str, Any]] = None  # the "port" and the "ticket" of a match


class Visit:
    """Talks to a lobby on threads of its own. Look at ``state`` for what it last said."""

    def __init__(self, host: str, port: int, code: str) -> None:
        self.host, self.port, self.code = host, port, code
        self.state = State("connecting")
        self.words: Dict[str, List[str]] = {}  # what names are made of
        self._secret = sec.read_code(code)
        if self._secret is None:
            raise ValueError("This is not the code of an account")
        self._home: Optional[State] = None
        self._conn: Optional[socket.socket] = None
        self._sending = threading.Lock()
        self._closed = False

    def start(self) -> "Visit":
        threading.Thread(target=self._stay, name="lobby", daemon=True).start()
        return self

    def close(self) -> None:
        self._closed = True
        if self._conn is not None:
            try:
                self._conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # it was closed already

    # ---------- What a player can do ----------
    def begin(self, name: str, young: bool) -> None:
        self._say("new", digest=sec.digest(self._secret), name=name, young=young)

    def play(self) -> None:
        self._say("play")

    def make_group(self) -> None:
        self._say("group")

    def join_group(self, code: str) -> None:
        self._say("join", code=code)

    def leave_group(self) -> None:
        self._say("leave")

    def rename(self, name: str) -> None:
        self._say("rename", name=name)

    def set_young(self, on: bool) -> None:
        self._say("young", on=on)

    def forget(self) -> None:
        self._say("forget")

    def some_names(self, n: int) -> List[str]:
        """Return a few names to choose from. Nobody can have any other than such."""
        first, last = self.words.get("first") or ["Brave"], self.words.get("last") or ["Badger"]
        return list(dict.fromkeys(f"{random.choice(first)} {random.choice(last)}" for _ in range(n)))

    # ---------- Talking to the lobby ----------
    def _say(self, kind: str, **more: Any) -> None:
        try:
            with self._sending:
                self._conn.sendall((json.dumps({"type": kind, **more}) + "\n").encode())
        except (OSError, AttributeError):
            pass  # whoever listens will notice

    def _stay(self) -> None:
        why = "The connection was lost"
        try:
            try:
                self._conn = socket.create_connection((self.host, self.port), timeout=5.0)
            except OSError:
                why = "The ladder does not answer"
                return
            self._conn.settimeout(None)
            self._conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self._say("ladder", who=sec.label(self._secret))
            with self._conn.makefile("rb") as lines:
                while line := lines.readline(LONGEST):
                    message = json.loads(line)
                    if not self._hear(message):
                        return
        except OSError:
            pass
        except (ValueError, KeyError, TypeError, AttributeError):
            why = "This is not a ladder"
        finally:
            if self.state.kind != "forgotten" and not (self.state.kind == "lost" and self.state.notice):
                self.state = State("lost", notice=why)
            if self._conn is not None:
                self._conn.close()

    def _hear(self, m: Mapping[str, Any]) -> bool:
        """Take in what the lobby says. Returns whether there will be more."""
        kind, home = m["type"], self._home
        if kind == "question":
            if m["known"]:
                self._say("answer", answer=sec.answer(sec.digest(self._secret), m["question"]))
                self._say("names")
            else:
                self._learn(m["names"])
                self.state = State("new")
        elif kind == "names":
            self._learn(m["names"])
        elif kind == "home":
            self._home = self.state = State("home", dict(m["you"]), m.get("last"), m.get("group"))
        elif kind == "wait" and home:
            self.state = replace(home, waiting=True)
        elif kind == "go":
            port, ticket = int(m["port"]), str(m["ticket"])
            if not 0 < port < 65536 or not re.fullmatch(r"[\w-]{1,100}", ticket):
                raise ValueError("This is not a match")
            self.state = replace(home or State("go"), kind="go", go={"port": port, "ticket": ticket, "attack": bool(m.get("attack"))})
        elif kind == "sorry":
            why = WHY.get(m.get("why"), "That did not work")
            self.state = replace(home, notice=why) if home else State("lost", notice=why)
            return home is not None
        elif kind == "forgotten":
            self.state = State("forgotten")
            return False
        elif kind == "refused":
            raise ValueError("There is no ladder here")
        return True

    def _learn(self, words: Mapping[str, Any]) -> None:
        self.words = {part: [w for w in words[part] if isinstance(w, str) and 0 < len(w) < 20] for part in ("first", "last")}


def find(places: Sequence[Tuple[str, int]], timeout: float = 2.0) -> Optional[Tuple[str, int]]:
    """Return the first of these places that has a ladder."""
    def there(place: Tuple[str, int]) -> bool:
        try:
            with socket.create_connection(place, timeout=timeout) as conn:
                conn.sendall(b'{"type": "info"}\n')
                about = json.loads(conn.makefile("rb").readline(LONGEST) or b"{}")
            return isinstance(about, dict) and bool(about.get("ladder"))
        except (OSError, ValueError):
            return False

    places = list(dict.fromkeys(places))
    with ThreadPoolExecutor(max(1, len(places))) as pool:
        return next((place for place, yes in zip(places, pool.map(there, places)) if yes), None)
