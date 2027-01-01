"""Accounts without passwords, e-mail addresses or real names.

A device makes up a secret of its own, and the server only ever keeps a digest
of it. To show that it is the same player, a device answers a question that is
different each time, for which it needs the secret; so nobody who listens in can
use the answer again. The secret can be written down as a code to go on with the
same account on another device. Lose it, and the account is lost.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import random
import secrets
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .leagues import standing
from .rating import Skill, fresh

BYTES = 10  # of a secret, which makes a code of 16 letters
KEEPS = 200  # rounds for each player
NAMES = Path(__file__).resolve().parents[2] / "configs" / "player_names.json"
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # without those that look alike
_USUAL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"


# ---------- On the device ----------
def new_code() -> str:
    """Make up a secret, written as four groups of four letters."""
    return write_code(secrets.token_bytes(BYTES))


def write_code(secret: bytes) -> str:
    text = base64.b32encode(secret).decode().translate(str.maketrans(_USUAL, ALPHABET))
    return "-".join(text[i : i + 4] for i in range(0, len(text), 4))


def read_code(code: str) -> Optional[bytes]:
    """Return the secret that a code stands for, or None if it is not one. Case, spaces and dashes do not matter."""
    text = "".join(c for c in code.upper() if c.isalnum()).replace("0", "O").replace("1", "L").replace("O", "Q").replace("I", "L")
    if len(text) != BYTES * 8 // 5 or any(c not in ALPHABET for c in text):
        return None
    return base64.b32decode(text.translate(str.maketrans(ALPHABET, _USUAL)))


def digest(secret: bytes) -> str:
    """Return what the server keeps to check answers with. It is told once, when an account is made."""
    return hashlib.sha256(b"laser tag ladder" + secret).hexdigest()


def label(secret: bytes) -> str:
    """Return what a device says to tell whose account it means. Knowing it is of no use to anyone else."""
    return hashlib.sha256(b"laser tag player" + secret).hexdigest()[:32]


def _is_hex(text: Any, length: int) -> bool:
    return isinstance(text, str) and len(text) == length and all(c in "0123456789abcdef" for c in text)


def answer(known: str, question: str) -> str:
    """Return what shows that one knows a secret, from its digest."""
    return hmac.new(bytes.fromhex(known), question.encode(), hashlib.sha256).hexdigest()


# ---------- On the server ----------
def names() -> Dict[str, List[str]]:
    return json.loads(NAMES.read_text())


def fitting(name: Any) -> bool:
    """Return whether a name is made of words from the lists, so that nobody can write anything else."""
    if not isinstance(name, str):
        return False
    parts, lists = name.split(" "), names()
    return len(parts) == 2 and parts[0] in lists["first"] and parts[1] in lists["last"]


def draw_name(dice: Any = random) -> str:
    lists = names()
    return f"{dice.choice(lists['first'])} {dice.choice(lists['last'])}"


@dataclass(frozen=True)
class Account:
    number: int
    name: str
    young: bool
    skill: Skill
    best: int = 0  # the best league so far
    rounds: int = 0
    won: int = 0
    lost_in_a_row: int = 0

    @property
    def new(self) -> bool:
        return self.rounds < 15

    def shown(self) -> Dict[str, Any]:
        """Return what the player gets to see."""
        return {"name": self.name, "young": self.young, "rounds": self.rounds, "won": self.won, **standing(self.skill, self.best).snapshot(), **self.skill.shown()}


class Accounts:
    """All accounts of a server, in one file."""

    def __init__(self, path: str) -> None:
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS players (number INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL, digest TEXT NOT NULL, name TEXT NOT NULL, young INTEGER NOT NULL,
                rating REAL NOT NULL, unsure REAL NOT NULL, best INTEGER NOT NULL, rounds INTEGER NOT NULL, won INTEGER NOT NULL, lost INTEGER NOT NULL, seen REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS rounds (player INTEGER NOT NULL, at REAL NOT NULL, about TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS rounds_by_player ON rounds (player, at);
        """)

    def close(self) -> None:
        self._db.close()

    def open(self, who: str, known: str, name: str, young: bool = False) -> Account:
        """Make an account for a new label and digest. If there is one with that label, only its own digest will do."""
        if not _is_hex(who, 32) or not _is_hex(known, 64):
            raise ValueError("This is not a label and a digest")
        there = self.find(who)
        if there is not None:
            if hmac.compare_digest(self._digest(who), known):
                return there
            raise ValueError("Someone else has this label")
        start = fresh(young)
        with self._db:
            self._db.execute("INSERT INTO players (label, digest, name, young, rating, unsure, best, rounds, won, lost, seen) VALUES (?, ?, ?, ?, ?, ?, 0, 0, 0, 0, ?)",
                             (who, known, name if fitting(name) else draw_name(), int(young), start.rating, start.unsure, time.time()))
        return self.find(who)

    def _digest(self, who: str) -> str:
        row = self._db.execute("SELECT digest FROM players WHERE label = ?", (who,)).fetchone()
        return row[0] if row else ""

    def find(self, who: Any) -> Optional[Account]:
        if not _is_hex(who, 32):
            return None
        row = self._db.execute("SELECT number, name, young, rating, unsure, best, rounds, won, lost FROM players WHERE label = ?", (who,)).fetchone()
        return None if row is None else Account(row[0], row[1], bool(row[2]), Skill(row[3], row[4]), *row[5:])

    def check(self, who: str, question: str, given: Any) -> Optional[Account]:
        """Return whose account it is, if the answer to the question is right."""
        account = self.find(who)
        right = answer(self._digest(who), question) if account is not None else ""
        return account if account is not None and isinstance(given, str) and hmac.compare_digest(right.encode(), given.encode()) else None

    def set_young(self, account: Account, young: bool) -> Account:
        """Young players get easier matches. Whoever has not played yet also starts lower."""
        skill = account.skill if account.rounds else fresh(young)
        with self._db:
            self._db.execute("UPDATE players SET young = ?, rating = ?, unsure = ? WHERE number = ?", (int(young), skill.rating, skill.unsure, account.number))
        return replace(account, young=young, skill=skill)

    def rename(self, account: Account, name: str) -> Account:
        if not fitting(name):
            return account
        with self._db:
            self._db.execute("UPDATE players SET name = ? WHERE number = ?", (name, account.number))
        return replace(account, name=name)

    def played(self, account: Account, skill: Skill, won: bool, about: Optional[Mapping[str, Any]] = None) -> Account:
        """Write down a round, and return the account as it is after that."""
        best = max(account.best, standing(skill, account.best).league)
        now = replace(account, skill=skill, best=best, rounds=account.rounds + 1, won=account.won + won, lost_in_a_row=0 if won else account.lost_in_a_row + 1)
        with self._db:
            self._db.execute("UPDATE players SET rating = ?, unsure = ?, best = ?, rounds = ?, won = ?, lost = ?, seen = ? WHERE number = ?",
                             (skill.rating, skill.unsure, best, now.rounds, now.won, now.lost_in_a_row, time.time(), account.number))
            self._db.execute("INSERT INTO rounds VALUES (?, ?, ?)", (account.number, time.time(), json.dumps({"won": won, "rating": round(skill.rating), **(about or {})})))
            self._db.execute("DELETE FROM rounds WHERE player = ? AND at < (SELECT at FROM rounds WHERE player = ? ORDER BY at DESC LIMIT 1 OFFSET ?)",
                             (account.number, account.number, KEEPS - 1))
        return now

    def forget(self, account: Account) -> None:
        """Delete everything about a player."""
        with self._db:
            self._db.execute("DELETE FROM rounds WHERE player = ?", (account.number,))
            self._db.execute("DELETE FROM players WHERE number = ?", (account.number,))

    def history(self, account: Account) -> List[Tuple[float, Dict[str, Any]]]:
        return [(at, json.loads(about)) for at, about in self._db.execute("SELECT at, about FROM rounds WHERE player = ? ORDER BY at", (account.number,))]
