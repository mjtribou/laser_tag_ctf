"""The secret that an account belongs to. It stays on the player's device, or is written down as a code; see accounts.py."""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from typing import Optional

BYTES = 10  # of a secret, which makes a code of 16 letters
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # without those that look alike
_USUAL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"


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


def answer(known: str, question: str) -> str:
    """Return what shows that one knows a secret, from its digest."""
    return hmac.new(bytes.fromhex(known), question.encode(), hashlib.sha256).hexdigest()
