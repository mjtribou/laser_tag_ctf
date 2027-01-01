"""Films the show at the start and the end of a match, as the server directs it: see game/show.py."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from panda3d.core import NodePath, TransparencyAttrib

from game.constants import TEAM_BLUE, TEAM_RED

from . import icons
from .canvas import GOLD, PALE, PLATE, WHITE, Canvas, Part, width_of
from .hud import colour_of, faded

Point = Tuple[float, float, float]
BEHIND, BARE = 3.2, 1.2  # metres from your own robot when the camera sets off, and where it is too close to be drawn
FADE = 0.25  # seconds for words to come and go
SKIP_AFTER = 1.0  # seconds, so that nobody does it by mistake at the end of a fight
LATE = 0.5  # seconds after which a tune is not worth starting
MOST, PAUSE = 0.8, 1.0  # how much of it makes it seen, and the seconds between two frames after which something was missed


def smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def between(ends: Sequence[Sequence[float]], share: float) -> Point:
    return tuple(a + (b - a) * share for a, b in zip(*ends))


def view_at(shots: Sequence[Mapping[str, Any]], t: float) -> Optional[Tuple[Point, Point]]:
    """Return where the camera is and what it looks at, some seconds into the show."""
    now = next((s for s in shots if t < s["t"][1]), shots[-1] if shots else None)
    if now is None:
        return None
    begins, ends = now["t"]
    share = smooth((t - begins) / max(1e-6, ends - begins))
    return between(now["eye"], share), between(now["look"], share)


def flight(yaw: float, t: float) -> Tuple[float, float]:
    """Return which way to look on the way into your own robot's eyes, and from how far behind them. ``t`` goes from 0 to 1."""
    e = smooth(t)
    return yaw + 180.0 * (1.0 - e), BEHIND * (1.0 - e * e)


class Card(NamedTuple):
    over: str
    title: str
    line: str
    team: Optional[int]
    icon: str


def card_at(cards: Sequence[Mapping[str, Any]], t: float) -> Tuple[Optional[Card], float]:
    """Return what is written, and how much of it has come up."""
    for c in cards:
        begins, ends = c["t"]
        if begins <= t < ends:
            return Card(str(c.get("over", "")), str(c.get("title", "")), str(c.get("line", "")), c.get("team"), str(c.get("icon", ""))), min(1.0, (t - begins) / FADE, (ends - t) / FADE)
    return None, 0.0


class ShowView:
    def __init__(self, app: Any, play: Callable[[str], None], skip: Callable[[], None], seen: Callable[[], None]) -> None:
        self._app, self._play, self._tell, self._seen = app, play, skip, seen
        self.root: NodePath = app.aspect2d.attachNewNode("show")
        self._bars, self._card, self._skip = Part(self.root), Part(self.root), Part(self.root)
        self.about: Optional[Dict[str, Any]] = None  # what the server says, while it is on
        self._told: Set[Tuple[float, int]] = set()  # which tunes have been played
        self._asked: Optional[float] = None  # the show that we do not want to see
        self._t = self._watched = 0.0  # seconds since it began, and how many of them were on the screen
        self.root.hide()

    # ---------- What is on ----------
    @property
    def filming(self) -> bool:
        """Whether the camera is the show's, rather than yours."""
        return self.about is not None and self.about["kind"] != "you"

    @property
    def cast(self) -> Sequence[int]:
        return self.about.get("cast", ()) if self.filming else ()

    def coming_home(self, now: float) -> Optional[float]:
        """Return how far the flight into your own robot is, from 0 to 1, or None if there is none."""
        if self.about is None or self.about["kind"] != "you":
            return None
        t = (now - self.about["began"]) / max(0.1, self.about["of"])
        return max(0.0, t) if t < 1.0 else None

    def update(self, latest: Optional[Mapping[str, Any]], now: float) -> None:
        """Show what belongs to this moment of the server's time."""
        before, show = self.about, (latest or {}).get("show")
        self.about = show if isinstance(show, dict) and now >= show.get("began", math.inf) else None
        if before is not None and before.get("long") and before["kind"] == "intro" and self.about is not before and not self.filming and self._t > before["of"] - 0.5 and self._watched >= MOST * before["of"]:
            self._seen()
        if not self.filming:
            self.root.hide()
            return
        if before is None or before["began"] != self.about["began"]:
            self._t = self._watched = 0.0
        t, last = now - self.about["began"], self._t
        self._watched += t - last if t - last < PAUSE else 0.0
        self._t = t
        for i, (at, name) in enumerate(self.about["cues"]):
            if at <= t and (self.about["began"], i) not in self._told:
                self._told.add((self.about["began"], i))
                if t - at < LATE:
                    self._play(name)
        self.root.show()
        self._draw(t)

    def view(self, now: float) -> Optional[Tuple[Point, Point]]:
        return view_at(self.about["shots"], now - self.about["began"]) if self.filming else None

    def skip(self) -> None:
        """Ask to go on to the match. It does once everybody has."""
        if self.filming and self._t >= SKIP_AFTER and self._asked != self.about["began"]:
            self._asked = self.about["began"]
            self._tell()

    # ---------- What is written ----------
    def words(self) -> str:
        return " ".join(w for p in (self._card, self._skip) for w in p.words) if self.filming else ""

    def _draw(self, t: float) -> None:
        aspect = round(self._app.getAspectRatio(), 3)
        wide, high = 2.0 * max(1.0, aspect), max(1.0, 1.0 / aspect)
        bar = round(0.16 * smooth(t / 0.4), 2)

        def bars(c: Canvas) -> None:
            for side in (1, -1):
                c.image(icons.rounded(0.2, 0.2, 0.0), 0, side * (high - bar / 2), wide + 0.1, bar, (0, 0, 0, 1))
        self._bars.show((aspect, bar) if bar > 0.0 else None, bars)

        card, share = card_at(self.about["cards"], t)
        small = min(1.0, aspect / 1.5)
        self._card.show(card, lambda c: self._write(c, card))
        self._card.at.setScale(small)
        self._card.at.setPos(-0.25 * (1.0 - smooth(share)), 0, -high + 0.44 * small)
        self._card.at.setTransparency(TransparencyAttrib.MAlpha)
        self._card.at.setAlphaScale(smooth(share))

        votes, of = self.about.get("skip", (0, 1))
        asked = self._asked == self.about["began"]
        line = None if t < SKIP_AFTER else f"Skipped {votes} of {of}" if asked else "Skip"

        def button(c: Canvas) -> None:
            w = width_of(line, 0.05)
            c.text(line, -0.05, 0.08, 0.05, PALE, "right")
            if not asked:
                key, long = icons.key_cap("Enter")
                c.image(key, -0.05 - w - 0.03 - 0.035 * long, 0.08, 0.07 * long, 0.07)
        self._skip.show(line, button)
        self._skip.at.setPos(aspect if aspect > 1.0 else 1.0, 0, -high)

    @staticmethod
    def _write(c: Canvas, card: Card) -> None:
        color = colour_of(card.team) if card.team in (TEAM_RED, TEAM_BLUE) else GOLD
        size = min(0.19, 0.19 * 1.9 / max(0.1, width_of(card.title, 0.19)))
        wide = max(width_of(card.over, 0.055), width_of(card.title, size) + (0.2 if card.icon else 0.0), width_of(card.line, 0.07)) + 0.2
        c.plate(0, 0, wide, 0.46, faded(PLATE, 1.25), 0.05)
        c.plate(0, -0.222, wide - 0.1, 0.012, color, 0.005)
        c.text(card.over, 0, 0.16, 0.055, PALE)
        at = 0.1 if card.icon else 0.0
        c.text(card.title, at, 0.03, size, color)
        if card.icon in icons.PICTURES:
            c.icon(card.icon, at - width_of(card.title, size) / 2 - 0.12, 0.03, 0.15, GOLD)
        c.text(card.line, 0, -0.135, 0.07, WHITE)
