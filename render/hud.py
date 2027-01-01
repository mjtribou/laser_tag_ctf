"""What is on the screen during a match, other than the mini map: mostly pictures, as in the Android app (TouchScreen.kt)."""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from panda3d.core import CardMaker, NodePath, Point3, TransparencyAttrib

from game import gadgets
from game.blasters import ABOUT, BLASTERS
from game.constants import TEAM_BLUE, TEAM_RED

from . import icons
from .canvas import BLUE, DIM, GOLD, GREEN, LIME, ORANGE, PALE, PLATE, RED, WHITE, Canvas, Color, Part
from .guide import Guide, on_screen

TEAMS: Dict[Optional[int], Color] = {TEAM_RED: RED, TEAM_BLUE: BLUE}
HURT, LANDED, PULSE = 0.45, 0.22, 0.5  # seconds
CARD = (0.72, 0.22)  # of what there is to choose from
Bits = Sequence[Tuple[str, Any]]


def faded(color: Color, share: float) -> Color:
    return (*color[:3], color[3] * share)


def colour_of(team: Optional[int]) -> Color:
    return TEAMS.get(team, WHITE)


class Feed:
    """A few lines of news, the newest at the top."""

    def __init__(self, parent: NodePath, x: float, y: float, align: str, size: float, most: int, lasts: float) -> None:
        self.root = parent.attachNewNode("feed")
        self.root.setPos(x, 0, y)
        self._align, self._size, self._most, self._lasts = align, size, most, lasts
        self.lines: List[Tuple[Part, float]] = []

    def add(self, bits: Bits, now: Optional[float] = None) -> None:
        """Add words and pictures, as in Canvas.row, each with the team whose colour it gets."""
        part = Part(self.root)
        part.show(tuple(bits), lambda c: c.row([(what, colour_of(team)) for what, team in bits], 0, 0, self._size, self._align))
        self.lines.insert(0, (part, time.time() if now is None else now))
        for old, _ in self.lines[self._most:]:
            old.at.removeNode()
        del self.lines[self._most:]
        self._place()

    def _place(self) -> None:
        for i, (part, _) in enumerate(self.lines):
            part.at.setZ(-1.75 * self._size * i)

    def move_to(self, y: float) -> None:
        self.root.setZ(y)

    def prune(self, now: float) -> None:
        for part, since in self.lines:
            age = now - since
            part.at.setTransparency(TransparencyAttrib.MAlpha)
            part.at.setAlphaScale(max(0.0, min(1.0, 2.0 * (self._lasts - age))))
            if age >= self._lasts:
                part.at.removeNode()
        self.lines = [line for line in self.lines if now - line[1] < self._lasts]
        self._place()


class Banner(NamedTuple):
    """What is announced in the middle: who won, a capture, or that a round is about to begin."""
    title: str = ""
    team: Optional[int] = None
    icon: str = ""  # before the words below
    below: str = ""
    count: Optional[int] = None  # a big number, counting down
    share: Optional[float] = None  # how much of it is over, or of the capture is done
    point: str = ""  # where the capture is
    compact: bool = False  # out of the way of the fight


class Hud:
    def __init__(self, app: Any, feed_size: float = 0.045, feed_most: int = 6, feed_lasts: float = 4.0, news_y: float = 0.3) -> None:
        self._app = app
        self.root = app.aspect2d.attachNewNode("hud")
        self.root.setBin("unsorted", 0)  # in the order of drawing
        top, bottom, corner = (self.root.attachNewNode(n) for n in ("top", "bottom", "corner"))
        self._top, self._bottom, self._corner = top, bottom, corner
        self._edge = self._make_edge()
        self._marker = self.root.attachNewNode("marker")
        self._mark, self._metres = Part(self._marker), Part(self._marker)
        self.scores, self.hint, self.banner = Part(top, 0, -0.11), Part(top, 0, -0.29), Part(self.root)
        self.watched, self.health = Part(bottom, 0, 0.11), Part(bottom, 0, 0.09)
        self.ammo, self.gadget, self.blaster = Part(corner, -0.25, 0.25), Part(corner, -0.57, 0.19), Part(corner, -0.25, 0.53)
        self.cards, self.notice = Part(self.root, 0, -0.18), Part(self.root, 0, 0.2)
        self.hit = Part(self.root)
        self.hit.show("hit", lambda c: c.icon("hit", 0, 0, 0.12, GOLD))
        self.hit.at.setTransparency(TransparencyAttrib.MAlpha)
        self.hit.at.hide()
        self.news = Feed(app.a2dTopLeft, 0.035, news_y, "left", feed_size, feed_most, feed_lasts)
        self.tags = Feed(app.a2dTopRight, -0.035, -0.06, "right", feed_size, feed_most, feed_lasts)
        for feed in (self.news, self.tags):
            feed.root.setBin("unsorted", 0)
        for name in icons.PICTURES:  # now, rather than in the middle of a fight
            icons.icon(name)
        for job in icons.JOBS:
            icons.marker(job)
        icons.arrow()
        self.guide = Guide()
        self.hints_on = True
        self._hurt_at = self._landed_at = -math.inf
        self._health, self._landed = 0.0, None
        self._waits = 0.0  # seconds for the gadget to be there again, in all
        self._side, self._seen = 1.0, 0.0
        self.fit()

    def _make_edge(self) -> NodePath:
        card = CardMaker("hurt")
        card.setFrameFullscreenQuad()
        path = self._app.render2d.attachNewNode(card.generate())
        path.setTexture(icons.edge_glow())
        path.setTransparency(TransparencyAttrib.MAlpha)
        path.setBin("background", 5)
        path.hide()
        return path

    def fit(self) -> None:
        """Put everything where it belongs in a window of this shape."""
        aspect = self._app.getAspectRatio()
        high = max(1.0, 1.0 / aspect)
        small = min(1.0, aspect / 1.5)
        for node, x, z in ((self._top, 0, high), (self._bottom, 0, -high), (self._corner, aspect, -high)):
            node.setPos(x, 0, z)
            node.setScale(small)
        for part in (self.cards, self.banner, self.notice):
            part.at.setScale(small)

    def show(self) -> None:
        for node in (self.root, self.news.root, self.tags.root):
            node.show()

    def hide(self) -> None:
        for node in (self.root, self.news.root, self.tags.root):
            node.hide()

    def words(self) -> str:
        """Return everything that is written on the screen now."""
        parts = (self.scores, self.hint, self.banner, self.watched, self.health, self.ammo, self.gadget, self.blaster, self.cards, self.notice, *(p for f in (self.news, self.tags) for p, _ in f.lines))
        return " ".join(w for p in parts for w in p.words)

    # ---------- Along the top ----------
    def show_scores(self, wins: Mapping[int, int], clock: str, hurry: bool, left: Optional[Mapping[int, int]], of: Mapping[int, int], own: Optional[int]) -> None:
        """Show the score, the time left in the round, and a robot's head for everyone in it: full for those who still play."""
        def draw(c: Canvas) -> None:
            most = max([0, *of.values()]) if left is not None else 0
            step = 0.084
            heads = most * step + 0.05 if most else 0.0
            c.plate(0, 0, 0.74 + 2 * heads, 0.15, PLATE, 0.04)
            for team, side in ((TEAM_RED, -1), (TEAM_BLUE, 1)):
                c.text(str(wins.get(team, 0)), 0.27 * side, 0, 0.12, TEAMS[team])
                if team == own:
                    c.plate(0.27 * side, -0.063, 0.09, 0.01, TEAMS[team], 0.005)
                for i in range(of.get(team, 0) if most else 0):
                    c.icon("robot", side * (0.41 + step * i), 0, 0.074, TEAMS[team] if i < left.get(team, 0) else (1, 1, 1, 0.2))
            if clock:
                c.text(clock, 0, 0, 0.1, RED if hurry else WHITE)
            else:
                c.icon("clock", 0, 0, 0.07, DIM)
        self.scores.show((tuple(wins.items()), clock, hurry, left and tuple(left.items()), tuple(of.items()), own), draw)

    def show_hint(self, now: float) -> None:
        """Write what the commander would have you do."""
        hint = self.guide.hint if self.hints_on else None
        soon = self.guide.soon(now) if hint is not None else None

        def draw(c: Canvas) -> None:
            bits = [(":" + icons.JOBS.get(hint.get("job"), "other"), LIME), (str(hint["text"])[:60], WHITE)]
            bits += [(":" + name, LIME) for name, there in (("low", hint.get("low")), ("blast", hint.get("grenade"))) if there]
            if soon is not None:
                bits += [(":clock", LIME), (f"{soon} s" if soon else "now", LIME)]
            c.row(bits, 0, 0, 0.055, plate=faded(PLATE, 1.2))
            if hint.get("plan"):
                c.icon("people", -0.5 * 0.55 * 0.036 * len(hint["plan"]) - 0.035, -0.072, 0.042, DIM)
                c.text(str(hint["plan"])[:40], 0, -0.072, 0.036, PALE)
        key = None if hint is None else (hint.get("n"), hint.get("job"), hint["text"], bool(hint.get("low")), bool(hint.get("grenade")), hint.get("plan"), soon)
        self.hint.show(key, draw)
        age = (now - self.guide.since) / PULSE
        self.hint.at.setScale(1.0 + (0.2 * math.sin(math.pi * age) if 0.0 < age < 1.0 else 0.0))

    def show_marker(self, now: float, dt: float, shown: bool) -> None:
        """Hang a picture over the place that the commander means, or an arrow towards it."""
        guide, app = self.guide, self._app
        if not (shown and self.hints_on) or guide.at is None:
            self._marker.hide()
            self._seen = 0.0
            return
        spot = app.cam.getRelativePoint(app.render, Point3(*guide.at))
        aspect = app.getAspectRatio()
        at = on_screen(spot.x, spot.y, spot.z, math.tan(math.radians(app.camLens.getVfov()) / 2), aspect, self._side)
        if at.angle is not None and abs(at.x) > 1e-3:
            self._side = math.copysign(1.0, at.x)
        # Faint around the crosshair, so that it never hides whom you aim at.
        free = 1.0 if at.angle is not None else 0.15 + 0.85 * max(0.0, min(1.0, (math.hypot(at.x, at.y) - 0.13) / 0.25))
        self._seen += (0.95 * guide.clear * free - self._seen) * (1.0 - math.exp(-14.0 * dt))
        if self._seen < 0.02:
            self._marker.hide()
            return
        job = "go" if guide.watching else str(guide.hint.get("job"))

        def draw(c: Canvas) -> None:
            if at.angle is not None:
                c.image(icons.arrow(), 0, 0, 0.245, 0.245).setR(at.angle)
            c.image(icons.marker(job), 0, 0, 0.14, 0.14)
        self._mark.show((job, at.angle and round(at.angle)), draw)
        metres = None if guide.watching else round(guide.distance)
        over = at.angle is not None and abs(at.angle) > 90  # above an arrow that points down
        self._metres.show(None if metres is None else (metres, over), lambda c: c.text(f"{metres} m", 0, 0.125 if over else -0.125 if at.angle is not None else -0.105, 0.05))
        age = (now - guide.since) / PULSE
        self._marker.show()
        self._marker.setPos(at.x, 0, at.y)
        self._marker.setScale((0.8 if guide.watching else 1.0) * (1.0 + (0.45 * math.sin(math.pi * age) if 0.0 < age < 1.0 else 0.0)))
        self._marker.setTransparency(TransparencyAttrib.MAlpha)
        self._marker.setAlphaScale(self._seen)

    # ---------- In the middle ----------
    def show_banner(self, b: Banner) -> None:
        def draw(c: Canvas) -> None:
            color = colour_of(b.team)
            if b.compact:
                c.plate(0, 0.55, 0.9, 0.13)
                c.icon("flag", -0.37, 0.55, 0.075, color)
                c.image(icons.disc(), 0.36, 0.55, 0.1, 0.1, color)
                c.text(b.point, 0.36, 0.55, 0.07)
                c.plate(0, 0.55, 0.56, 0.045, (0, 0, 0, 0.6), 0.02)
                wide = max(0.045, 0.56 * (b.share or 0.0))
                c.plate(-0.28 + wide / 2, 0.55, wide, 0.045, color, 0.02)
                return
            y = 0.52
            if b.title:
                c.text(b.title, 0, y, 0.13 if b.count is None else 0.085, color)
            if b.count is not None:
                c.image(icons.disc(), 0, 0.32, 0.25, 0.25, PLATE)
                c.pie(icons.disc(0.1), 0, 0.32, 0.125, b.share or 0.0, LIME if b.team is None else color)
                c.text(str(b.count), 0, 0.32, 0.14)
            if b.below:
                c.row([*([(":" + b.icon, color)] if b.icon else []), (b.below, WHITE)], 0, 0.125 if b.count is not None else y - 0.125, 0.058)
        self.banner.show(b if b != Banner() else None, draw)

    def show_cards(self, blaster: Optional[str], gadget: Optional[str]) -> None:
        """Show what there is to choose, and what is chosen. None for both puts the cards away."""
        def draw(c: Canvas) -> None:
            w, h = CARD
            rows = ((BLASTERS, ABOUT, blaster, 1, 0.0), (gadgets.GADGETS, gadgets.ABOUT, gadget, 1 + len(BLASTERS), -h - 0.03))
            for kinds, about, chosen, first, y in rows:
                for i, kind in enumerate(kinds):
                    x, lit = (i - 1) * (w + 0.03), kind == chosen
                    c.plate(x, y, w, h, WHITE if lit else (1, 1, 1, 0.25))
                    c.plate(x, y, w - 0.012, h - 0.012, (0.10, 0.25, 0.52, 1.0) if lit else (0.05, 0.05, 0.13, 0.92), 0.026)
                    long = kind in icons.LONG
                    c.icon(kind, x - w / 2 + (0.15 if long else 0.1), y - 0.005, 0.12 if long else 0.1, WHITE if lit else PALE)
                    at = x - w / 2 + (0.29 if long else 0.19)
                    name, what = about[kind]
                    c.text(name, at, y + 0.06, 0.06, WHITE, "left")
                    c.text(what, at, y + 0.006, 0.036, PALE, "left", heavy=False, wrap=w / 2 + x - at - 0.02)
                    key, wide = icons.key_cap(str(first + i))
                    c.image(key, x + w / 2 - 0.05, y + 0.06, 0.06 * wide, 0.06)
        self.cards.show(None if blaster is None else (blaster, gadget), draw)

    def show_notice(self, what: str) -> None:
        self.notice.show(what or None, lambda c: c.row([(":signal", ORANGE), (what, WHITE)], 0, 0, 0.065, plate=faded(PLATE, 1.6)))

    # ---------- Along the bottom ----------
    def show_health(self, health: float, most: int, alive: bool, now: float) -> None:
        """Show a bar for every hit you can still take, and a red edge around the screen when you lose one."""
        if alive and health < self._health:
            self._hurt_at = now
        self._health = health
        fade = 1.0 - (now - self._hurt_at) / HURT
        self._edge.show() if fade > 0.0 else self._edge.hide()
        self._edge.setColorScale(1.0, 0.13, 0.1, max(0.0, 0.8 * fade))

        def draw(c: Canvas) -> None:
            w, h, gap = 0.17, 0.042, 0.022
            left = -(most * (w + gap) - gap) / 2
            color = RED if health <= 1 else GREEN
            c.icon("plus", left - 0.05, 0, 0.06, color)
            for i in range(most):
                x, full = left + i * (w + gap), max(0.0, min(1.0, health - i))  # a scatter takes off halves
                c.plate(x + w / 2, 0, w + 0.008, h + 0.008, (1, 1, 1, 0.55), 0.016)
                c.plate(x + w / 2, 0, w, h, (0.03, 0.03, 0.09, 0.9), 0.012)
                if full > 0.0:
                    c.plate(x + w * full / 2, 0, w * full, h, color, 0.012)
        self.health.show((health, most) if alive and most > 1 else None, draw)

    def show_landed(self, landed: Optional[int], now: float) -> None:
        """Mark the hits that you land. ``landed`` is how many there have been."""
        if landed is not None:
            if self._landed is not None and landed > self._landed:
                self._landed_at = now
            self._landed = landed
        fade = 1.0 - (now - self._landed_at) / LANDED
        if fade <= 0.0:
            self.hit.at.hide()
            return
        self.hit.at.show()
        self.hit.at.setAlphaScale(min(1.0, 1.6 * fade))
        self.hit.at.setScale(1.0 + 0.35 * fade)

    def show_ammo(self, left: int, magazine: int, reloading: Optional[float]) -> None:
        """Show the shots left and a ring of them, or how far reloading is, from 0 to 1."""
        step = None if reloading is None else round(40 * reloading)

        def draw(c: Canvas) -> None:
            c.image(icons.disc(), 0, 0, 0.34, 0.34, PLATE)
            c.image(icons.disc(0.09), 0, 0, 0.34, 0.34, (1, 1, 1, 0.16))
            if step is None:
                low = left <= magazine / 4
                c.pie(icons.disc(0.09), 0, 0, 0.17, left / max(1, magazine), RED if low else WHITE)
                c.text(str(left), 0, 0, 0.15, RED if low else WHITE)
            else:
                c.pie(icons.disc(0.09), 0, 0, 0.17, step / 40, ORANGE)
                c.icon("again", 0, 0, 0.15, ORANGE)
        self.ammo.show((left, magazine, step), draw)

    def show_gadget(self, kind: str, ready: int, wait: float, pull: float) -> None:
        """Show your gadget, how long until there is another, and how far you would throw it, from 0 to 1."""
        self._waits = 0.0 if ready else max(self._waits, wait)
        seconds, step = (0, round(30 * pull)) if ready else (math.ceil(wait), 0)

        def draw(c: Canvas) -> None:
            c.image(icons.disc(), 0, 0, 0.22, 0.22, PLATE)
            c.image(icons.disc(0.1), 0, 0, 0.22, 0.22, (1, 1, 1, 0.75 if ready and not step else 0.16))
            if step:
                c.pie(icons.disc(0.14), 0, 0, 0.11, step / 30, ORANGE)
            if not ready:
                c.pie(icons.disc(0.1), 0, 0, 0.11, 1.0 - seconds / max(1.0, self._waits), DIM)
                c.icon(kind, 0, 0, 0.11, (1, 1, 1, 0.13))
                c.text(str(seconds), 0, 0, 0.085, PALE)
            else:
                c.icon(kind, 0, 0, 0.11)
                c.text(str(ready), 0.085, 0.085, 0.05) if ready > 1 else None
            c.icon("mouse right", -0.155, -0.06, 0.07, faded(WHITE, 0.6))
        self.gadget.show((kind, ready, seconds, step), draw)

    def show_blaster(self, kind: str, next_one: Optional[str], taken: bool) -> None:
        """Show your blaster, and the one that you have chosen if that is another: for the next round, or ``taken`` by others."""
        def draw(c: Canvas) -> None:
            c.icon(kind, 0, 0, 0.15)
            if next_one is not None:
                c.row([(":cross" if taken else ":clock", RED if taken else LIME), (":" + next_one, faded(WHITE, 0.45 if taken else 0.9))], 0, 0.115, 0.05)
        self.blaster.show((kind, next_one, taken), draw)

    def show_watched(self, name: Optional[str], team: Optional[int]) -> None:
        self.watched.show(name and (name, team), lambda c: c.row([(":eye", WHITE), (name, colour_of(team)), (":mouse left", DIM), (":play", DIM)], 0, 0, 0.065, plate=faded(PLATE, 1.3)))

    def own(self, shown: bool) -> None:
        """Show what belongs to a player of your own, or not."""
        for part in (self.ammo, self.gadget, self.blaster, self.health):
            part.at.show() if shown else part.at.hide()
