"""Small pictures for the screen: drawn here rather than kept in files, white, to be given any colour.

The Android app draws the same ones in Marks.kt and TouchScreen.kt.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from panda3d.core import SamplerState, Texture
from PIL import Image, ImageDraw, ImageFont

from game.hats import PALETTES

FINE = 4  # times finer than it is shown, for smooth edges
SIZE = 128
WHITE = (255, 255, 255, 255)
HEAVY, MEDIUM = "models/fonts/Lato-Heavy.ttf", "models/fonts/Lato-Semibold.ttf"

Point = Tuple[float, float]


def texture(image: Image.Image) -> Texture:
    image = image.convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    t = Texture()
    t.setup2dTexture(*image.size, Texture.T_unsigned_byte, Texture.F_rgba)
    t.setRamImageAs(image.tobytes(), "RGBA")
    t.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    t.setWrapU(SamplerState.WM_clamp)
    t.setWrapV(SamplerState.WM_clamp)
    return t


@lru_cache(maxsize=300)
def rounded(w: float, h: float, corner: float) -> Texture:
    """Return a white plate with round corners, to be given any colour. Sizes are in halves of the screen's height."""
    size, fine = (max(8, int(w * 500)), max(8, int(h * 500))), 2
    image = Image.new("RGBA", (size[0] * fine, size[1] * fine), (255, 255, 255, 0))
    ImageDraw.Draw(image).rounded_rectangle((0, 0, size[0] * fine - 1, size[1] * fine - 1), corner * 500 * fine, (255, 255, 255, 255))
    return texture(image.resize(size, Image.Resampling.LANCZOS))


class Pen:
    """Draws with (0, 0) in the middle, and 1 at the edges, down and to the right."""

    def __init__(self, size: int = SIZE, wide: float = 1.0) -> None:
        self.r = size * FINE / 2
        self.wide = wide  # times as wide as high
        self.image = Image.new("RGBA", (int(size * wide) * FINE, size * FINE), (255, 255, 255, 0))
        self.draw = ImageDraw.Draw(self.image)

    def at(self, x: float, y: float) -> Point:
        return (x + self.wide) * self.r, (y + 1) * self.r

    def line(self, *points: Point, width: float = 0.17, color=WHITE) -> None:
        spots = [self.at(*p) for p in points]
        self.draw.line(spots, color, int(width * self.r), "curve")
        for x, y in spots:  # round ends
            r = width * self.r / 2
            self.draw.ellipse((x - r, y - r, x + r, y + r), color)

    def shape(self, *points: Point, color=WHITE, round_: float = 0.08) -> None:
        self.draw.polygon([self.at(*p) for p in points], color)
        if round_:
            self.line(*points, points[0], width=round_, color=color)

    def dot(self, x: float, y: float, r: float, color=WHITE) -> None:
        self.draw.ellipse((*self.at(x - r, y - r), *self.at(x + r, y + r)), color)

    def ring(self, x: float, y: float, r: float, width: float = 0.17, start: float = 0.0, end: float = 360.0, color=WHITE) -> None:
        """Angles are clockwise from the right."""
        half = width / 2
        self.draw.arc((*self.at(x - r - half, y - r - half), *self.at(x + r + half, y + r + half)), start, end, color, int(width * self.r))

    def box(self, x0: float, y0: float, x1: float, y1: float, corner: float = 0.08, color=WHITE, width: float = 0.0) -> None:
        if width:
            self.draw.rounded_rectangle((*self.at(x0, y0), *self.at(x1, y1)), corner * self.r, None, color, int(width * self.r))
        else:
            self.draw.rounded_rectangle((*self.at(x0, y0), *self.at(x1, y1)), corner * self.r, color)

    def clear(self, draw: Callable[["Pen"], None]) -> None:
        """Cut something out of what is there."""
        other = Pen.__new__(Pen)
        other.r, other.wide, other.image = self.r, self.wide, Image.new("RGBA", self.image.size, (255, 255, 255, 0))
        other.draw = ImageDraw.Draw(other.image)
        draw(other)
        self.image.paste((255, 255, 255, 0), (0, 0), other.image.getchannel("A"))

    def done(self) -> Image.Image:
        return self.image.resize((self.image.width // FINE, self.image.height // FINE), Image.Resampling.LANCZOS)


def _curve(a: Point, b: Point, c: Point, n: int = 16) -> List[Point]:
    """Return places from a to c, pulled towards b."""
    return [tuple((1 - t) ** 2 * p + 2 * t * (1 - t) * q + t * t * r for p, q, r in zip(a, b, c)) for t in (i / n for i in range(n + 1))]


def _around(n: int, r: float, turn: float = -math.pi / 2, x: float = 0.0, y: float = 0.0) -> List[Point]:
    return [(x + r * math.cos(turn + math.tau * i / n), y + r * math.sin(turn + math.tau * i / n)) for i in range(n)]


# ---------- What there is ----------
def _flag(p: Pen) -> None:
    p.line((-0.55, -0.85), (-0.55, 0.88))
    p.shape((-0.45, -0.78), (0.8, -0.3), (-0.45, 0.2))


def _shield(p: Pen) -> None:
    p.shape((0, -0.92), (0.72, -0.64), *_curve((0.72, -0.2), (0.7, 0.55), (0, 0.92)), *_curve((0, 0.92), (-0.7, 0.55), (-0.72, -0.2)), (-0.72, -0.64))


def _crosshair(p: Pen) -> None:
    p.ring(0, 0, 0.58)
    for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        p.line((0.35 * x, 0.35 * y), (0.9 * x, 0.9 * y))


def _eye(p: Pen) -> None:
    p.line(*_curve((-0.88, 0), (0, -1.15), (0.88, 0)), *_curve((0.88, 0), (0, 1.15), (-0.88, 0)), width=0.16)
    p.dot(0, 0, 0.28)


def _point(p: Pen) -> None:
    p.line((0, -0.88), (0, 0.3))
    p.line((-0.48, -0.15), (0, 0.38), (0.48, -0.15))
    p.line((-0.72, 0.82), (0.72, 0.82))


def _other(p: Pen) -> None:
    p.shape((0, -0.7), (0.7, 0), (0, 0.7), (-0.7, 0))


def _blast(p: Pen) -> None:
    p.dot(-0.12, 0.25, 0.64)
    p.box(-0.42, -0.72, 0.18, -0.25, 0.05)
    p.line((0.12, -0.78), (0.75, -0.2), width=0.15)


def _smoke(p: Pen) -> None:
    for x, y, r in ((-0.45, 0.25, 0.42), (0.42, 0.28, 0.4), (-0.05, -0.18, 0.5), (0.0, 0.35, 0.4)):
        p.dot(x, y, r)


def _sensor(p: Pen) -> None:
    p.dot(0, 0.5, 0.2)
    p.ring(0, 0.5, 0.55, 0.17, 215, 325)
    p.ring(0, 0.5, 1.0, 0.17, 220, 320)


def _clock(p: Pen) -> None:
    p.ring(0, 0, 0.75)
    p.line((0, 0), (0, -0.48))
    p.line((0, 0), (0.34, 0.16))


def _low(p: Pen) -> None:
    for top in (-0.55, 0.15):
        p.line((-0.65, top), (0, top + 0.5), (0.65, top), width=0.2)


def _play(p: Pen) -> None:
    p.shape((-0.5, -0.72), (0.75, 0), (-0.5, 0.72), round_=0.18)


def _trophy(p: Pen) -> None:
    p.shape((-0.5, -0.8), (0.5, -0.8), *_curve((0.5, -0.5), (0.45, 0.2), (0, 0.25)), *_curve((0, 0.25), (-0.45, 0.2), (-0.5, -0.5)))
    p.ring(-0.5, -0.45, 0.27, 0.12, 90, 270)
    p.ring(0.5, -0.45, 0.27, 0.12, 270, 90)
    p.line((0, 0.2), (0, 0.62), width=0.18)
    p.box(-0.42, 0.62, 0.42, 0.85, 0.06)


def _gear(p: Pen) -> None:
    for x, y in _around(8, 0.72):
        p.line((0, 0), (x, y), width=0.3)
    p.dot(0, 0, 0.6)
    p.clear(lambda q: q.dot(0, 0, 0.26))


def _servers(p: Pen) -> None:
    for y in (-0.55, 0.0, 0.55):
        p.box(-0.8, y - 0.21, 0.8, y + 0.21, 0.1)
        p.clear(lambda q, y=y: (q.dot(-0.52, y, 0.085), q.line((0.05, y), (0.5, y), width=0.09)))


def _door(p: Pen) -> None:
    p.line((0.1, -0.78), (-0.65, -0.78), (-0.65, 0.78), (0.1, 0.78))
    p.line((-0.2, 0), (0.78, 0))
    p.line((0.45, -0.35), (0.8, 0), (0.45, 0.35))


def _people(p: Pen) -> None:
    for x, r, y in ((-0.45, 0.24, -0.3), (0.45, 0.24, -0.3)):
        p.dot(x, y, r)
        p.shape(*_curve((x - 0.42, 0.65), (x - 0.4, 0.02), (x, 0.02)), *_curve((x, 0.02), (x + 0.4, 0.02), (x + 0.42, 0.65)), round_=0.05)


def _person(p: Pen) -> None:
    p.dot(0, -0.38, 0.36)
    p.shape(*_curve((-0.68, 0.8), (-0.66, 0.1), (0, 0.1)), *_curve((0, 0.1), (0.66, 0.1), (0.68, 0.8)), round_=0.05)


def _join(p: Pen) -> None:
    p.dot(-0.3, -0.35, 0.32)
    p.shape(*_curve((-0.88, 0.7), (-0.86, 0.1), (-0.3, 0.1)), *_curve((-0.3, 0.1), (0.26, 0.1), (0.28, 0.7)), round_=0.05)
    p.line((0.62, -0.5), (0.62, 0.1), width=0.16)
    p.line((0.32, -0.2), (0.92, -0.2), width=0.16)


def _speaker(p: Pen) -> None:
    p.shape((-0.85, -0.25), (-0.5, -0.25), (-0.05, -0.65), (-0.05, 0.65), (-0.5, 0.25), (-0.85, 0.25))
    p.ring(-0.1, 0, 0.42, 0.15, 315, 45)
    p.ring(-0.1, 0, 0.8, 0.15, 315, 45)


def _note(p: Pen) -> None:
    p.dot(-0.48, 0.55, 0.26)
    p.dot(0.5, 0.38, 0.26)
    p.line((-0.28, 0.5), (-0.28, -0.6), (0.7, -0.78), (0.7, 0.35), width=0.16)
    p.line((-0.28, -0.4), (0.7, -0.58), width=0.2)


def _headphones(p: Pen) -> None:
    p.ring(0, 0.05, 0.68, 0.16, 180, 360)
    for x in (-0.68, 0.68):
        p.box(x - 0.2, 0.05, x + 0.2, 0.72, 0.16)


def _screen(p: Pen) -> None:
    p.box(-0.88, -0.7, 0.88, 0.42, 0.1, width=0.15)
    p.line((0, 0.42), (0, 0.72))
    p.line((-0.42, 0.76), (0.42, 0.76))


def _shadow(p: Pen) -> None:
    p.dot(0, 0, 0.5)
    p.clear(lambda q: q.draw.pieslice((*q.at(-0.38, -0.38), *q.at(0.38, 0.38)), 270, 90, WHITE))
    for x, y in _around(8, 0.9):
        p.line((0.78 * x, 0.78 * y), (x, y), width=0.13)


def _gauge(p: Pen) -> None:
    p.ring(0, 0.25, 0.78, 0.16, 180, 360)
    p.line((0, 0.25), (0.42, -0.2), width=0.16)
    p.dot(0, 0.25, 0.15)


def _mouse(p: Pen, lit: int = 0) -> None:
    p.box(-0.52, -0.88, 0.52, 0.88, 0.5, width=0.13)
    p.line((0, -0.82), (0, -0.1), width=0.1)
    p.line((-0.45, -0.1), (0.45, -0.1), width=0.1)
    if lit:
        p.shape(*((lit * x, y) for x, y in ((0.06, -0.78), *_curve((0.06, -0.78), (0.42, -0.72), (0.44, -0.36)), (0.44, -0.12), (0.06, -0.12))), round_=0.02)


def _up_down(p: Pen) -> None:
    for x, way in ((-0.4, -1), (0.4, 1)):
        p.line((x, -0.72 * way), (x, 0.72 * way))
        p.line((x - 0.3, 0.4 * way), (x, 0.75 * way), (x + 0.3, 0.4 * way))


def _wide(p: Pen) -> None:
    p.line((0.85, -0.7), (-0.75, 0.55), (0.85, 0.55), width=0.15)
    p.ring(-0.75, 0.55, 0.85, 0.13, 322, 360)


def _map(p: Pen) -> None:
    p.shape((-0.85, -0.5), (-0.3, -0.75), (-0.3, 0.5), (-0.85, 0.75))
    p.shape((-0.17, -0.75), (0.25, -0.5), (0.25, 0.75), (-0.17, 0.5))
    p.shape((0.38, -0.5), (0.85, -0.75), (0.85, 0.5), (0.38, 0.75))


def _bars(p: Pen) -> None:
    for x, top in ((-0.6, 0.1), (0.0, -0.75), (0.6, -0.3)):
        p.box(x - 0.19, top, x + 0.19, 0.78, 0.07)


def _signal(p: Pen) -> None:
    for i, top in enumerate((0.35, 0.0, -0.35, -0.7)):
        p.box(-0.85 + 0.45 * i, top, -0.53 + 0.45 * i, 0.72, 0.05)


def _star(p: Pen) -> None:
    p.shape(*(q for a, b in zip(_around(5, 0.88), _around(5, 0.4, -math.pi / 2 + math.pi / 5)) for q in (a, b)))


def _plus(p: Pen) -> None:
    p.line((-0.65, 0), (0.65, 0), width=0.22)
    p.line((0, -0.65), (0, 0.65), width=0.22)


def _cross(p: Pen) -> None:
    p.line((-0.58, -0.58), (0.58, 0.58), width=0.24)
    p.line((0.58, -0.58), (-0.58, 0.58), width=0.24)


def _back(p: Pen) -> None:
    p.line((0.8, 0), (-0.7, 0), width=0.2)
    p.line((-0.2, -0.55), (-0.75, 0), (-0.2, 0.55), width=0.2)


def _again(p: Pen) -> None:
    p.ring(0, 0, 0.62, 0.18, 300, 210)
    p.shape((0.02, -0.92), (0.62, -0.62), (0.08, -0.25))


def _key(p: Pen) -> None:
    p.ring(-0.45, 0, 0.32, 0.18)
    p.line((-0.1, 0), (0.85, 0), width=0.18)
    p.line((0.45, 0), (0.45, 0.32), width=0.16)
    p.line((0.78, 0), (0.78, 0.38), width=0.16)


def _pen(p: Pen) -> None:
    p.shape((0.45, -0.85), (0.85, -0.45), (-0.4, 0.8), (-0.85, 0.85), (-0.8, 0.4))


def _child(p: Pen) -> None:
    p.dot(0, 0, 0.82)
    p.clear(lambda q: (q.dot(-0.28, -0.18, 0.11), q.dot(0.28, -0.18, 0.11), q.ring(0, 0.05, 0.42, 0.13, 25, 155)))


def _down(p: Pen) -> None:
    p.line((0, -0.8), (0, 0.65), width=0.2)
    p.line((-0.5, 0.2), (0, 0.72), (0.5, 0.2), width=0.2)


def _bulb(p: Pen) -> None:
    p.dot(0, -0.25, 0.56)
    p.box(-0.26, 0.15, 0.26, 0.5, 0.05)
    p.box(-0.22, 0.58, 0.22, 0.86, 0.1)


def _robot(p: Pen) -> None:
    """The head of one, for who is still in the round."""
    p.box(-0.72, -0.5, 0.72, 0.72, 0.28)
    p.line((0, -0.5), (0, -0.85), width=0.13)
    p.dot(0, -0.82, 0.14)
    p.clear(lambda q: q.box(-0.46, -0.14, 0.46, 0.24, 0.18))


def _pulse(p: Pen) -> None:
    p.box(-1.25, -0.3, 0.75, 0.15, 0.1)
    p.box(0.7, -0.18, 1.6, 0.02, 0.05)
    p.box(1.45, -0.27, 1.72, 0.11, 0.05)
    p.shape((-1.25, -0.22), (-1.75, -0.1), (-1.75, 0.42), (-1.1, 0.12))
    p.shape((-0.72, 0.12), (-0.3, 0.12), (-0.48, 0.78), (-0.88, 0.78))
    p.box(-0.1, 0.12, 0.25, 0.6, 0.06)
    p.box(-0.75, -0.52, 0.1, -0.36, 0.06)


def _scatter(p: Pen) -> None:
    p.box(-1.0, -0.36, 0.55, 0.22, 0.14)
    p.shape((0.5, -0.3), (1.1, -0.5), (1.1, 0.36), (0.5, 0.16))
    p.box(1.06, -0.62, 1.34, 0.48, 0.07)
    p.shape((-1.0, -0.25), (-1.55, -0.05), (-1.55, 0.5), (-0.85, 0.18))
    p.shape((-0.55, 0.18), (-0.12, 0.18), (-0.3, 0.82), (-0.72, 0.82))
    p.box(0.1, 0.3, 0.75, 0.52, 0.1)


def _longshot(p: Pen) -> None:
    p.box(-1.1, -0.2, 0.35, 0.16, 0.08)
    p.box(0.3, -0.12, 1.78, 0.02, 0.04)
    p.box(1.6, -0.2, 1.85, 0.1, 0.04)
    p.shape((-1.1, -0.14), (-1.82, -0.04), (-1.82, 0.42), (-1.0, 0.12))
    p.shape((-0.7, 0.12), (-0.34, 0.12), (-0.5, 0.72), (-0.84, 0.72))
    p.box(-0.85, -0.66, 0.25, -0.36, 0.13)
    p.line((-0.55, -0.4), (-0.55, -0.15), width=0.12)
    p.line((0.0, -0.4), (0.0, -0.15), width=0.12)


def _caret(p: Pen) -> None:
    """Points down at a teammate."""
    p.shape((-0.72, -0.42), (0.72, -0.42), (0, 0.5), color=(0, 0, 0, 200), round_=0.34)
    p.shape((-0.72, -0.42), (0.72, -0.42), (0, 0.5))


def _hit(p: Pen) -> None:
    for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        p.line((0.38 * x, 0.38 * y), (0.85 * x, 0.85 * y), width=0.15)


PICTURES: Dict[str, Callable[[Pen], None]] = {
    "flag": _flag, "shield": _shield, "crosshair": _crosshair, "eye": _eye, "point": _point, "other": _other, "blast": _blast, "smoke": _smoke, "sensor": _sensor,
    "clock": _clock, "low": _low, "play": _play, "trophy": _trophy, "gear": _gear, "servers": _servers, "door": _door, "people": _people, "person": _person, "join": _join,
    "speaker": _speaker, "note": _note, "headphones": _headphones, "screen": _screen, "shadow": _shadow, "gauge": _gauge, "mouse": _mouse,
    "mouse left": lambda p: _mouse(p, -1), "mouse right": lambda p: _mouse(p, 1), "up down": _up_down, "wide": _wide, "map": _map, "bars": _bars, "signal": _signal,
    "star": _star, "plus": _plus, "cross": _cross, "back": _back, "again": _again, "key": _key, "pen": _pen, "child": _child, "down": _down, "bulb": _bulb, "robot": _robot, "hit": _hit, "caret": _caret,
    "pulse": _pulse, "scatter": _scatter, "longshot": _longshot,
}
LONG = {"pulse": 2.0, "scatter": 2.0, "longshot": 2.0}  # times as wide as high
JOBS = {"take": "flag", "escort": "shield", "hunt": "crosshair", "go": "eye", "carry": "point"}  # of the commander's hints


@lru_cache(maxsize=None)
def icon(name: str) -> Texture:
    pen = Pen(wide=LONG.get(name, 1.0))
    PICTURES[name](pen)
    return texture(pen.done())


@lru_cache(maxsize=None)
def disc(edge: float = 0.0) -> Texture:
    """Return a full circle, or only its edge if that has a width."""
    pen = Pen(192)
    pen.ring(0, 0, 0.98 - edge / 2, edge) if edge else pen.dot(0, 0, 0.98)
    return texture(pen.done())


@lru_cache(maxsize=None)
def swatch(name: Optional[str], chosen: bool = False) -> Texture:
    """Return a round spot for one of the PALETTES of game/hats.py, or for leaving it as usual."""
    pen = Pen(96)
    pen.dot(0, 0, 0.98, WHITE if chosen else (255, 255, 255, 70))
    pen.dot(0, 0, 0.84, (20, 20, 40, 255))
    if name is None:
        pen.line((-0.4, 0.4), (0.4, -0.4), width=0.14, color=(200, 200, 220, 255))
    else:
        bands, six = PALETTES[name]
        for i in range(72):
            first, share = i // 12, 0.0 if bands else i % 12 / 12
            light = [(1 - share) * a + share * b for a, b in zip(six[first], six[(first + 1) % 6])]
            pen.draw.pieslice((*pen.at(-0.76, -0.76), *pen.at(0.76, 0.76)), 5 * i - 90, 5 * i - 84, (*(round(255 * v ** (1 / 2.2)) for v in light), 255))
    return texture(pen.done())


@lru_cache(maxsize=None)
def marker(job: str) -> Texture:
    """Return what hangs over the place that the commander means: a picture on a dark disc, to stand out before any wall."""
    pen = Pen()
    pen.dot(0, 0, 0.98, (0, 0, 0, 255))
    pen.dot(0, 0, 0.9, (214, 255, 72, 255))
    pen.dot(0, 0, 0.77, (20, 20, 34, 255))
    small = Pen(56)
    PICTURES[JOBS.get(job, "other")](small)
    image, inner = pen.done(), small.done()
    image.alpha_composite(inner, ((SIZE - 56) // 2, (SIZE - 56) // 2))
    return texture(image)


@lru_cache(maxsize=None)
def arrow() -> Texture:
    """Goes around a marker that is out of sight, and points up."""
    pen = Pen()
    for color, more in (((0, 0, 0, 255), 0.12), ((214, 255, 72, 255), 0.02)):
        pen.shape((0, -0.9), (0.38, -0.48), *_curve((0.38, -0.48), (0, -0.66), (-0.38, -0.48)), color=color, round_=more)
    return texture(pen.done())


@lru_cache(maxsize=None)
def edge_glow() -> Texture:
    """Return what is clear in the middle and gets thicker towards the edges."""
    size = 96
    image = Image.new("RGBA", (size, size))
    image.putdata([(255, 255, 255, int(255 * max(0.0, max(abs(2 * (x + 0.5) / size - 1), abs(2 * (y + 0.5) / size - 1)) - 0.72) / 0.28)) for y in range(size) for x in range(size)])
    return texture(image)


@lru_cache(maxsize=None)
def key_cap(text: str) -> Tuple[Texture, float]:
    """Return a key of the keyboard, and how wide it is for a height of 1."""
    font = ImageFont.truetype(HEAVY, int(SIZE * FINE * (0.46 if len(text) < 2 else 0.36)))
    wide = max(1.0, (font.getlength(text) / FINE / SIZE) + 0.5)
    pen = Pen(wide=wide)
    w = pen.wide
    pen.box(-w + 0.03, -0.97, w - 0.03, 0.97, 0.3, (120, 122, 158, 255))
    pen.box(-w + 0.03, -0.97, w - 0.03, 0.75, 0.3, (222, 224, 240, 255))
    pen.box(-w + 0.11, -0.89, w - 0.11, 0.67, 0.24, (246, 247, 255, 255))
    x, y = pen.at(0, -0.1)
    pen.draw.text((x, y), text, (30, 32, 58, 255), font, "mm")
    image = pen.done()
    return texture(image), image.width / image.height


def sheet_of_all() -> Image.Image:
    """Return all pictures side by side, to look at."""
    names, cell = list(PICTURES), 150
    out = Image.new("RGB", (9 * cell, (len(names) // 9 + 1) * cell), (30, 32, 58))
    font = ImageFont.truetype(MEDIUM, 15)
    for i, name in enumerate(names):
        pen = Pen(wide=LONG.get(name, 1.0))
        PICTURES[name](pen)
        image = pen.done()
        image.thumbnail((120, 110))
        x, y = i % 9 * cell, i // 9 * cell
        out.paste(image, (x + (cell - image.width) // 2, y + 8), image)
        ImageDraw.Draw(out).text((x + cell / 2, y + 135), name, (200, 200, 220), font, "mm")
    return out
