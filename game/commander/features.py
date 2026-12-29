"""Turns what a commander knows into numbers for a network, and its outputs back into orders.

The layout is the same for both teams, any arena and any number of robots. A
mirrored view swaps left and right in both directions, which is a different
arena as far as the network can tell.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from .orders import DEPTHS, PLACES, Job, Lane, Order, Stance, depth_of, lane_of, place
from .situation import FlagState, Situation

VERSION = 1  # change it with the layout, so that old networks are refused rather than misled
HEADS = {"keep": 2, "job": len(Job), "place": PLACES, "lane": len(Lane), "stance": len(Stance)}
OUTPUTS = sum(HEADS.values())
MATE, ENEMY, WHOLE = 29, 9, 27  # numbers for each mate, each enemy and the whole situation
SKILL = slice(10, 13)  # where a mate's wits, aim and eyes are
MEMORY = 12.0  # seconds that an enemy seen is remembered


@dataclass
class View:
    """A situation in numbers. The rows of ``mates`` start with those the commander can order, in ``pids``."""

    pids: Tuple[int, ...]
    mates: np.ndarray
    enemies: np.ndarray
    whole: np.ndarray


def head_slices(heads: Mapping[str, int]) -> Dict[str, slice]:
    out, start = {}, 0
    for name, size in heads.items():
        out[name] = slice(start, start + size)
        start += size
    return out


SLICES = head_slices(HEADS)


@dataclass(frozen=True)
class Layout:
    """What goes into a network and comes out of it, which differs from one kind of game to another.

    Actions have a column for every head, in order; "keep" and "job" come first.
    """

    name: str
    version: int
    heads: Mapping[str, int]
    mate: int  # numbers for each mate, each enemy and the whole situation
    enemy: int
    whole: int
    see: Callable[..., View]
    to_order: Callable[..., Order]
    to_action: Callable[..., Tuple[int, ...]]
    describe: Callable[[Dict[int, Order]], str]
    matters: Mapping[str, Tuple[Job, ...]]  # for heads that only matter for some jobs
    only_alive: bool = False  # whether those who are out get no orders, as they stay out
    more: Mapping[str, Tuple[int, int]] = field(default_factory=dict)  # layers of the network besides the usual ones

    @property
    def outputs(self) -> int:
        return sum(self.heads.values())

    @property
    def slices(self) -> Dict[str, slice]:
        return head_slices(self.heads)


def one_hot(index: int, size: int) -> List[float]:
    return [1.0 if i == index else 0.0 for i in range(size)]


def _side(lane: int, mirror: bool) -> int:
    return len(Lane) - 1 - int(lane) if mirror else int(lane)


def see(s: Situation, mirror: bool = False) -> View:
    """Return a situation in numbers, most of them between -1 and 1."""
    ground, flip = s.ground, -1.0 if mirror else 1.0
    half, wide = 0.5 * ground.length, ground.half_width

    def spot(p: Sequence[float]) -> List[float]:
        return [p[0] / half, flip * p[1] / wide]

    def apart(p: Sequence[float], q: Sequence[float]) -> float:
        return math.dist(p[:2], q[:2]) / half

    ordered = sorted(s.mates, key=lambda m: (not m.ours_to_order, m.pid))
    ranks = {m.pid: i for i, m in enumerate(sorted(s.mates, key=lambda m: (not m.alive, apart(m.spot, s.flag_spot), m.pid)))}
    carrier = s.carrier
    seen = s.known_enemies(within=MEMORY)
    mates = []
    for m in ordered:
        order = m.order
        to_go = apart(m.spot, ground.centre(order.place)) if order is not None and order.job is Job.GO else 0.0
        mates.append([
            float(m.alive), min(1.0, m.back_in / 5.0), *spot(m.spot), m.spot[2] / 5.0,
            apart(m.spot, s.flag_spot), float(m.carrying), float(m.ours_to_order), min(1.0, m.sees / 3.0), m.ammo,
            m.skill.wits, m.skill.aim, m.skill.eyes, ranks[m.pid] / max(1, len(s.mates) - 1),
            apart(m.spot, carrier.spot) if carrier is not None else 0.0,
            min((apart(m.spot, e.spot) for e in seen), default=2.0),
            float(order is not None), *(one_hot(order.job, len(Job)) if order is not None else [0.0] * len(Job)),
            (depth_of(order.place) - 2) / 2.0 if order is not None and order.job is Job.GO else 0.0,
            float(_side(lane_of(order.place), mirror) - 1) if order is not None and order.job is Job.GO else 0.0,
            float(_side(order.lane, mirror) - 1) if order is not None else 0.0,
            *(one_hot(order.stance, len(Stance)) if order is not None else [0.0] * len(Stance)), to_go,
            float(order is not None and order.job is Job.GO and to_go * half < 0.12 * ground.length),
        ])
    enemies = [[
        float(e.alive), float(e.spot is not None), *(spot(e.spot) if e.spot is not None else (0.0, 0.0)),
        min(1.0, e.seen_ago / MEMORY), float(e.carrying), apart(e.spot, s.flag_spot) if e.spot is not None else 0.0,
        float(e.spot is not None and e.seen_ago < 1.0), 1.0 if e.spot is None else e.spot[2] / 5.0,
    ] for e in s.enemies]
    size = max(1, len(s.mates))
    lanes = [ground.travel_share(_side(lane, mirror)) for lane in Lane]
    crowd = [sum(e.spot is not None and _third(flip * e.spot[1] / wide) == lane for e in seen) / size for lane in Lane]
    whole = [
        *one_hot(s.flag, len(FlagState)), *spot(s.flag_spot), min(1.0, s.flag_returns_in / 10.0),
        s.score[0] / max(1, s.to_win), s.score[1] / max(1, s.to_win), np.clip((s.score[0] - s.score[1]) / 2.0, -1, 1), s.time_left,
        sum(m.alive for m in s.mates) / size, sum(e.alive for e in s.enemies) / max(1, len(s.enemies)), len(seen) / max(1, len(s.enemies)),
        ground.length / 200.0, wide / 50.0, *lanes, *crowd, size / 5.0, len(s.enemies) / 5.0,
        float(s.score[0] == s.to_win - 1), float(s.score[1] == s.to_win - 1), 1.0,
    ]
    return View(
        tuple(m.pid for m in ordered if m.ours_to_order), np.asarray(mates, np.float32).reshape(-1, MATE),
        np.asarray(enemies, np.float32).reshape(-1, ENEMY), np.asarray(whole, np.float32),
    )


def _third(across: float) -> int:
    return Lane.LEFT if across > 0.31 else Lane.RIGHT if across < -0.31 else Lane.CENTRE


Action = Tuple[int, ...]  # keep, job, place, lane, stance


def to_order(action: Sequence[int], current: Order, mirror: bool = False) -> Order:
    keep, job, where, lane, stance = (int(a) for a in action)
    if keep and current is not None:
        return current
    return Order(Job(job), place(depth_of(where), _side(lane_of(where), mirror)) if job == Job.GO else Order.place,
                 Lane(_side(lane, mirror)), Stance(stance))


def to_action(order: Order, current: Order, mirror: bool = False) -> Action:
    """Return the outputs that give an order. The opposite of ``to_order``."""
    return (int(order == current), int(order.job), place(depth_of(order.place), _side(lane_of(order.place), mirror)),
            _side(order.lane, mirror), int(order.stance))


def describe(orders: Dict[int, Order]) -> str:
    """Sum up a team's orders in a few words, for replays and logs."""
    counts: Dict[str, int] = {}
    for order in orders.values():
        what = f"{DEPTHS[depth_of(order.place)]}" if order.job is Job.GO else {Job.TAKE: "flag", Job.ESCORT: "escort", Job.HUNT: "hunt"}[order.job]
        counts[what] = counts.get(what, 0) + 1
    return ", ".join(f"{n} {what}" for what, n in sorted(counts.items(), key=lambda c: (-c[1], c[0]))[:3])


CLASSIC = Layout("classic", VERSION, HEADS, MATE, ENEMY, WHOLE, see, to_order, to_action, describe, {"place": (Job.GO,)})
