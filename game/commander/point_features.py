"""The same as features.py, for rounds with two flags and two capture points.

A mirrored view swaps the two ends, A and B. To the network that is a different
arena, and it learns that what works at one end works at the other.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

from .features import MEMORY, Action, Layout, View, one_hot
from .orders import Job, Lane, Order, Stance
from .point_ground import End, Place, at, end_of, other_end
from .situation import FlagState, Situation

HEADS = {"keep": 2, "job": len(Job), "place": len(Place), "lane": len(Lane), "stance": len(Stance), "end": len(End),
         "grenade": 2, "together": 2}
MATTERS = {"place": (Job.GO,), "end": (Job.TAKE, Job.ESCORT, Job.HUNT), "grenade": (Job.TAKE, Job.HUNT, Job.GO), "together": (Job.TAKE, Job.GO)}
MATE, ENEMY, WHOLE = 38, 11, 49


def _end(end: int, mirror: bool) -> int:
    return 1 - end if mirror else end


def _place(place: int, mirror: bool) -> int:
    return int(other_end(place)) if mirror else int(place)


def see(s: Situation, mirror: bool = False) -> View:
    """Return a situation in numbers, most of them between -1 and 1."""
    ground, flip = s.ground, -1.0 if mirror else 1.0
    half, wide = 0.5 * ground.length, ground.half_width
    ends = [End.B, End.A] if mirror else [End.A, End.B]
    flags = s.flags if ground.flags_at_home else [s.flags[min(end, len(s.flags) - 1)] for end in ends]  # those beside the bases are ours and theirs, whichever way one looks

    def spot(p: Sequence[float]) -> List[float]:
        return [p[0] / half, flip * p[1] / wide]

    def apart(p: Sequence[float], q: Sequence[float]) -> float:
        return math.dist(p[:2], q[:2]) / half

    ordered = sorted(s.mates, key=lambda m: (not (m.ours_to_order and m.alive), m.pid))
    ranks = {m.pid: i for i, m in enumerate(sorted(s.mates, key=lambda m: (not m.alive, apart(m.spot, s.flag_spot), m.pid)))}
    carrier = s.carrier
    seen = s.known_enemies(within=MEMORY)
    mates = []
    for m in ordered:
        if not m.alive:  # wherever the body has ended up
            mates.append([0.0] * MATE)
            continue
        order = m.order
        going = order is not None and order.job is Job.GO
        there = ground.centre(order.place) if going else m.spot
        end = end_of(order.place) if order is not None else None
        # The first 17 are as in features.see.
        mates.append([
            m.health, 0.0, *spot(m.spot), m.spot[2] / 5.0,
            apart(m.spot, s.flag_spot), float(m.carrying), float(m.ours_to_order), min(1.0, m.sees / 3.0), m.ammo,
            m.skill.wits, m.skill.aim, m.skill.eyes, ranks[m.pid] / max(1, len(s.mates) - 1),
            apart(m.spot, carrier.spot) if carrier is not None else 0.0,
            min((apart(m.spot, e.spot) for e in seen), default=2.0),
            float(order is not None), *(one_hot(order.job, len(Job)) if order is not None else [0.0] * len(Job)),
            *(spot(there) if going else (0.0, 0.0)), float(int(order.lane) - 1) if order is not None else 0.0,
            *(one_hot(order.stance, len(Stance)) if order is not None else [0.0] * len(Stance)),
            apart(m.spot, there), float(going and math.dist(m.spot[:2], there[:2]) < 9.0),
            *(float(end is e) for e in ends),
            *(apart(m.spot, at) for _, at in flags), *(apart(m.spot, ground.points[e]) for e in ends),
            m.grenade, float(order is not None and order.grenade), float(order is not None and order.together),
        ])
    enemies = [[
        e.health if e.alive else 0.0, float(e.spot is not None), *(spot(e.spot) if e.spot is not None else (0.0, 0.0)),
        min(1.0, e.seen_ago / MEMORY), float(e.carrying), apart(e.spot, s.flag_spot) if e.spot is not None else 0.0,
        float(e.spot is not None and e.seen_ago < 1.0), 1.0 if e.spot is None else e.spot[2] / 5.0,
        *(apart(e.spot, ground.points[end]) if e.spot is not None else 2.0 for end in ends),
    ] for e in s.enemies]
    size, foes = max(1, len(s.mates)), max(1, len(s.enemies))
    alive, left = [m for m in s.mates if m.alive], sum(e.alive for e in s.enemies)

    def at_point(spots: List[Sequence[float]], end: End) -> float:
        return sum(math.dist(p[:2], ground.points[end][:2]) < 20.0 for p in spots) / size

    whole = [
        *one_hot(s.flag, len(FlagState)), *spot(s.flag_spot),
        *(v for state, at in flags for v in (*one_hot(state, len(FlagState)), *spot(at))),
        float(s.capture_in is not None and s.flag is FlagState.OURS), float(s.capture_in is not None and s.flag is FlagState.THEIRS),
        0.0 if s.capture_in is None else 1.0 - s.capture_in / 5.0, *(float(s.capture_at == end) for end in ends),
        s.score[0] / max(1, s.to_win), s.score[1] / max(1, s.to_win), float(np.clip((s.score[0] - s.score[1]) / 2.0, -1, 1)),
        s.time_left, float(s.time_left < 0.2),
        len(alive) / size, left / foes, (len(alive) - left) / size, len(seen) / foes, float(len(alive) == 1), float(left == 1),
        *(at_point([m.spot for m in alive], end) for end in ends), *(at_point([e.spot for e in seen], end) for end in ends),
        *(v for end in ends for v in ground.traits(end)),
        size / 5.0, foes / 5.0, 1.0,
    ]
    return View(
        tuple(m.pid for m in ordered if m.ours_to_order and m.alive), np.asarray(mates, np.float32).reshape(-1, MATE),
        np.asarray(enemies, np.float32).reshape(-1, ENEMY), np.asarray(whole, np.float32),
    )


def to_order(action: Sequence[int], current: Order, mirror: bool = False) -> Order:
    keep, job, place, lane, stance, end, grenade, together = (int(a) for a in action)
    if keep and current is not None:
        return current
    where = _place(place, mirror) if job == Job.GO else int(at(End(_end(end, mirror)), "FLAG_OURS"))
    return Order(Job(job), where, Lane(lane), Stance(stance), bool(grenade) and job in MATTERS["grenade"], bool(together) and job in MATTERS["together"])


def to_action(order: Order, current: Order, mirror: bool = False) -> Action:
    """Return the outputs that give an order. The opposite of ``to_order``."""
    end = end_of(order.place)
    return (int(order == current), int(order.job), _place(order.place, mirror), int(order.lane), int(order.stance),
            _end(end, mirror) if end is not None else 0, int(order.grenade), int(order.together))


def describe(orders: Dict[int, Order]) -> str:
    """Sum up a team's orders in a few words, for replays and logs."""
    counts: Dict[str, int] = {}
    for order in orders.values():
        end = end_of(order.place)
        letter = end.name if end is not None else ""
        if order.job is Job.GO:
            name = Place(order.place).name
            what = f"to point {letter}" if name.startswith("POINT") else f"to flag {letter}" if name.startswith("FLAG") else f"round to {letter}" if letter else name.lower().replace("_", " ")
        else:
            what = {Job.TAKE: "flag", Job.ESCORT: "escort", Job.HUNT: "hunt"}[order.job] + f" {letter}"
        counts[what] = counts.get(what, 0) + 1
    said = [f"{n} {what}" for what, n in sorted(counts.items(), key=lambda c: (-c[1], c[0]))[:3]]
    grenades = sum(o.grenade for o in orders.values())
    return ", ".join(said + ([f"{grenades} with grenades"] if grenades else []))


POINTS = Layout("rounds", 2, HEADS, MATE, ENEMY, WHOLE, see, to_order, to_action, describe, MATTERS, only_alive=True)
