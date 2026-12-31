"""Finds out why a commander gave its orders.

A learned commander knows only what it is told at that moment, so it can be
asked again with one thing changed back to how it was at its last decision:
nobody has taken the flag, or that enemy has not been seen. How many of the
orders would then be different is how much that thing mattered. What is left
when nothing mattered is chance: commanders draw their orders by lot, the
better ones more often.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from game.commander.hints import second_opinion
from game.commander.orders import Fire, Job, Order, Stance
from game.commander.point_features import _end, _place
from game.commander.point_ground import End, Place, end_of
from game.commander.policy import PolicyCommander, _log_shares, run
from game.commander.situation import FlagState, Situation

FLAGS, SEEN, KILLS, LOSSES, TIME, PLACES, ORDERS = "flags", "seen", "kills", "losses", "time", "places", "orders"
GROUPS = (FLAGS, SEEN, KILLS, LOSSES, TIME, PLACES, ORDERS)
EVENTS = (FLAGS, SEEN, KILLS, LOSSES, TIME)  # what happens to a commander; the other two are always changing
LATE = 0.2  # share of the time left, from which commanders are told that it is short
JOBS = (Job.TAKE, Job.ESCORT, Job.HUNT)
CHOICES = len(JOBS) * len(End) + len(Place)
# What bots are up to, in broad terms
AIMS = ("take or bring the flag", "escort", "stop their carrier", "guard a point", "cover a flag", "stay on our side", "push forward")


def choice_of(order: Order) -> int:
    """Return which of the CHOICES an order is: the job, and where."""
    if order.job is Job.GO:
        return len(JOBS) * len(End) + int(order.place)
    end = end_of(order.place)
    return JOBS.index(order.job) * len(End) + int(end if end is not None else End.A)


def aim_of(choice: int) -> int:
    """Return which of the AIMS a choice serves."""
    if choice < len(JOBS) * len(End):
        return choice // len(End)
    name = Place(choice - len(JOBS) * len(End)).name
    return 3 if name.startswith("POINT") else 4 if name.startswith("FLAG") else 5 if name.startswith("OUR") else 6


_AIM = np.zeros((CHOICES, len(AIMS)), np.float32)
for _c in range(CHOICES):
    _AIM[_c, aim_of(_c)] = 1.0


def aims(wishes: Mapping[int, np.ndarray]) -> np.ndarray:
    """Return what share of a team would serve each of the AIMS."""
    return np.mean([w @ _AIM for w in wishes.values()], axis=0)


def wishes(commander: Any, s: Situation) -> Tuple[Dict[int, np.ndarray], float]:
    """Return how likely each choice is for each bot, and how well the team seems to be doing."""
    c = second_opinion(commander) if "plan" in commander.layout.more else commander  # that one takes notes
    view = c.look(s)
    if not view.pids:
        return {}, 0.0
    if c.layout.more:
        from game.commander.spot_policy import learn_map, read

        key = (view.arena, c.mirror)
        if key not in c._known:
            c._known[key] = learn_map(c.weights, s.ground.spots, c.mirror)
        reading = read(c.weights, view, s.ground.spots, c._known[key], (lambda _: c._plan) if "plan" in c.layout.more else None)
        outputs, value = reading.outputs, reading.value
    else:
        outputs, value = run(c.weights, view)
    share = {name: np.exp(_log_shares(outputs[:, part] / max(c.warmth, 1e-3))) for name, part in c.layout.slices.items() if name in ("keep", "job", "place", "end")}
    now, out = {m.pid: m.order for m in s.mates}, {}
    for i, pid in enumerate(view.pids):
        likely = np.zeros(CHOICES, np.float32)
        for j, job in enumerate(JOBS):
            for end in End:
                likely[j * len(End) + _end(int(end), c.mirror)] = share["job"][i, job] * share["end"][i, end]
        for place in Place:
            likely[len(JOBS) * len(End) + _place(int(place), c.mirror)] = share["job"][i, Job.GO] * share["place"][i, place]
        if now[pid] is not None:
            keep = share["keep"][i, 1]
            likely *= 1.0 - keep
            likely[choice_of(now[pid])] += keep
        out[pid] = likely
    return out, value


def apart(a: Mapping[int, np.ndarray], b: Mapping[int, np.ndarray]) -> float:
    """Return what share of the orders would be different, from 0 to 1."""
    both = [pid for pid in a if pid in b]
    return float(np.mean([0.5 * np.abs(a[pid] - b[pid]).sum() for pid in both])) if both else 0.0


def without(s: Situation, before: Situation, group: str) -> Situation:
    """Return a situation in which one kind of thing is still as it was before."""
    mates, enemies = {m.pid: m for m in before.mates}, {e.pid: e for e in before.enemies}

    def ours(change) -> Tuple[Any, ...]:
        return tuple(change(m, mates[m.pid]) if m.pid in mates else m for m in s.mates)

    def theirs(change) -> Tuple[Any, ...]:
        return tuple(change(e, enemies[e.pid]) if e.pid in enemies else e for e in s.enemies)

    if group == FLAGS:
        return replace(
            s, flag=before.flag, flag_spot=before.flag_spot, flag_returns_in=before.flag_returns_in, flags=before.flags,
            capture_in=before.capture_in, capture_at=before.capture_at,
            mates=ours(lambda m, b: replace(m, carrying=b.carrying)), enemies=theirs(lambda e, b: replace(e, carrying=b.carrying)))
    if group == SEEN:
        return replace(s, enemies=theirs(lambda e, b: replace(e, spot=b.spot, seen_ago=b.seen_ago) if e.alive else e))
    if group == KILLS:
        return replace(s, enemies=theirs(lambda e, b: e if e.alive == b.alive else b))
    if group == LOSSES:
        return replace(s, mates=ours(lambda m, b: m if m.alive == b.alive else replace(b, carrying=False)))
    if group == TIME:
        return replace(s, time_left=before.time_left)
    if group == PLACES:
        return replace(s, mates=ours(lambda m, b: replace(m, spot=b.spot, ammo=b.ammo, sees=b.sees, grenade=b.grenade) if m.alive else m))
    return replace(s, mates=ours(lambda m, b: replace(m, order=b.order)))


@dataclass
class Fact:
    group: str
    kind: str  # the same words every time, to count by
    text: str
    weight: float = 0.0  # share of the orders that would be different without it


def _count(n: int, one: str, more: str) -> str:
    return one if n == 1 else f"{n} {more}"


def facts(s: Situation, before: Situation, names: Mapping[int, str]) -> List[Fact]:
    """Return what has happened since the last decision, as far as the team knows."""
    out: List[Fact] = []
    for end, ((now, _), (was, _)) in zip(End, zip(s.flags, before.flags)):
        if now is not was:
            carried = was in (FlagState.OURS, FlagState.THEIRS)
            out_ = "our carrier is out" if was is FlagState.OURS else "their carrier is out"
            kind = {
                FlagState.OURS: "we have a flag", FlagState.THEIRS: "they have a flag",
                FlagState.LOOSE: out_, FlagState.HOME: out_ if carried and s.round == before.round else "a flag is back",
            }[now]
            out.append(Fact(FLAGS, kind, kind.replace("a flag", f"flag {end.name}" if not s.ground.flags_at_home else "our flag" if end is End.A else "their flag")))
    if s.capture_at is not None and s.capture_at != before.capture_at:
        kind = "we are capturing" if s.flag is FlagState.OURS else "they are capturing"
        out.append(Fact(FLAGS, kind, f"{kind} at {End(s.capture_at).name}"))
    elif s.capture_at is None and before.capture_at is not None:
        out.append(Fact(FLAGS, "a capture was stopped", "a capture was stopped"))
    was = {e.pid: e for e in before.enemies}
    new = [e for e in s.known_enemies(2.5) if e.pid in was and (was[e.pid].spot is None or was[e.pid].seen_ago > 5.0)]
    if new:
        ends = {s.ground.nearest_end(*e.spot[:2]).name for e in new}
        out.append(Fact(SEEN, "enemies come into sight", f"{_count(len(new), 'an enemy', 'enemies')} seen{' near ' + ends.pop() if len(ends) == 1 else ''}"))
    fell = [e for e in s.enemies if e.pid in was and was[e.pid].alive and not e.alive]
    if fell:
        left = sum(e.alive for e in s.enemies)
        out.append(Fact(KILLS, "an enemy is out", f"{_count(len(fell), 'an enemy is', 'enemies are')} out, {left} left"))
    were = {m.pid: m for m in before.mates}
    lost = [m for m in s.mates if m.pid in were and were[m.pid].alive and not m.alive]
    if lost:
        left = sum(m.alive for m in s.mates)
        out.append(Fact(LOSSES, "we lose a robot", f"we lost {', '.join(names.get(m.pid, '?').removeprefix('Bot') for m in lost)}, {left} left"))
    if s.time_left < LATE <= before.time_left:
        out.append(Fact(TIME, "time is short", "time is running out"))
    return out


@dataclass
class Decision:
    """One round of orders, and what was behind it."""

    situation: Situation
    orders: Dict[int, Order]
    fresh: bool  # the first of a round
    changed: Tuple[int, ...] = ()  # bots with something else to do, or somewhere else
    facts: List[Fact] = field(default_factory=list)
    value: Optional[float] = None  # how well the team is doing, in its own eyes
    weights: Dict[str, float] = field(default_factory=dict)  # by group; empty for scripted commanders
    aims: Optional[np.ndarray] = None  # as things are
    otherwise: Dict[str, np.ndarray] = field(default_factory=dict)  # by group: what they would have been without it

    @property
    def reason(self) -> Optional[Fact]:
        """Return what mattered most out of what happened."""
        return max(self.facts, key=lambda f: f.weight, default=None)


class Insight:
    """Follows one commander from decision to decision. Its choices are not affected."""

    def __init__(self) -> None:
        self._last: Optional[Situation] = None

    def follow(self, s: Situation, commander: Any, orders: Mapping[int, Order], names: Mapping[int, str]) -> Decision:
        before, self._last = self._last, s
        fresh = before is None or before.round != s.round
        out = Decision(s, dict(orders), fresh)
        can_ask = isinstance(commander, PolicyCommander) and commander.layout.name == "rounds"
        alive = {m.pid for m in s.bots if m.alive}
        if can_ask:
            told, out.value = wishes(commander, s)
        if fresh:
            return out
        was = {m.pid: m.order for m in s.bots}
        out.changed = tuple(pid for pid, o in orders.items() if pid in alive and was.get(pid) is not None and choice_of(o) != choice_of(was[pid]))
        out.facts = facts(s, before, names)
        if can_ask and told:
            out.aims = aims(told)
            for group in GROUPS:
                other, _ = wishes(commander, without(s, before, group))
                both = {pid: other[pid] for pid in told if pid in other}
                out.weights[group] = round(apart(told, both), 3)
                if both:
                    out.otherwise[group] = aims(both)
            for fact in out.facts:
                fact.weight = out.weights[fact.group]
        return out


# ---------- In words ----------
_WORDS = {
    "OUR_BASE": "guard our base", "OUR_STREET": "hold our street", "CENTRE": "hold the centre", "THEIR_STREET": "push up their street", "THEIR_BASE": "go to their base",
    "FLAG_OURS": "cover flag {}", "FLAG_THEIRS": "get past flag {}", "POINT_FRONT": "guard the way to {}", "POINT_OURS": "guard {}, our side",
    "POINT_THEIRS": "guard {}, their side", "POINT_BACK": "guard {} from behind", "OUR_WAY": "round our side to {}", "THEIR_WAY": "round their side to {}",
}


def words(order: Order, ours: bool = False) -> str:
    """Put an order in a few words. ``ours``: the team has a flag."""
    end = end_of(order.place)
    letter = end.name if end is not None else ""
    if order.job is Job.GO:
        name = Place(order.place).name
        return _WORDS[name[:-2] if letter else name].format(letter)
    if order.job is Job.TAKE:
        return f"bring it to {letter}" if ours else f"take flag {letter}"
    return f"escort to {letter}" if order.job is Job.ESCORT else f"stop them near {letter}"


def manner(order: Order, now: float) -> str:
    """Return how an order is to be carried out, as far as that is out of the ordinary."""
    said = [{Stance.RUSH: "rush", Stance.AMBUSH: "lie in wait"}.get(order.stance, ""), "grenade first" if order.grenade else "", "wait for the others" if order.together else "",
            f"be there in {order.at - now:.0f} s" if order.at > now else "", {Fire.CLOSE: "fire when close", Fire.HOLD: "hold fire", Fire.COVER: "covering fire"}.get(order.fire, "")]
    return ", ".join(x for x in said if x)
