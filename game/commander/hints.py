"""What a commander would have people do. Bots get orders; a person gets a hint, and may ignore it.

The bots' orders never count on a person doing as they were told. The commander
is asked a second time what it would do in the person's place, as things are.
"""
from __future__ import annotations

import copy
import itertools
import math
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

from game.constants import TEAM_RED

from .orders import Job, Order, Stance, turns
from .point_ground import End, Place, end_of
from .situation import FlagState, Situation

SETTLED = 4.0  # seconds that a hint stays, unless a flag changes hands
_PLACES = {
    "OUR_BASE": "Guard our base", "OUR_STREET": "Hold our street", "CENTRE": "Hold the centre", "THEIR_STREET": "Push up their street",
    "THEIR_BASE": "Get in at their base", "FLAG_OURS": "Cover flag {}", "FLAG_THEIRS": "Get past flag {}", "POINT_FRONT": "Hold the way to point {}",
    "POINT_OURS": "Hold our side of point {}", "POINT_THEIRS": "Hold their side of point {}", "POINT_BACK": "Hide behind point {}",
    "OUR_WAY": "Go round our side to {}", "THEIR_WAY": "Go round their side to {}",
}
_NO_FLAG_THERE = {"FLAG_OURS": "Hold the middle, near {}", "FLAG_THEIRS": "Push past the middle, near {}"}  # where they are beside the bases
_NUMBERS = itertools.count(1)  # never the same twice, so that screens can tell a new hint
_SHARED = ("weights", "layout", "personality")  # too big to copy, and never changed


def second_opinion(commander: Any) -> Any:
    """Return a copy to ask what it would do, so that asking does not change what it does."""
    twin = copy.copy(commander)
    for name, value in vars(commander).items():
        if name not in _SHARED:
            setattr(twin, name, dict(value) if name == "_known" else copy.deepcopy(value))
    if hasattr(twin, "note"):
        twin.note = lambda *_: None
    return twin


class Hint:
    """What one person is asked to do, until something better comes up."""

    def __init__(self) -> None:
        self.number, self.order, self.plan = next(_NUMBERS), None, ""
        self._since, self._moment, self._next = -math.inf, None, None

    @staticmethod
    def _gist(order: Order) -> Tuple[Any, ...]:
        """Return what makes it a different thing to do for a person."""
        return (order.job, order.place, order.spot) if order.job is Job.GO else (order.job, end_of(order.place))

    def consider(self, order: Optional[Order], plan: str, moment: Any, now: float) -> None:
        """Take a new order if it is time for one. It has to come twice in a row, or people would be sent back and forth."""
        if order is None:
            self.order = self._next = None
            return
        if self.order is not None and self._gist(order) == self._gist(self.order):
            self.order, self.plan, self._next, self._moment = order, plan, None, moment
            return
        again = self._next is not None and self._gist(self._next) == self._gist(order)
        if self.order is None or moment != self._moment or (again and now - self._since >= SETTLED):
            self.number = next(_NUMBERS)
            self.order, self.plan, self._since, self._moment, self._next = order, plan, now, moment, None
        else:
            self._next = order

    def follow(self, order: Order, plan: str) -> None:
        """Take over an order just as it is."""
        if self.order is None or self._gist(order) != self._gist(self.order):
            self.number = next(_NUMBERS)
        self.order, self.plan = order, plan


class Adviser:
    """Gives the people in each team hints, from the commander of that team."""

    def __init__(self, desk: Any) -> None:
        self._desk = desk
        self.forget()

    def forget(self) -> None:
        self.hints: Dict[int, Hint] = {}
        self._orders: Dict[int, Hint] = {}  # what the bots are doing, for those who watch them
        self._told: Dict[int, Tuple[float, Dict[int, Dict[str, Any]]]] = {}  # to all who watch a team, and when

    def advise(self, commander: Any, s: Situation) -> None:
        """Work out what every living person in a team could do, now that the bots have their orders."""
        people = [m.pid for m in s.mates if not m.ours_to_order]
        for pid in [p for p in self.hints if p not in self._desk.people()]:
            del self.hints[pid]
        moment = s.round, tuple(state for state, _ in s.flags), s.capture_at
        for pid in people:
            hint = self.hints.setdefault(pid, Hint())
            me = next(m for m in s.mates if m.pid == pid)
            if not me.alive:
                hint.consider(None, "", moment, s.now)
                continue
            mates = tuple(replace(m, ours_to_order=True, order=hint.order) if m.pid == pid else m for m in s.mates)
            twin = second_opinion(commander)
            order = twin.decide(replace(s, mates=mates)).get(pid, hint.order)
            hint.consider(order, twin.plan.split(":")[0] if ":" in twin.plan else "", moment, s.now)

    def tell(self, pid: int, now: float) -> Optional[Dict[str, Any]]:
        """Return what a player's screen should show at this moment, or None."""
        hint, server = self.hints.get(pid), self._desk.server
        me = server.gs.players.get(pid)
        if hint is None or hint.order is None or me is None or not me.alive or server.match_over:
            return None
        if getattr(server.game_mode, "phase", "live") not in ("ready", "live"):
            return None  # the round has been decided
        order = hint.order
        same = sum(o.job is Job.GO and (o.place, o.spot) == (order.place, order.spot) for o in self._desk.orders[me.team].values())
        return self._words(me, hint, same, now)  # next to the bots who are sent there, too

    def tell_all(self, team: int, now: float) -> Dict[int, Dict[str, Any]]:
        """Return what everyone in a team who is still in the round is asked to do, for those who watch them. Bots have their orders."""
        then, told = self._told.get(team, (None, {}))
        if then == now:
            return told
        server, commander, orders = self._desk.server, self._desk.commanders[team], self._desk.orders[team]
        told, turn = {}, turns(orders)
        if commander is not None and server.mapdata.capture_points and not server.match_over and getattr(server.game_mode, "phase", "live") in ("ready", "live"):
            plan = str(getattr(commander, "plan", ""))
            for pid, player in server.gs.players.items():
                if player.team != team or not player.alive:
                    continue
                if pid not in orders:
                    hint = self.tell(pid, now)
                    if hint is not None:
                        told[pid] = hint
                    continue
                doing = self._orders.setdefault(pid, Hint())
                doing.follow(orders[pid], plan.split(":")[0] if ":" in plan else "")
                told[pid] = self._words(player, doing, turn[pid], now)
        self._told[team] = now, told
        return told

    def _words(self, me: Any, hint: Hint, same: int, now: float) -> Dict[str, Any]:
        """Put a hint in words. ``same`` is how many others are sent to the same spot, and get there first."""
        order, ground = hint.order, self._desk.ground
        end = ground.end_of(order.place)
        job, at, text, more = self._now(me, order, ground, end, same, now)
        out = {"n": hint.number, "job": job, "text": text, "at": [round(float(v), 1) for v in at], **more}
        if job in ("take", "go"):
            if order.at > now:
                out["secs"] = round(order.at - now, 1)
            if order.grenade and me.grenades > 0:
                out["grenade"] = True
        if job == "go":
            if order.stance is Stance.AMBUSH:
                out["low"] = True
            if order.watch >= 0:
                out["look"] = [round(float(v), 1) for v in ground.look_out(me.team, order, 0)]
        if hint.plan and hint.plan != "open":
            out["plan"] = hint.plan[0].upper() + hint.plan[1:]
        return out

    def _now(self, me: Any, order: Order, ground: Any, end: Optional[int], same: int, now: float) -> Tuple[str, Any, str, Dict[str, Any]]:
        """Return the job as things are at this moment: orders are a little old, and flags change hands. As in the bots' heads."""
        gs, desk = self._desk.server.gs, self._desk
        flags = list(gs.flags.values())
        letter = End(end).name if end is not None else ""
        flag = next((f for f in flags if f.carried_by is not None), None)
        if flag is None and ground.flags_at_home:
            flag = min(flags, key=lambda f: math.dist((f.x, f.y), (me.x, me.y)))
        flag = flag or (flags[end] if end is not None and end < len(flags) else flags[0])
        take = f"Take flag {letter}" if not ground.flags_at_home else f"Take {'your' if flag is flags[0 if me.team == TEAM_RED else 1] else 'their'} flag to {letter}"
        if len(flags) == 1:
            take = f"Take the flag to {letter}" if letter else "Take the flag"
        holder = gs.players.get(flag.carried_by) if flag.carried_by is not None else None
        if holder is me and order.job is Job.GO and len(flags) == 1:
            return "go", ground.stand(me.team, order, same), f"Wait with the flag, then {End(end).name if end is not None else 'a point'}", {}
        if holder is me:
            end = end if end is not None else ground.nearest_end(me.x, me.y)
            return "carry", ground.holding(me.team, end), f"Bring it to {End(end).name} and hold", {}
        if order.job is Job.GO:
            place = Place(order.place)
            name = place.name[:-2] if end is not None else place.name
            words = ground.WORDS.get(name) or (_NO_FLAG_THERE.get(name) if ground.flags_at_home else None) or _PLACES[name]
            words = words.format(letter)
            return "go", ground.stand(me.team, order, same), words, {}
        if holder is None and order.job is not Job.HUNT:
            if order.job is Job.TAKE:
                return "take", (flag.x, flag.y, flag.z), take, {}
            runner = min((p for p in gs.players.values() if p.team == me.team and p.alive and p is not me and self._takes(p)),
                         key=lambda p: math.dist((p.x, p.y), (flag.x, flag.y)), default=None)
            if runner is None:
                return "take", (flag.x, flag.y, flag.z), take, {}
            return "escort", (runner.x, runner.y, runner.z - 1.0), f"Escort {runner.name}", {"pid": runner.pid}
        if holder is not None and holder.team == me.team:
            return "escort", (holder.x, holder.y, holder.z - 1.0), f"Escort {holder.name}", {"pid": holder.pid}
        if holder is not None:
            x, y, z = desk.carrier_spot(me.team, holder, now)
            return "hunt", (x, y, z - 1.0), "Stop their carrier" + (f" on the way to {letter}" if letter else ""), {}
        known = [(seen, spot) for spot, seen in desk.sightings(me.team).values() if now - seen < 6.0]
        if known:
            x, y, z = max(known)[1]
            return "hunt", (x, y, z - 1.0), "Hunt them down", {}
        goal = ground.points[end] if end is not None else (flag.x, flag.y, flag.z)
        return "hunt", goal, f"Look for them near {letter}" if letter else "Look for them", {}

    def _takes(self, player: Any) -> bool:
        order = self._desk.orders[player.team].get(player.pid)
        return order is not None and order.job is Job.TAKE
