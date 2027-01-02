"""What a commander is told: only what its team can know, seen from its own side."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Collection, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from game.blasters import BLASTERS, USUAL
from game.bot_skill import PERFECT, BotSkill
from game.constants import TEAM_RED
from game.gadgets import USUAL as USUAL_GADGET

from .orders import Ground, Lane, Order

Point = Tuple[float, float, float]
GUESS = BotSkill(0.6, 0.6, 0.6)


class FlagState(IntEnum):
    HOME = 0  # on its stand, or soon will be
    LOOSE = 1  # dropped
    OURS = 2  # carried by one of us
    THEIRS = 3


@dataclass(frozen=True)
class Mate:
    pid: int
    ours_to_order: bool  # False for people
    alive: bool
    back_in: float  # seconds until respawn
    spot: Point
    carrying: bool
    sees: int  # enemies in view
    ammo: float  # share of a full magazine; 0 while reloading
    order: Optional[Order]
    skill: BotSkill = PERFECT  # for people, only a guess
    grenade: float = 1.0  # 1 if they have one to throw, or how near they are to getting the next
    health: float = 1.0  # how much more they can take, as a share
    blaster: str = USUAL
    gadget: str = USUAL_GADGET


@dataclass(frozen=True)
class Enemy:
    """An enemy, as far as the team knows."""

    pid: int
    alive: bool
    spot: Optional[Point]  # where last seen, if lately
    seen_ago: float
    carrying: bool
    health: float = 1.0  # known, as only our own team can have hit them
    blaster: str = ""  # known once anyone has seen them in this round


@dataclass(frozen=True)
class Situation:
    now: float
    team: int
    ground: Ground = field(repr=False)
    flag: FlagState = FlagState.HOME
    flag_spot: Point = (0.0, 0.0, 0.0)  # where it is believed to be
    flag_returns_in: float = 0.0  # seconds until it is on its stand, if dropped or just captured
    score: Tuple[int, int] = (0, 0)  # ours, theirs
    to_win: int = 3
    time_left: float = 1.0  # share of the match, or of the round; always 1 if there is no limit
    round: int = 0  # in modes that have them
    capture_in: Optional[float] = None  # seconds until whoever has the flag wins the round, if they are on the point
    capture_at: Optional[int] = None  # and which capture point that is
    flags: Tuple[Tuple[FlagState, Point], ...] = ()  # each of them; ``flag`` is the one carried or else one lying about. Ours first if each belongs to a base
    mates: Tuple[Mate, ...] = ()
    enemies: Tuple[Enemy, ...] = ()
    arming: bool = False  # whether robots can still get other blasters for this round
    blasters_left: Tuple[int, ...] = ()  # how many robots can have each of game.blasters.BLASTERS; nothing if there is no limit
    sensors: Tuple[Point, ...] = ()  # where our own are
    smoke: Tuple[Point, ...] = ()  # and where anyone's smoke is
    noticed: Tuple[Tuple[str, Point], ...] = ()  # what the enemy has thrown in this round, as far as the team noticed
    last_taken: Optional[int] = None  # the capture point that decided the round before this one, if one did

    @property
    def bots(self) -> Tuple[Mate, ...]:
        return tuple(m for m in self.mates if m.ours_to_order)

    @property
    def carrier(self) -> Optional[Mate]:
        return next((m for m in self.mates if m.carrying), None)

    def known_enemies(self, within: float = 6.0) -> List[Enemy]:
        """Return living enemies seen in the last few seconds."""
        return [e for e in self.enemies if e.alive and e.spot is not None and e.seen_ago <= within]

    def quietest_lane(self, choices=tuple(Lane)) -> Lane:
        """Return the lane with the fewest enemies known in it, preferring earlier choices."""
        reach = 0.31 * self.ground.half_width
        crowd = {lane: 0 for lane in choices}
        for enemy in self.known_enemies():
            y = enemy.spot[1]
            lane = Lane.LEFT if y > reach else Lane.RIGHT if y < -reach else Lane.CENTRE
            if lane in crowd:
                crowd[lane] += 1
        return min(choices, key=lambda lane: crowd[lane])


def draw_blasters(dice: Any, likes: Mapping[int, Sequence[float]], left: Sequence[int]) -> Dict[int, str]:
    """Draw a blaster for each robot in turn from how well each suits it, as long as there are some ``left``."""
    out, left = {}, list(left)
    for pid, weights in likes.items():
        if any(n > 0 and w > 0.0 for n, w in zip(left, weights)):
            weights = [w if n > 0 else 0.0 for n, w in zip(left, weights)]
        out[pid] = dice.choices(BLASTERS, weights)[0]
        if left:
            left[BLASTERS.index(out[pid])] -= 1
    return out


class Commander(Protocol):
    """Whoever is in command of a team.

    ``decide`` may leave bots out, who then keep the order they have. ``plan``
    is shown in replays and logs. One that has ``arms`` says there which blaster
    each bot is to have, which counts while ``situation.arming``.
    """

    name: str
    plan: str

    def reset(self) -> None:
        """A new match is starting."""

    def decide(self, situation: Situation) -> Dict[int, Order]:
        ...


def main_flag(flags: Mapping[int, Any]) -> Any:
    """Return the flag that matters most: the one carried, or else one lying about, or else the first."""
    every = list(flags.values())
    return next((f for f in every if f.carried_by is not None), None) or next((f for f in every if not f.at_base), None) or every[0]


def look(
    server: Any, team: int, ground: Ground, now: float, orders: Mapping[int, Order],
    sightings: Mapping[int, Tuple[Point, float]], carrier_at: Point, time_left: float = 1.0,
    met: Collection[int] = (),
) -> Situation:
    """Gather what ``team`` knows. ``sightings`` are its own: pid -> (where, when). It has ``met`` those whom it saw in this round."""

    def ours(x: float, y: float, z: float) -> Point:
        return ground.seen_by(team, x, y, z)

    wait = float(server.cfg.get("gameplay", {}).get("grenade_wait_seconds", 15.0)) or 1.0
    mates, enemies = [], []
    for pid, p in server.gs.players.items():
        if p.team == team:
            brain = server.bot_brains.get(pid)
            mates.append(Mate(
                pid, brain is not None, bool(p.alive), 0.0 if p.alive else max(0.0, p.respawn_at - now),
                ours(p.x, p.y, p.z), p.carrying_flag is not None, 0 if not p.alive else len(brain.last_visible) if brain is not None else getattr(server, "people_see", {}).get(pid, 0),
                0.0 if p.reload_end > now else min(1.0, p.shots_remaining / max(1, p.shots_per_mag)), orders.get(pid),
                brain.skill.known() if brain is not None else GUESS, 1.0 if p.grenades > 0 else min(1.0, max(0.0, 1.0 - (p.next_grenade_at - now) / wait)),
                p.health, p.blaster, p.gadget,
            ))
        else:
            where, when = sightings.get(pid, (None, -math.inf))
            enemies.append(Enemy(
                pid, bool(p.alive), ours(*where) if where is not None and p.alive else None, now - when, p.carrying_flag is not None, p.health, p.blaster if pid in met else "",
            ))
    def state_of(f: Any) -> FlagState:
        holder = server.gs.players.get(f.carried_by) if f.carried_by is not None else None
        if holder is not None:
            return FlagState.OURS if holder.team == team else FlagState.THEIRS
        return FlagState.HOME if f.at_base else FlagState.LOOSE

    flags = list(server.gs.flags.values())
    if ground.flags_at_home and team != TEAM_RED:
        flags.reverse()  # ours first
    flag = main_flag(dict(enumerate(flags)))
    state = state_of(flag)
    at = carrier_at if state is FlagState.THEIRS else (flag.x, flag.y, flag.z)
    returns_in = 0.0
    if state is FlagState.LOOSE and flag.dropped_at_time > 0.0:
        stays = server.game_mode.flag_return_seconds()
        returns_in = max(0.0, flag.dropped_at_time + stays - now) if stays < math.inf else 0.0  # some stay where they are
    elif state is FlagState.HOME:
        returns_in = max(0.0, flag.away_until - now)
    other, rounds = 1 - team, server.game_mode.snapshot(now) or {}
    if rounds:
        time_left = rounds["seconds"] / server.game_mode.round_seconds if rounds["phase"] == "live" else 1.0
    capture = rounds.get("capture")
    return Situation(
        now, team, ground, state, ours(*at), returns_in,
        (server.gs.teams[team].captures, server.gs.teams[other].captures),
        int(server.cfg["server"].get("captures_to_win", 3)), time_left,
        rounds.get("round", 0), capture["seconds"] if capture else None, capture["point"] if capture else None,
        tuple((state_of(f), ours(*(at if f is flag else (f.x, f.y, f.z)))) for f in flags),
        tuple(mates), tuple(enemies), any(server.game_mode.may_change_blaster(m.pid) for m in mates if m.ours_to_order),
        server.game_mode.blasters_left(team),
        tuple(ours(*sensor.at) for sensor in server.field.sensors if sensor.team == team), tuple(ours(*cloud.at) for cloud in server.field.clouds),
        tuple((gadget, ours(*at)) for gadget, at in server.field.noticed.get(team, ())), getattr(server.game_mode, "taken", None),
    )
