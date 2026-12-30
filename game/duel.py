"""What a robot does while it is fighting: learned, and the same agent for everyone.

Five times a second it picks how to move, whom to shoot at and whether to hold
fire. Moves come from a short list: what the plain rules would do, stand still,
to either side, at the enemy, away, or to a place close by where nobody would see it. As in
game/fighter.py, everything is as seen from the robot and the way it faces, and
it knows nothing that the robot could not know.

It does not make a robot any better at noticing, turning or aiming, and it has
only a few seconds to itself before its orders come first again. Whoever has a
flag goes where it is told. training.duel_net has the same network for training.
"""
from __future__ import annotations

import math
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from game.bot_vision import eye_of, open_between
from game.commander.orders import Fire, Job, Stance
from game.constants import PLAYER_HEIGHT, TEAM_BLUE, TEAM_RED
from game.fighter import FAR, RAYS, SECTORS, Point, Surroundings, Weights, _fresh, _layer, _pick, _pool, _wrap, load as _load, save as _save
from game.shooting import distance_to_wall

VERSION = 1
FILE = Path(__file__).resolve().parents[1] / "configs" / "fighters" / "duels.npz"
HOLD = 0.2  # seconds that a choice stands
LINGERS = 1.5  # seconds after the last enemy went out of view, in which it still has a say
PATIENCE = 4.0  # seconds of its own moves, before it has to go on with its orders
STEP = 1.4  # metres that a move takes it
ROOM = 0.8  # metres that there have to be for one
HIDING = (1.5, 3.0)  # metres to a place to hide
HIDEOUTS = 2
FOES = 6
MOST = 6 + HIDEOUTS  # moves to choose from
KNEE = 0.5  # metres above the floor; whatever is in the way there cannot be walked through


class Move(IntEnum):
    USUAL = 0  # what the rules in game/bot_ai.py say
    STOP = 1
    SIDE = 2
    PUSH = 3
    BACK = 4
    HIDE = 5


class Trigger(IntEnum):
    USUAL = 0
    HOLD = 1


class Fight(NamedTuple):
    """What there is to go by, as numbers."""

    me: np.ndarray
    mates: np.ndarray  # a row for each
    foes: np.ndarray  # the ones in view can be shot at
    moves: np.ndarray


# Columns that change sign in a mirror. The last SECTORS of ``me`` go round the robot, and turn the other way.
ME_ALONE = 35
ME, MATE, FOE, MOVE = ME_ALONE + SECTORS, 12, 18, 6 + 9
LEFT = {"me": (1, 3, 5, 7), "mates": (1, 5, 7), "foes": (1, 6, 8), "moves": (7,)}
IN_VIEW, WHOM = 9, 10  # columns of ``foes``: whether it can be shot at, and is whom the rules would shoot at
SAME = len(Move)  # column of ``moves``: what it is doing already
_AROUND = np.concatenate([np.arange(ME_ALONE), ME_ALONE + (-np.arange(SECTORS)) % SECTORS])


def mirrored(name: str, rows: Any) -> Any:
    """Return what the same fight looks like with left and right swapped. For numpy or torch."""
    sign = np.ones(rows.shape[-1], np.float32)
    sign[list(LEFT[name])] = -1.0
    if not isinstance(rows, np.ndarray):
        import torch

        sign = torch.from_numpy(sign).to(rows.device)
    return (rows[..., _AROUND] if name == "me" else rows) * sign


# ---------- The network ----------
SMALL, MIDDLE, LARGE = 32, 64, 128
LAYERS = {
    "me": (ME, MIDDLE), "mates": (MATE, SMALL), "foes": (FOE, SMALL), "trunk": (MIDDLE + 4 * SMALL, LARGE), "trunk2": (LARGE, LARGE),
    "move": (MOVE + LARGE, MIDDLE), "score": (MIDDLE, 1), "foe": (FOE + LARGE, MIDDLE), "target": (MIDDLE, 1), "trigger": (MIDDLE, len(Trigger)),
    "value1": (LARGE, MIDDLE), "value": (MIDDLE, 1),
}


def run(w: Weights, fight: Fight) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return a score for each move, for each enemy, and for the trigger with each of them, and how well it seems to be going.

    It looks at the fight and its mirror image, and takes the average. So left and right are the same to it.
    """
    both = Fight(*(np.stack([rows, mirrored(name, rows)]) for name, rows in zip(Fight._fields, fight)))
    parts = [np.maximum(_layer(w, "me", both.me), 0.0)] + [_pool(np.maximum(_layer(w, name, getattr(both, name)), 0.0)) for name in ("mates", "foes")]
    trunk = np.maximum(_layer(w, "trunk", np.concatenate(parts, -1)), 0.0)
    trunk = np.maximum(_layer(w, "trunk2", trunk), 0.0)

    def beside(name: str, rows: np.ndarray) -> np.ndarray:
        return np.maximum(_layer(w, name, np.concatenate([rows, np.broadcast_to(trunk[:, None], (*rows.shape[:2], LARGE))], -1)), 0.0)

    moves, foes = beside("move", both.moves), beside("foe", both.foes)
    scores = _layer(w, "score", moves)[..., 0].mean(0) + fight.moves[:, :SAME + 1] @ w["lean"]
    targets = _layer(w, "target", foes)[..., 0].mean(0) + fight.foes[:, WHOM] * w["whom"][0]
    value = _layer(w, "value", np.maximum(_layer(w, "value1", trunk), 0.0))
    return scores, targets, _layer(w, "trigger", foes).mean(0), float(value.mean())


def save(path: Path, weights: Mapping[str, np.ndarray], about: Mapping[str, Any]) -> None:
    _save(path, weights, {"kind": "duels", **about}, version=VERSION)


def load(path: Path) -> Weights:
    return _load(path, layers=LAYERS, version=VERSION, kind="duels")


# ---------- At work ----------
class Duellists:
    """The agent for a team, and what its robots tell each other."""

    def __init__(self, weights: Weights, nav: Any, seed: Optional[int] = None, warmth: float = 1.0) -> None:
        self.weights, self.warmth, self.nav = weights, warmth, nav
        self.dice = np.random.default_rng(seed)
        if getattr(nav, "surroundings", None) is None:
            nav.surroundings = Surroundings(nav)
        self.surroundings: Surroundings = nav.surroundings
        self.fighting: Dict[int, Tuple[float, int]] = {}  # by robot, when it last had an enemy in view, and whom it shot at
        self.note: Optional[Callable[..., None]] = None  # told of every choice, for learning

    def choose(self, pid: int, fight: Fight) -> Tuple[int, int, Trigger]:
        """Return the number of a move and of an enemy (-1 for nobody), and what to do with the trigger."""
        scores, targets, triggers, value = run(self.weights, fight)
        move, likely = _pick(scores, self.warmth, self.dice)
        whom, trigger = -1, Trigger.USUAL
        there = np.flatnonzero(fight.foes[:, IN_VIEW] > 0.5)
        if len(there):
            n, more = _pick(targets[there], self.warmth, self.dice)
            whom = int(there[n])
            t, most = _pick(triggers[whom], self.warmth, self.dice)
            trigger, likely = Trigger(t), likely + more + most
        if self.note is not None:
            self.note(pid, fight, (move, whom, int(trigger)), likely, value)
        return move, whom, trigger


def make_duellists(chosen: Optional[Mapping[str, Any]], nav: Any, dice: Any) -> Dict[int, Optional[Duellists]]:
    """Return the agent for each team, or None for those that go by the plain rules. See game.fighter.make_fighters."""
    out: Dict[int, Optional[Duellists]] = {}
    for team, side in ((TEAM_RED, "red"), (TEAM_BLUE, "blue")):
        it = (chosen or {}).get(side)
        if it == "learned" and not FILE.exists():
            it = None
        warmth = float((chosen or {}).get("warmth", 1.0))
        out[team] = Duellists(it if isinstance(it, dict) else load(FILE if it == "learned" else it), nav, dice.getrandbits(32), warmth) if it else None
    return out


class Duel:
    """One robot's use of the agent: what it is doing in the fight that it is in."""

    def __init__(self, team: Duellists) -> None:
        self.team = team
        self.forget()

    def forget(self) -> None:
        self._until, self._last_seen = 0.0, -1e9
        self._began = self._thought = 0.0
        self._left = PATIENCE
        self._over()

    def _over(self) -> None:
        self.move, self._way, self._spot = Move.USUAL, (0.0, 0.0), None
        self._whom: Optional[int] = None
        self._trigger = Trigger.USUAL
        self._known: Tuple[int, ...] = ()

    def __call__(self, brain: Any, me: Any, gs: Any, usual: Any, now: float) -> Tuple[Any, bool]:
        """Return whom to shoot at, and whether to hold fire. ``way`` has the move."""
        passed, self._thought = min(0.2, max(0.0, now - self._thought)), now
        self._left = max(0.0, self._left - passed) if self.move is not Move.USUAL else min(PATIENCE, self._left + passed)
        seen = brain.last_visible
        if seen:
            if now - self._last_seen > LINGERS:
                self._began = now
            self._last_seen = now
        elif now - self._last_seen > LINGERS:
            self._over()
            return usual, False
        known = tuple(e.pid for e in seen)
        if now >= self._until or known != self._known:
            self._until, self._known = now + HOLD - 1e-3, known
            fight, options, foes = self.see(brain, me, gs, usual, now)
            move, whom, self._trigger = self.team.choose(me.pid, fight)
            self.move, self._way, self._spot = options[move]
            self._whom = foes[whom] if whom >= 0 and fight.foes[whom, WHOM] < 0.5 else None  # or whomever the rules say, who may change
        if usual is not None:
            whom = next((e for e in seen if e.pid == self._whom), None)
            usual = whom if whom is not None else usual
            self.team.fighting[me.pid] = (now, usual.pid)
        return usual, self._trigger is Trigger.HOLD

    def way(self, me: Any, mover: Any) -> Optional[Tuple[float, float]]:
        """Return which way to move just now, or None to go on as usual. Never over an edge."""
        if self.move is Move.USUAL:
            return None
        dx, dy = self._way
        if self._spot is not None:
            dx, dy = self._spot[0] - me.x, self._spot[1] - me.y
            away = math.hypot(dx, dy)
            dx, dy = (dx / away, dy / away) if away > 0.25 else (0.0, 0.0)
        return (dx, dy) if (dx or dy) and self._can_stand(me.x + dx, me.y + dy, me.z - 0.5 * PLAYER_HEIGHT) else (0.0, 0.0)

    def _can_stand(self, x: float, y: float, feet: float) -> bool:
        """Return whether there is floor about as high as this, that does not throw or take a robot elsewhere."""
        nav = self.team.nav
        floor = nav.floor_below(x, y, feet)
        return floor is not None and feet - floor < 1.2 and nav.is_open_floor((math.floor(x / nav.cube), math.floor(y / nav.cube)), round(floor / nav.cube))

    # ---------- What it sees ----------
    def see(self, brain: Any, me: Any, gs: Any, usual: Any, now: float) -> Tuple[Fight, List[Tuple[Move, Tuple[float, float], Optional[Tuple[float, float]]]], List[int]]:
        """Return what there is to go by, the moves there are, and who is in each row of enemies."""
        eye, feet = eye_of(me), me.z - 0.5 * PLAYER_HEIGHT
        sin, cos = math.sin(me.yaw_rad), math.cos(me.yaw_rad)
        nav, solid, cube = self.team.nav, self.team.nav.solid, self.team.nav.cube

        def turned(dx: float, dy: float) -> Tuple[float, float]:
            """Return how much of something goes ahead, and how much to the left."""
            return cos * dy - sin * dx, -cos * dx - sin * dy

        def where(p: Sequence[float]) -> Tuple[float, ...]:
            ahead, left = turned(p[0] - eye[0], p[1] - eye[1])
            away = math.hypot(ahead, left)
            n = max(away, 1e-6)
            return ahead / n, left / n, min(1.5, away / FAR), 1.0 / (1.0 + away / 5.0), max(-2.0, min(2.0, (p[2] - eye[2]) / 3.0))

        # Teammates, as by radio
        mates, after = [], {}
        ours = theirs = 0
        for p in gs.players.values():
            if not p.alive:
                continue
            if p.team != me.team:
                theirs += 1
                continue
            ours += 1
            if p.pid == me.pid:
                continue
            at, whom = self.team.fighting.get(p.pid, (-1e9, -1))
            if now - at < 0.5:
                after[whom] = after.get(whom, 0) + 1
            mates.append((*where(eye_of(p))[:4], *(v / 7.0 for v in turned(p.vx - me.vx, p.vy - me.vy)), *turned(-math.sin(p.yaw_rad), math.cos(p.yaw_rad)),
                          _fresh(now - at, 1.0), p.health, float(p.carrying_flag is not None), 1.0))

        # Enemies in view, and then the ones seen a moment ago. How hurt one is the team can count for itself.
        rows, pids, eyes = [], [], []
        for e in sorted(brain.last_visible, key=lambda e: math.dist((e.x, e.y), (me.x, me.y)))[:FOES]:
            to_me = math.atan2(-(me.x - e.x), me.y - e.y)
            turn = _wrap(math.atan2(-(e.x - me.x), e.y - me.y) - me.yaw_rad)
            rows.append((*where(eye_of(e)), *turned(-math.sin(e.yaw_rad), math.cos(e.yaw_rad)), *(v / 7.0 for v in turned(e.vx, e.vy)), 1.0, float(usual is not None and e.pid == usual.pid),
                         math.cos(to_me - e.yaw_rad), abs(turn) / math.pi, e.health, float(e.carrying_flag is not None), min(3, after.get(e.pid, 0)) / 3.0,
                         float(brain._seen_parts.get(e.pid) != (e.x, e.y, e.z)), 1.0))
            pids.append(e.pid)
            eyes.append(eye_of(e))
        remembered = sorted((now - at, pid, spot) for pid, (spot, at) in brain._enemy_memory_bucket().items() if pid not in pids and now - at < 6.0)
        for age, pid, spot in remembered[:FOES - len(rows)]:
            at = (spot[0], spot[1], spot[2] + eye[2] - me.z)
            rows.append((*where(at), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, _known_health(gs, pid), 0.0, min(3, after.get(pid, 0)) / 3.0, _fresh(age, 2.0), 1.0))
            pids.append(pid)
            if age < LINGERS + 0.5:
                eyes.append(at)
        him = eye_of(usual) if usual is not None else eyes[0] if eyes else (eye[0] - 5.0 * sin, eye[1] + 5.0 * cos, eye[2])

        # Moves
        dx, dy = him[0] - me.x, him[1] - me.y
        away = math.hypot(dx, dy) or 1.0
        dx, dy = dx / away, dy / away
        going = next((p for p in brain.mover.path if math.dist(p, (me.x, me.y)) > 0.7), None)
        heading = ((going[0] - me.x), (going[1] - me.y)) if going is not None else (0.0, 0.0)
        length = math.hypot(*heading) or 1.0
        heading = (heading[0] / length, heading[1] / length)

        def room(way: Tuple[float, float]) -> float:
            """Return how far it can go that way on the same floor, up to a few metres."""
            wall = distance_to_wall(solid, cube, (me.x, me.y, feet + KNEE), (way[0], way[1], 0.0), HIDING[-1] + 1.0)
            return HIDING[-1] + 1.0 if wall is None else wall

        def exposed(x: float, y: float) -> float:
            """Return the share of enemies that would see a robot there."""
            spots = ((x, y, me.z), (x, y, eye[2]))
            return sum(any(open_between(solid, cube, e, s) for s in spots) for e in eyes) / len(eyes) if eyes else 0.0

        moves: List[Tuple[Move, Tuple[float, float], Optional[Tuple[float, float]]]] = [(Move.USUAL, heading, None)]
        about: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]  # how much room, how exposed afterwards, and how far
        here = exposed(me.x, me.y)
        decision = brain.last_decision
        if self._left > 0.0 and me.carrying_flag is None and decision.name not in ("dodge", "hold_point") and getattr(me, "on_ground", True):
            moves.append((Move.STOP, (0.0, 0.0), None))
            about.append((0.0, here, 0.0))
            for kind, way in ((Move.SIDE, (-dy, dx)), (Move.SIDE, (dy, -dx)), (Move.PUSH, (dx, dy)), (Move.BACK, (-dx, -dy))):
                free = room(way)
                if free >= ROOM and self._can_stand(me.x + way[0], me.y + way[1], feet):
                    far = min(STEP, free - 0.4)
                    moves.append((kind, way, None))
                    about.append((free / 4.0, exposed(me.x + far * way[0], me.y + far * way[1]), far / 3.0))
            for spot in self._hideouts(me, feet, room, exposed) if eyes and here > 0.0 else ():
                far = math.dist(spot, (me.x, me.y))
                moves.append((Move.HIDE, ((spot[0] - me.x) / far, (spot[1] - me.y) / far), spot))
                about.append((0.0, 0.0, far / 3.0))
        options = np.zeros((len(moves), MOVE), np.float32)
        for i, ((kind, way, spot), extra) in enumerate(zip(moves, about)):
            same = kind is self.move and kind is not Move.USUAL and (way == self._way == (0.0, 0.0) or way[0] * self._way[0] + way[1] * self._way[1] > 0.5)
            ahead, left = turned(*way)
            options[i, int(kind)] = 1.0
            # The order matters: SAME comes right after the kinds, and then what goes to the left
            options[i, SAME:] = (float(same), left, ahead, *extra, way[0] * heading[0] + way[1] * heading[1], way[0] * dx + way[1] * dy, 1.0)

        far, _ = self.team.surroundings.at(eye)
        nearest = np.round((np.arange(SECTORS) / SECTORS + me.yaw_rad / (2.0 * math.pi)) * RAYS).astype(int) % RAYS
        order, capture = brain.order, gs.capture
        hit = brain.hit_from if brain.hit_from is not None and now - brain.hit_from[1] < 4.0 else None
        alone = (
            *turned(*heading), *(v / 7.0 for v in turned(me.vx, me.vy)), *(where(hit[0])[:2] if hit is not None else (0.0, 0.0)), *turned(*self._way),
            min(1.5, brain.mover.left(me) / 40.0), me.health, me.shots_remaining / max(1, me.shots_per_mag), float(me.reload_end > now), max(0.0, min(1.5, me.reload_end - now)),
            float(me.carrying_flag is not None), brain.skill.wits, brain.skill.aim, brain.skill.eyes,
            *(float(order is not None and order.job is job) for job in Job), *(float(order is not None and order.stance is s) for s in Stance),
            float(order is not None and order.fire in (Fire.CLOSE, Fire.HOLD)), _fresh(now - hit[1], 1.0) if hit is not None else 0.0, ours / 6.0, theirs / 6.0,
            float(capture is not None and capture[0] == me.team), float(capture is not None and capture[0] != me.team),
            float(brain._micro_state == "peek"), self._left / PATIENCE, min(1.0, (now - self._began) / 5.0), here, _fresh(now - self._last_seen, 0.5),
        )
        about_me = np.concatenate([np.array(alone, np.float32), far[nearest] / FAR]).astype(np.float32)

        def rows_of(some: List[Tuple[float, ...]], width: int) -> np.ndarray:
            return np.array(some, np.float32).reshape(len(some), width)

        return Fight(about_me, rows_of(mates, MATE), rows_of(rows, FOE), options), moves, pids

    def _hideouts(self, me: Any, feet: float, room: Callable[[Tuple[float, float]], float], exposed: Callable[[float, float], float]) -> List[Tuple[float, float]]:
        """Return the nearest places around where no enemy that it knows of would see it."""
        ways = [(-math.sin(a), math.cos(a)) for a in (2.0 * math.pi * i / SECTORS for i in range(SECTORS))]
        rooms = [room(way) for way in ways]
        found: List[Tuple[float, float]] = []
        for far in HIDING:
            for way, free in zip(ways, rooms):
                spot = (me.x + far * way[0], me.y + far * way[1])
                if free < far + 0.4 or any(math.dist(spot, s) < 2.0 for s in found) or not self._can_stand(*spot, feet):
                    continue
                if far > HIDING[0] and not self._can_stand(me.x + 0.5 * far * way[0], me.y + 0.5 * far * way[1], feet):
                    continue
                if exposed(*spot) == 0.0:
                    found.append(spot)
                    if len(found) == HIDEOUTS:
                        return found
        return found


def _known_health(gs: Any, pid: int) -> float:
    enemy = gs.players.get(pid)
    return enemy.health if enemy is not None else 1.0
