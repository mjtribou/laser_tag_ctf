"""What a robot does by itself, within its orders: learned, and one agent for all of it and for everyone.

A few times a second it picks from short lists. With nobody in view: what to
look at, and whether to walk. With an enemy in view, and a moment longer: how to
move, whom to shoot at, and whether to hold fire. The first of each list is
always what the plain rules in game/bot_ai.py would do. So there are no angles to
learn. All that it is told is as seen from the robot and the way it faces: ahead
and to the left, not north and east. It knows nothing that the robot could not know.

It does not make a robot any better at noticing, turning or aiming, and it has
only a few seconds of moves to itself before its orders come first again. Whoever
has a flag goes where it is told.

The network has more outputs than are in use, and some room among its inputs.
Those are for what robots are to learn later: grenades, crouching, and so on. Until
then they are left out, and begin at "as usual" with nothing of what was learned
before lost. training.reflex_net has the same network for training.
"""
from __future__ import annotations

import json
import math
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from game.blasters import BLASTERS
from game.bot_vision import eye_of, open_between
from game.commander.orders import Fire, Job, Stance
from game.constants import PLAYER_HEIGHT, TEAM_BLUE, TEAM_RED
from game.shooting import EYE_HEIGHT, distance_to_wall

VERSION = 1
FILE = Path(__file__).resolve().parents[1] / "configs" / "reflexes" / "rounds.npz"
RAYS = 64  # directions in which walls are looked up
SECTORS = 16  # that a robot is told about
FAR = 30.0  # metres; walls beyond are as good as none
STEP = 0.15  # metres, between two looks along a ray
OPENING = 2.0  # metres that it has to go on past a corner for someone to come from there
CORNERS = 5  # the nearest ones
APART = 2.0  # metres between corners that count as two
FOES = 6  # the latest that were seen or heard

CALM, BUSY = 0.4, 0.2  # seconds that a choice stands, without and with someone to fight
LINGERS = 1.5  # seconds after the last enemy went out of view, in which it still has a say in how to move
PATIENCE = 4.0  # seconds of its own moves, before it has to go on with its orders
STRIDE = 1.4  # metres that a move takes it
ROOM = 0.8  # metres that there have to be for one
HIDING = (1.5, 3.0)  # metres to a place to hide
HIDEOUTS = 2
KNEE = 0.5  # metres above the floor; whatever is in the way there cannot be walked through

Point = Tuple[float, float, float]
Weights = Dict[str, np.ndarray]

# ---------- What it can choose ----------
# In the order in which choices are written down. Those in use: look, pace, move, target and trigger.
PARTS = ("look", "pace", "move", "target", "trigger", "throw", "posture", "reload", "stay")
IN_USE = PARTS[:5]
USUAL = 0  # the first of each, but for targets


class Look(IntEnum):
    USUAL = 0
    AHEAD = 1  # the way it is going
    SEEN = 2
    HEARD = 3
    WATCH = 4  # as ordered
    SHOT = 5  # where one came from
    CORNER = 6
    BEHIND = 7
    # and room for two more


class Pace(IntEnum):
    USUAL = 0
    RUN = 1
    WALK = 2


class Move(IntEnum):
    USUAL = 0
    STOP = 1
    SIDE = 2
    PUSH = 3
    BACK = 4
    HIDE = 5
    PEEK = 6  # later: step out for a look
    # and room for two more


class Trigger(IntEnum):
    USUAL = 0
    HOLD = 1
    PLACE = 2  # later: shoot at where someone was
    # and room for one more


class Throw(IntEnum):  # later: whether to throw a grenade, and at what
    USUAL = 0
    KEEP = 1  # none now, whatever the rules say
    FOE = 2
    CORNER = 3
    POINT = 4
    FLAG = 5
    # and room for two more


class Posture(IntEnum):  # later, once crouching makes a difference
    USUAL = 0
    STAND = 1
    CROUCH = 2
    JUMP = 3


class Reload(IntEnum):  # later, once a robot can do so before it is out of shots
    USUAL = 0
    NOW = 1
    LATER = 2


STAY = (1, 2, 4, 8)  # later: for how many times as long a choice stands
LISTS = {"look": 10, "move": 9, "throw": 8}  # kinds of row in each list, with room for more
PLAIN = {"pace": len(Pace), "posture": len(Posture), "reload": len(Reload), "stay": len(STAY)}  # outputs that need no list
TRIGGERS, TRIGGERS_IN_USE = 4, 2


class Scene(NamedTuple):
    """What there is to go by, as numbers. All but ``me`` have a row for each, and the last column is 1."""

    me: np.ndarray
    mates: np.ndarray
    foes: np.ndarray  # the ones in view can be shot at
    looks: np.ndarray
    moves: np.ndarray
    throws: np.ndarray


# Columns. Some are always 0, as room for later. Those that change sign in a mirror are in LEFT; the
# last 2 x SECTORS of ``me`` go round the robot, and turn the other way.
ME_ALONE = 52
WIDTH = {"me": ME_ALONE + 2 * SECTORS, "mates": 14, "foes": 26, "looks": LISTS["look"] + 18, "moves": LISTS["move"] + 12, "throws": LISTS["throw"] + 14}
LEFT = {"me": (1, 3, 5, 7), "mates": (1, 5, 7), "foes": (1, 6, 8), "looks": (LISTS["look"] + 1,), "moves": (LISTS["move"] + 1,), "throws": (LISTS["throw"] + 1,)}
IN_VIEW, WHOM = 9, 10  # columns of ``foes``: whether it can be shot at, and is whom the rules would shoot at
SAME = LISTS["move"]  # column of ``moves``: what it is doing already
_AROUND = np.concatenate([np.arange(ME_ALONE)] + [ME_ALONE + SECTORS * i + (-np.arange(SECTORS)) % SECTORS for i in range(2)])

_SIGNS = {name: np.ones(many, np.float32) for name, many in WIDTH.items()}
for _name, _columns in LEFT.items():
    _SIGNS[_name][list(_columns)] = -1.0


def mirrored(name: str, rows: Any) -> Any:
    """Return what the same scene looks like with left and right swapped. For numpy or torch."""
    sign = _SIGNS[name]
    if not isinstance(rows, np.ndarray):
        import torch

        sign = torch.from_numpy(sign).to(rows.device)
    return (rows[..., _AROUND] if name == "me" else rows) * sign


# ---------- The arena ----------
class Surroundings:
    """How far it is to the walls around a place, and which corners someone may come round. Worked out where it is needed."""

    def __init__(self, nav: Any) -> None:
        self._cube = nav.cube
        cells = np.array(sorted(nav.solid))
        self._low = cells.min(axis=0)
        self._solid = np.zeros(cells.max(axis=0) - self._low + 1, bool)
        self._solid[tuple((cells - self._low).T)] = True
        angles = np.arange(RAYS) * 2.0 * math.pi / RAYS
        self._ways = np.stack([-np.sin(angles), np.cos(angles)], 1)  # as robots turn: 0 is along y, and then to the left
        self._along = np.arange(STEP, FAR, STEP)
        self._known: Dict[Tuple[int, int, int], Tuple[np.ndarray, List[Tuple[float, float, float]]]] = {}

    def at(self, eye: Point) -> Tuple[np.ndarray, List[Tuple[float, float, float]]]:
        """Return the distance to the wall for each ray, and corners: x, y and how far it goes on behind them. The nearest come first."""
        cell = tuple(math.floor(v / self._cube) for v in eye)
        if cell not in self._known:
            self._known[cell] = self._look_round(cell)
        return self._known[cell]

    def prepare(self, nav: Any) -> None:
        """Look round from everywhere that a robot can stand, for when there is time beforehand."""
        for x, y, floor in nav.reachable:
            self.at(((x + 0.5) * nav.cube, (y + 0.5) * nav.cube, floor * nav.cube + 0.5 * PLAYER_HEIGHT + EYE_HEIGHT * PLAYER_HEIGHT))

    def _look_round(self, cell: Tuple[int, int, int]) -> Tuple[np.ndarray, List[Tuple[float, float, float]]]:
        middle = (np.array(cell[:2]) + 0.5) * self._cube
        spots = middle + self._along[None, :, None] * self._ways[:, None, :]
        at = np.floor(spots / self._cube).astype(int) - self._low[:2]
        height = cell[2] - self._low[2]
        inside = ((at >= 0) & (at < self._solid.shape[:2])).all(-1) & (0 <= height < self._solid.shape[2])
        at = np.where(inside[..., None], at, 0)
        wall = inside & self._solid[at[..., 0], at[..., 1], min(max(height, 0), self._solid.shape[2] - 1)]
        far = np.where(wall.any(1), self._along[wall.argmax(1)], FAR)
        hits, found = middle + far[:, None] * self._ways, []
        for i in range(RAYS):
            for near, open_ in ((i, (i + 1) % RAYS), ((i + 1) % RAYS, i)):
                depth = far[open_] - far[near]
                if depth < OPENING or far[near] < 1.0:
                    continue
                if far[open_] < FAR and np.abs(hits[open_] - hits[near]).min() < 2.0 * STEP:
                    continue  # one wall, seen from the side
                spot = middle + (far[near] + 0.5) * 0.5 * (self._ways[near] + self._ways[open_])
                found.append((far[near], float(spot[0]), float(spot[1]), float(depth)))
        corners: List[Tuple[float, float, float]] = []
        for _, x, y, depth in sorted(found):
            if len(corners) < CORNERS and all(math.dist((x, y), c[:2]) >= APART for c in corners):
                corners.append((x, y, depth))
        return far.astype(np.float32), corners


def surroundings_in(nav: Any) -> Surroundings:
    """Return those of an arena, which are kept with it, for both teams and for later matches."""
    if getattr(nav, "surroundings", None) is None:
        nav.surroundings = Surroundings(nav)
    return nav.surroundings


# ---------- The network ----------
SMALL, MIDDLE, LARGE = 32, 64, 160
LAYERS = {
    "me": (WIDTH["me"], MIDDLE), "mates": (WIDTH["mates"], SMALL), "foes": (WIDTH["foes"], SMALL), "trunk": (MIDDLE + 4 * SMALL, LARGE), "trunk2": (LARGE, LARGE),
    "look": (WIDTH["looks"] + LARGE, MIDDLE), "look_score": (MIDDLE, 1), "move": (WIDTH["moves"] + LARGE, MIDDLE), "move_score": (MIDDLE, 1),
    "throw": (WIDTH["throws"] + LARGE, MIDDLE), "throw_score": (MIDDLE, 1), "target": (WIDTH["foes"] + LARGE, MIDDLE), "target_score": (MIDDLE, 1), "trigger": (MIDDLE, TRIGGERS),
    **{name: (LARGE, many) for name, many in PLAIN.items()}, "value1": (LARGE, MIDDLE), "value": (MIDDLE, 1),
}
LEANS = {"look_lean": LISTS["look"], "move_lean": LISTS["move"] + 1, "throw_lean": LISTS["throw"], "target_lean": 1}
USUALLY = {"look": 4.0, "pace": 4.0, "move": 3.0, "target": 3.0, "trigger": 3.0, "throw": 4.0, "posture": 4.0, "reload": 4.0, "stay": 3.0}  # how strongly a new one leans towards that
GOES_ON = 3.0  # and towards the move it is making already, as nothing comes of one that ends at once


def leanings() -> Weights:
    """Return what makes an agent that has learned nothing do mostly as usual."""
    out = {name: np.zeros(many, np.float32) for name, many in LEANS.items()}
    for name in LISTS:
        out[f"{name}_lean"][USUAL] = USUALLY[name]
    out["move_lean"][SAME], out["target_lean"][0] = GOES_ON, USUALLY["target"]
    for name, many in (*PLAIN.items(), ("trigger", TRIGGERS)):
        out[f"{name}.bias"] = np.zeros(many, np.float32)
        out[f"{name}.bias"][USUAL] = USUALLY[name]
    return out


def blank() -> Weights:
    """Return an agent that has learned nothing at all."""
    return {**{f"{n}.{part}": np.zeros((out, into) if part == "weight" else (out,), np.float32) for n, (into, out) in LAYERS.items() for part in ("weight", "bias")}, **leanings()}


class Scores(NamedTuple):
    lists: Dict[str, np.ndarray]  # by part: a score for each row, also for "target"
    triggers: np.ndarray  # for each enemy
    plain: Dict[str, np.ndarray]
    value: float  # how well it seems to be going


def _layer(w: Weights, name: str, x: np.ndarray) -> np.ndarray:
    return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]


def _bent(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0, out=x)


def _both(name: str, rows: np.ndarray) -> np.ndarray:
    """Return rows and their mirror image."""
    out = np.empty((2, *rows.shape), np.float32)
    out[0], out[1] = rows, mirrored(name, rows)
    return out


def _pool(rows: np.ndarray) -> np.ndarray:
    return np.concatenate([np.add.reduce(rows, 1) / rows.shape[1], np.maximum.reduce(rows, 1)], -1)


def run(w: Weights, scene: Scene) -> Scores:
    """Return what the network makes of a scene.

    It looks at the scene and its mirror image, and takes the average. So left and right are the same to it.
    """
    nobody = np.zeros((2, 2 * SMALL), np.float32)
    foes = _both("foes", scene.foes)
    parts = [_bent(_layer(w, "me", _both("me", scene.me))), _pool(_bent(_layer(w, "mates", _both("mates", scene.mates)))) if len(scene.mates) else nobody,
             _pool(_bent(_layer(w, "foes", foes))) if len(scene.foes) else nobody]
    trunk = _bent(_layer(w, "trunk2", _bent(_layer(w, "trunk", np.concatenate(parts, -1)))))

    def beside(name: str, rows: np.ndarray) -> np.ndarray:
        """Return a layer that sees each row beside the trunk. What comes of the trunk is the same for all rows, so that is worked out once."""
        weight, many = w[f"{name}.weight"], rows.shape[2]
        return _bent(rows @ weight[:, :many].T + (trunk @ weight[:, many:].T + w[f"{name}.bias"])[:, None])

    lists = {name: _layer(w, f"{name}_score", beside(name, _both(f"{name}s", rows)))[..., 0].mean(0) + rows[:, :LEANS[f"{name}_lean"]] @ w[f"{name}_lean"]
             for name, rows in (("look", scene.looks), ("move", scene.moves), ("throw", scene.throws)) if len(rows)}
    lists["target"], triggers = np.zeros(0, np.float32), np.zeros((0, TRIGGERS_IN_USE), np.float32)
    if len(scene.foes):
        each = beside("target", foes)
        lists["target"] = _layer(w, "target_score", each)[..., 0].mean(0) + scene.foes[:, WHOM] * w["target_lean"][0]
        triggers = _layer(w, "trigger", each).mean(0)[:, :TRIGGERS_IN_USE]
    value = _layer(w, "value", _bent(_layer(w, "value1", trunk)))
    return Scores(lists, triggers, {name: _layer(w, name, trunk).mean(0) for name in PLAIN}, float(value.mean()))


def save(path: Path, weights: Mapping[str, np.ndarray], about: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, about=np.array(json.dumps({**about, "version": VERSION})), **{k: np.asarray(v, np.float32) for k, v in weights.items()})
    partial.replace(path)


def load(path: Path) -> Weights:
    with np.load(path, allow_pickle=False) as data:
        about = json.loads(str(data["about"]))
        weights = {k: data[k] for k in data.files if k != "about"}
    if about.get("version") != VERSION:
        raise ValueError(f"{path} was trained for version {about.get('version')} of the reflexes, and this game knows {VERSION}")
    for name, fresh in blank().items():
        if weights.get(name, fresh).shape != fresh.shape:
            raise ValueError(f"{path}: {name} has the wrong shape")
        weights.setdefault(name, fresh)  # an output that has been added since: as usual, until it has learned something
    return weights


# ---------- At work ----------
def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _blaster(who: Any) -> Tuple[float, ...]:
    """Return which one somebody has, as numbers: all 0 if it is not known."""
    return tuple(float(who is not None and who.blaster == b) for b in BLASTERS)


def _fresh(age: float, seconds: float) -> float:
    return math.exp(-max(0.0, age) / seconds)


def _pick(scores: np.ndarray, warmth: float, dice: np.random.Generator) -> Tuple[int, float]:
    """Draw one, by how likely each is, and return which and the logarithm of that. Without any warmth, take the best."""
    if warmth <= 0.0:
        return int(np.argmax(scores)), 0.0
    logs = scores / warmth
    logs = logs - logs.max()
    logs = logs - np.log(np.exp(logs).sum())
    n = int(np.argmax(logs - np.log(-np.log(dice.random(len(logs)) * (1 - 2e-12) + 1e-12))))
    return n, float(logs[n])


class Reflexes:
    """The agent for a team, and what its robots tell each other."""

    def __init__(self, weights: Weights, nav: Any, seed: Optional[int] = None, warmth: float = 1.0, parts: Collection[str] = IN_USE) -> None:
        self.weights, self.warmth, self.nav, self.parts = weights, warmth, nav, frozenset(parts)
        self.dice = np.random.default_rng(seed)
        self.surroundings = surroundings_in(nav)
        self.fighting: Dict[int, Tuple[float, int]] = {}  # by robot, when it last had an enemy in view, and whom it shot at
        self.note: Optional[Callable[..., None]] = None  # told of every choice, for learning

    def choose(self, pid: int, scene: Scene, may: Collection[str]) -> Dict[str, int]:
        """Return a choice for each part that there is one for now: a number in its list, or among its outputs."""
        may = [part for part in PARTS if part in may and part in self.parts]
        if not may:
            return {}
        scores, out, likely = run(self.weights, scene), {}, 0.0
        for part in may:
            if part == "trigger":  # it depends on whom it is about
                if "target" not in out:
                    continue
                n, more = _pick(scores.triggers[out["target"]], self.warmth, self.dice)
            elif part == "target":
                there = np.flatnonzero(scene.foes[:, IN_VIEW] > 0.5)
                n, more = _pick(scores.lists[part][there], self.warmth, self.dice)
                n = int(there[n])
            else:
                n, more = _pick(scores.lists[part] if part in LISTS else scores.plain[part], self.warmth, self.dice)
            out[part], likely = n, likely + more
        if self.note is not None:
            self.note(pid, scene, tuple(out.get(part, -1) for part in PARTS), likely, scores.value)
        return out


def make_reflexes(chosen: Optional[Mapping[str, Any]], nav: Any, dice: Any) -> Dict[int, Optional[Reflexes]]:
    """Return the agent for each team, or None for those that go by the plain rules.

    ``chosen`` has "red" and "blue": "learned" for the one that comes with the game, a file, or a network. It may
    also have "parts", if it is not to decide on everything that it could, and "warmth": 0 to always do what seems best.
    """
    out: Dict[int, Optional[Reflexes]] = {}
    chosen = chosen or {}
    for team, side in ((TEAM_RED, "red"), (TEAM_BLUE, "blue")):
        it = chosen.get(side)
        if it == "learned" and not FILE.exists():
            it = None
        out[team] = Reflexes(it if isinstance(it, dict) else load(FILE if it == "learned" else it), nav, dice.getrandbits(32),
                             float(chosen.get("warmth", 1.0)), chosen.get("parts", IN_USE)) if it else None
    return out


class Reflex:
    """One robot's use of the agent: what it is looking at, what it is doing in a fight, and what it has looked at lately."""

    def __init__(self, team: Reflexes) -> None:
        self.team = team
        self.forget()

    def forget(self) -> None:
        self._looked = np.full(SECTORS, -1e9)  # by direction in the arena, when
        self._until, self._last_seen = 0.0, -1e9
        self._began = self._thought = 0.0
        self._left = PATIENCE
        self._hit: Optional[float] = None  # when it was, the last it knows of
        self._known: Tuple[Any, ...] = ()
        self._look, self._spot, self._pace = Look.USUAL, None, Pace.USUAL
        self._stand_down()

    def _stand_down(self) -> None:
        self.move, self._way, self._hideout = Move.USUAL, (0.0, 0.0), None
        self._whom: Optional[int] = None
        self._trigger = Trigger.USUAL

    def look_round(self, me: Any, view: float, now: float) -> None:
        """Take note of what is in view, whatever the robot is doing."""
        middles = np.arange(SECTORS) * 2.0 * math.pi / SECTORS
        off = np.abs((middles - me.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi)
        self._looked[off <= 0.5 * view] = now

    # ---------- What the rules ask it ----------
    def fight(self, brain: Any, me: Any, gs: Any, enemy: Any, now: float) -> Tuple[Any, bool]:
        """Return whom to shoot at, with someone in view, and whether to hold fire. ``way`` has how to move."""
        self._think(brain, me, gs, enemy, None, False, False, now)
        enemy = next((e for e in brain.last_visible if e.pid == self._whom), enemy)
        self.team.fighting[me.pid] = (now, enemy.pid)
        return enemy, self._trigger is Trigger.HOLD

    def calm(self, brain: Any, me: Any, gs: Any, usual: Optional[Point], walks: bool, may_look: bool, now: float) -> Tuple[Look, Optional[Point], bool]:
        """Return what to look at, with nobody to shoot at, as a kind and a place, and whether to walk."""
        self._think(brain, me, gs, None, usual, walks, may_look, now)
        if not may_look:
            return Look.USUAL, None, walks
        if self._look is Look.WATCH and brain.last_decision is not None and brain.last_decision.focus is not None:
            self._spot = tuple(brain.last_decision.focus)
        return self._look, self._spot, walks if self._pace is Pace.USUAL else self._pace is Pace.WALK

    def way(self, me: Any) -> Optional[Tuple[float, float]]:
        """Return which way to move just now, or None to go on as usual. Never over an edge."""
        if self.move is Move.USUAL:
            return None
        dx, dy = self._way
        if self._hideout is not None:
            dx, dy = self._hideout[0] - me.x, self._hideout[1] - me.y
            away = math.hypot(dx, dy)
            dx, dy = (dx / away, dy / away) if away > 0.25 else (0.0, 0.0)
        return (dx, dy) if (dx or dy) and self._can_stand(me.x + dx, me.y + dy, me.z - 0.5 * PLAYER_HEIGHT) else (0.0, 0.0)

    def _think(self, brain: Any, me: Any, gs: Any, enemy: Any, usual: Optional[Point], walks: bool, may_look: bool, now: float) -> None:
        """Choose again, if it is time to or something has happened."""
        passed, self._thought = min(0.2, max(0.0, now - self._thought)), now
        self._left = max(0.0, self._left - passed) if self.move is not Move.USUAL else min(PATIENCE, self._left + passed)
        seen = brain.last_visible
        if seen:
            if now - self._last_seen > LINGERS:
                self._began = now
            self._last_seen = now
        busy = now - self._last_seen <= LINGERS
        if not busy:
            self._stand_down()
        hit = brain.hit_from[1] if brain.hit_from is not None and not seen else None
        known = (tuple(e.pid for e in seen), enemy is not None, busy, may_look)
        if now < self._until and known == self._known and (hit is None or hit == self._hit):
            return
        self._known, self._hit = known, hit
        moving = brain.mover.left(me) > 1.0
        scene, looks, moves, foes = self.see(brain, me, gs, enemy, usual, walks, moving, may_look, busy, now)
        may = {"look": len(looks) > 1, "pace": may_look and moving, "move": len(moves) > 1, "target": enemy is not None, "trigger": enemy is not None}
        chosen = self.team.choose(me.pid, scene, [part for part, there in may.items() if there])
        self._until = now + (BUSY if busy else CALM) * STAY[chosen.get("stay", 0)] - 1e-3
        self._look, self._spot = looks[chosen.get("look", USUAL)] if looks else (Look.USUAL, None)
        self._pace = Pace(chosen.get("pace", USUAL))
        self.move, self._way, self._hideout = moves[chosen.get("move", USUAL)] if moves else (Move.USUAL, (0.0, 0.0), None)
        whom = chosen.get("target")
        self._whom = foes[whom] if whom is not None and scene.foes[whom, WHOM] < 0.5 else None  # or whomever the rules say, who may change
        self._trigger = Trigger(chosen.get("trigger", USUAL))

    def _can_stand(self, x: float, y: float, feet: float) -> bool:
        """Return whether there is floor about as high as this, that does not throw or take a robot elsewhere."""
        nav = self.team.nav
        floor = nav.floor_below(x, y, feet)
        return floor is not None and feet - floor < 1.2 and nav.is_open_floor((math.floor(x / nav.cube), math.floor(y / nav.cube)), round(floor / nav.cube))

    # ---------- What it sees ----------
    def see(self, brain: Any, me: Any, gs: Any, enemy: Any, usual: Optional[Point], walks: bool, moving: bool, may_look: bool, busy: bool,
            now: float) -> Tuple[Scene, List[Tuple[Look, Optional[Point]]], List[Tuple[Move, Tuple[float, float], Optional[Tuple[float, float]]]], List[int]]:
        """Return what there is to go by, what there is to look at, the moves there are, and who is in each row of enemies."""
        eye, feet = eye_of(me), me.z - 0.5 * PLAYER_HEIGHT
        sin, cos = math.sin(me.yaw_rad), math.cos(me.yaw_rad)

        def turned(dx: float, dy: float) -> Tuple[float, float]:
            """Return how much of something goes ahead, and how much to the left."""
            return cos * dy - sin * dx, -cos * dx - sin * dy

        def where(p: Sequence[float]) -> Tuple[float, ...]:
            ahead, left = turned(p[0] - eye[0], p[1] - eye[1])
            away = math.hypot(ahead, left)
            n = max(away, 1e-6)
            return ahead / n, left / n, min(1.5, away / FAR), 1.0 / (1.0 + away / 5.0), max(-2.0, min(2.0, (p[2] - eye[2]) / 3.0))

        # Teammates, as by radio
        mates, watching, after = [], [], {}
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
                          _fresh(now - at, 1.0), p.health, float(p.carrying_flag is not None), 0.0, 0.0, 1.0))
            watching.append((p.x, p.y, p.yaw_rad))

        # Enemies: those in view, and then where the team saw others or this robot heard them. How hurt one is the team can count for itself.
        rows, pids, eyes = [], [], []
        for e in sorted(brain.last_visible, key=lambda e: math.dist((e.x, e.y), (me.x, me.y)))[:FOES]:
            to_me = math.atan2(-(me.x - e.x), me.y - e.y)
            turn = _wrap(math.atan2(-(e.x - me.x), e.y - me.y) - me.yaw_rad)
            rows.append((*where(eye_of(e)), *turned(-math.sin(e.yaw_rad), math.cos(e.yaw_rad)), *(v / 7.0 for v in turned(e.vx, e.vy)), 1.0, float(enemy is not None and e.pid == enemy.pid),
                         math.cos(to_me - e.yaw_rad), abs(turn) / math.pi, e.health, float(e.carrying_flag is not None), min(3, after.get(e.pid, 0)) / 3.0,
                         float(brain._seen_parts.get(e.pid) != (e.x, e.y, e.z)), 1.0, 1.0, 0.0, 0.0, 0.0, *_blaster(e), 1.0))
            pids.append(e.pid)
            eyes.append(eye_of(e))
        known = [(now - at, Look.SEEN, spot, 0.0, 0.0, pid) for pid, (spot, at) in brain._enemy_memory_bucket().items() if pid not in pids]
        known += [(now - r.at, Look.HEARD, r.spot, r.radius, r.strength, -1) for r in brain._rumours if now - r.since >= brain.skill.reaction]
        known = sorted(known, key=lambda k: k[0])[:FOES - len(rows)]
        for age, kind, spot, radius, strength, pid in known:
            rows.append((*where(spot), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gs.players[pid].health if pid in gs.players else 1.0, 0.0, min(3, after.get(pid, 0)) / 3.0 if pid >= 0 else 0.0,
                         0.0, _fresh(age, 1.5), _fresh(age, 6.0), float(kind is Look.HEARD), min(2.0, radius / 10.0), min(1.0, strength), *_blaster(gs.players.get(pid)), 1.0))
            pids.append(pid)
            if pid >= 0 and age < LINGERS + 0.5:
                eyes.append((spot[0], spot[1], spot[2] + eye[2] - me.z))

        far, corners = self.team.surroundings.at(eye)
        going = next((p for p in brain.mover.path if math.dist(p, (me.x, me.y)) > 1.0), None) if moving else None
        heading = (0.0, 0.0)
        if going is not None:
            length = math.dist(going, (me.x, me.y))
            heading = ((going[0] - me.x) / length, (going[1] - me.y) / length)
        looks, look_rows = self._looks(brain, me, eye, usual, going, known, corners, where, watching, now) if may_look else ([], np.zeros((0, WIDTH["looks"]), np.float32))
        here, moves, move_rows = self._moves(brain, me, eye, feet, enemy, eyes, heading, turned) if busy else (0.0, [], np.zeros((0, WIDTH["moves"]), np.float32))

        nearest = np.round((np.arange(SECTORS) / SECTORS + me.yaw_rad / (2.0 * math.pi)) * RAYS).astype(int) % RAYS
        sectors = np.round(np.arange(SECTORS) + me.yaw_rad / (2.0 * math.pi) * SECTORS).astype(int) % SECTORS
        order, capture = brain.order, gs.capture
        hit = brain.hit_from if brain.hit_from is not None and now - brain.hit_from[1] < 4.0 else None
        since = now - self.team.fighting.get(me.pid, (-1e9, -1))[0]
        alone = (
            *turned(*heading), *(v / 7.0 for v in turned(me.vx, me.vy)), *(where(hit[0])[:2] if hit is not None else (0.0, 0.0)), *turned(*self._way),
            min(1.5, brain.mover.left(me) / 40.0) if moving else 0.0, float(moving), float(walks), min(1.5, brain._spin / 4.0),
            me.health, me.shots_remaining / max(1, me.shots_per_mag), float(me.reload_end > now), max(0.0, min(1.5, me.reload_end - now)),
            float(me.carrying_flag is not None), brain.skill.wits, brain.skill.aim, brain.skill.eyes,
            *(float(order is not None and order.job is job) for job in Job), *(float(order is not None and order.stance is s) for s in Stance),
            float(order is not None and order.fire in (Fire.CLOSE, Fire.HOLD)), _fresh(now - hit[1], 1.5) if hit is not None else 0.0, ours / 6.0, theirs / 6.0,
            float(capture is not None and capture[0] == me.team), float(capture is not None and capture[0] != me.team),
            float(self._pace is Pace.WALK), _fresh(since, 2.0), float(brain._micro_state == "peek"), self._left / PATIENCE,
            min(1.0, (now - self._began) / 5.0) if busy else 0.0, here, _fresh(now - self._last_seen, 0.5), float(busy),
            float(getattr(me, "grenades", 0) > 0), float(getattr(me, "on_ground", True)),
            *_blaster(me), min(2.0, me.spread_deg / 5.0),
        )
        assert len(alone) <= ME_ALONE
        about_me = np.zeros(WIDTH["me"], np.float32)
        about_me[:len(alone)] = alone
        about_me[ME_ALONE:] = np.concatenate([far[nearest] / FAR, np.exp(-np.clip(now - self._looked[sectors], 0.0, 60.0) / 4.0)])

        def table(name: str, some: List[Tuple[float, ...]]) -> np.ndarray:
            return np.array(some, np.float32).reshape(len(some), WIDTH[name])

        return Scene(about_me, table("mates", mates), table("foes", rows), look_rows, move_rows, np.zeros((0, WIDTH["throws"]), np.float32)), looks, moves, pids

    def _looks(self, brain: Any, me: Any, eye: Point, usual: Optional[Point], going: Any, known: Sequence[Tuple[Any, ...]], corners: Sequence[Point], where: Callable[..., Tuple[float, ...]],
               watching: Sequence[Tuple[float, float, float]], now: float) -> Tuple[List[Tuple[Look, Optional[Point]]], np.ndarray]:
        """Return what there is to look at, and what there is to know about each."""
        decision = brain.last_decision
        heading = math.atan2(-(going[0] - me.x), going[1] - me.y) if going is not None else me.yaw_rad
        ahead = (eye[0] - 10.0 * math.sin(heading), eye[1] + 10.0 * math.cos(heading), eye[2])
        looks: List[Tuple[Look, Optional[Point]]] = [(Look.USUAL, usual), (Look.AHEAD, None if going is not None else ahead)]
        extras: List[Tuple[float, ...]] = [(0.0, 0.0, 0.0, 0.0)] * 2  # how fresh, how vague, how loud, how deep
        for age, kind, spot, radius, strength, _ in known:
            looks.append((kind, tuple(spot)))
            extras.append((_fresh(age, 3.0), min(2.0, radius / 10.0), min(1.0, strength), 0.0))
        if decision is not None and decision.focus is not None:
            looks.append((Look.WATCH, tuple(decision.focus)))
            extras.append((0.0, 0.0, 0.0, 0.0))
        if brain.hit_from is not None and now - brain.hit_from[1] < 4.0:
            looks.append((Look.SHOT, tuple(brain.hit_from[0])))
            extras.append((_fresh(now - brain.hit_from[1], 3.0), 0.0, 0.0, 0.0))
        for x, y, depth in corners:
            looks.append((Look.CORNER, (x, y, eye[2])))
            extras.append((0.0, 0.0, 0.0, min(1.0, depth / 15.0)))
        looks.append((Look.BEHIND, (2.0 * eye[0] - ahead[0], 2.0 * eye[1] - ahead[1], eye[2])))
        extras.append((0.0, 0.0, 0.0, 0.0))
        rows, first = np.zeros((len(looks), WIDTH["looks"]), np.float32), LISTS["look"]
        for i, ((kind, spot), extra) in enumerate(zip(looks, extras)):
            at = spot if spot is not None else ahead
            way = math.atan2(-(at[0] - eye[0]), at[1] - eye[1])
            seen = _fresh(now - self._looked[round(way / (2.0 * math.pi) * SECTORS) % SECTORS], 4.0)
            covered = any(abs(_wrap(math.atan2(-(at[0] - x), at[1] - y) - yaw)) < 0.5 and math.dist((x, y), at[:2]) < FAR for x, y, yaw in watching)
            same = self._spot is not None and spot is not None and math.dist(self._spot[:2], spot[:2]) < 1.5
            rows[i, int(kind)] = rows[i, -1] = 1.0
            rows[i, first:first + 14] = (*where(at), *extra, seen, float(covered), math.cos(way - heading), float(same), abs(_wrap(way - me.yaw_rad)) / math.pi)
        return looks, rows

    def _moves(self, brain: Any, me: Any, eye: Point, feet: float, enemy: Any, eyes: Sequence[Point], heading: Tuple[float, float],
               turned: Callable[[float, float], Tuple[float, float]]) -> Tuple[float, List[Tuple[Move, Tuple[float, float], Optional[Tuple[float, float]]]], np.ndarray]:
        """Return how exposed the robot is, the moves there are, and what there is to know about each."""
        solid, cube = self.team.nav.solid, self.team.nav.cube
        him = eye_of(enemy) if enemy is not None else eyes[0] if eyes else (eye[0] - 5.0 * math.sin(me.yaw_rad), eye[1] + 5.0 * math.cos(me.yaw_rad), eye[2])
        dx, dy = him[0] - me.x, him[1] - me.y
        away = math.hypot(dx, dy) or 1.0
        dx, dy = dx / away, dy / away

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
        if self._left > 0.0 and me.carrying_flag is None and brain.last_decision.name not in ("dodge", "hold_point") and getattr(me, "on_ground", True):
            moves.append((Move.STOP, (0.0, 0.0), None))
            about.append((0.0, here, 0.0))
            for kind, way in ((Move.SIDE, (-dy, dx)), (Move.SIDE, (dy, -dx)), (Move.PUSH, (dx, dy)), (Move.BACK, (-dx, -dy))):
                free = room(way)
                if free >= ROOM and self._can_stand(me.x + way[0], me.y + way[1], feet):
                    far = min(STRIDE, free - 0.4)
                    moves.append((kind, way, None))
                    about.append((free / 4.0, exposed(me.x + far * way[0], me.y + far * way[1]), far / 3.0))
            for spot in self._hideouts(me, feet, room, exposed) if eyes and here > 0.0 else ():
                far = math.dist(spot, (me.x, me.y))
                moves.append((Move.HIDE, ((spot[0] - me.x) / far, (spot[1] - me.y) / far), spot))
                about.append((0.0, 0.0, far / 3.0))
        rows = np.zeros((len(moves), WIDTH["moves"]), np.float32)
        for i, ((kind, way, _), extra) in enumerate(zip(moves, about)):
            same = kind is self.move and kind is not Move.USUAL and (way == self._way == (0.0, 0.0) or way[0] * self._way[0] + way[1] * self._way[1] > 0.5)
            ahead, left = turned(*way)
            rows[i, int(kind)] = rows[i, -1] = 1.0
            rows[i, SAME:SAME + 8] = (float(same), left, ahead, *extra, way[0] * heading[0] + way[1] * heading[1], way[0] * dx + way[1] * dy)
        return here, moves, rows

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
