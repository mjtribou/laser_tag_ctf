"""Where a robot looks while it has nobody in view, and whether it walks: learned, and the same agent for everyone.

It picks from a short list: what the plain rules would look at, the way ahead,
places where enemies were seen or heard, the one it was told to watch, corners
that someone may come round, and behind. So there are no angles to learn. All
it is told is as seen from the robot and the way it faces: ahead and to the
left, not north and east. It knows nothing that the robot could not know.

Where to go is for the commander to say, and shooting stays as it is.
training.fighter_net has the same network for training.
"""
from __future__ import annotations

import json
import math
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from game.bot_vision import eye_of
from game.commander.orders import Job, Stance
from game.constants import TEAM_BLUE, TEAM_RED

VERSION = 1
FILE = Path(__file__).resolve().parents[1] / "configs" / "fighters" / "rounds.npz"
HOLD = 0.4  # seconds that a choice stands
RAYS = 64  # directions in which walls are looked up
SECTORS = 16  # that a robot is told about
FAR = 30.0  # metres; walls beyond are as good as none
STEP = 0.15  # metres, between two looks along a ray
OPENING = 2.0  # metres that it has to go on past a corner for someone to come from there
CORNERS = 5  # the nearest ones
APART = 2.0  # metres between corners that count as two
FOES = 6  # to choose from: the latest that were seen or heard
MOST = 2 + FOES + 2 + CORNERS + 1  # things to look at

Point = Tuple[float, float, float]
Weights = Dict[str, np.ndarray]


class Look(IntEnum):
    USUAL = 0  # what the rules in game/bot_ai.py say
    AHEAD = 1  # the way it is going
    SEEN = 2
    HEARD = 3
    WATCH = 4  # as ordered
    SHOT = 5  # where one came from
    CORNER = 6
    BEHIND = 7


class Pace(IntEnum):
    USUAL = 0
    RUN = 1
    WALK = 2


class Scene(NamedTuple):
    """What there is to go by, as numbers."""

    me: np.ndarray
    mates: np.ndarray  # a row for each
    foes: np.ndarray
    options: np.ndarray


# Columns that change sign in a mirror. The last 2 x SECTORS of ``me`` go round the robot, and turn the other way.
ME_ALONE = 29
ME, MATE, FOE, OPTION = ME_ALONE + 2 * SECTORS, 12, 11, 8 + 14
LEFT = {"me": (1, 3), "mates": (1, 5, 7), "foes": (1,), "options": (9,)}
_AROUND = np.concatenate([np.arange(ME_ALONE)] + [ME_ALONE + SECTORS * i + (-np.arange(SECTORS)) % SECTORS for i in range(2)])


def mirrored(name: str, rows: Any) -> Any:
    """Return what the same scene looks like with left and right swapped. For numpy or torch."""
    sign = np.ones(rows.shape[-1], np.float32)
    sign[list(LEFT[name])] = -1.0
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


# ---------- The network ----------
SMALL, MIDDLE, LARGE = 32, 64, 128
LAYERS = {
    "me": (ME, MIDDLE), "mates": (MATE, SMALL), "foes": (FOE, SMALL), "trunk": (MIDDLE + 4 * SMALL, LARGE), "trunk2": (LARGE, LARGE),
    "option": (OPTION + LARGE, MIDDLE), "score": (MIDDLE, 1), "pace": (LARGE, len(Pace)), "value1": (LARGE, MIDDLE), "value": (MIDDLE, 1),
}


def _layer(w: Weights, name: str, x: np.ndarray) -> np.ndarray:
    return x @ w[f"{name}.weight"].T + w[f"{name}.bias"]


def _pool(rows: np.ndarray) -> np.ndarray:
    return np.concatenate([rows.mean(1), rows.max(1)], -1) if rows.shape[1] else np.zeros((len(rows), 2 * SMALL), np.float32)


def run(w: Weights, scene: Scene) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return a score for each option and each pace, and how well it seems to be going.

    It looks at the scene and its mirror image, and takes the average. So left and right are the same to it.
    """
    both = Scene(*(np.stack([rows, mirrored(name, rows)]) for name, rows in zip(Scene._fields, scene)))
    parts = [np.maximum(_layer(w, "me", both.me), 0.0)] + [_pool(np.maximum(_layer(w, name, getattr(both, name)), 0.0)) for name in ("mates", "foes")]
    trunk = np.maximum(_layer(w, "trunk", np.concatenate(parts, -1)), 0.0)
    trunk = np.maximum(_layer(w, "trunk2", trunk), 0.0)
    options = np.concatenate([both.options, np.broadcast_to(trunk[:, None], (*both.options.shape[:2], LARGE))], -1)
    scores = _layer(w, "score", np.maximum(_layer(w, "option", options), 0.0))[..., 0] + scene.options[:, :len(Look)] @ w["lean"]
    value = _layer(w, "value", np.maximum(_layer(w, "value1", trunk), 0.0))
    return scores.mean(0), _layer(w, "pace", trunk).mean(0), float(value.mean())


def save(path: Path, weights: Mapping[str, np.ndarray], about: Mapping[str, Any], version: int = VERSION) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, about=np.array(json.dumps({**about, "version": version})), **{k: np.asarray(v, np.float32) for k, v in weights.items()})
    partial.replace(path)


def load(path: Path, layers: Mapping[str, Tuple[int, int]] = LAYERS, version: int = VERSION, kind: str = "looks") -> Weights:
    with np.load(path, allow_pickle=False) as data:
        about = json.loads(str(data["about"]))
        weights = {k: data[k] for k in data.files if k != "about"}
    if about.get("kind", "looks") != kind:
        raise ValueError(f"{path} is for {about.get('kind', 'looks')}, not {kind}")
    if about.get("version") != version:
        raise ValueError(f"{path} was trained for version {about.get('version')} of the fighters, and this game knows {version}")
    for name, (into, out) in layers.items():
        if weights[f"{name}.weight"].shape != (out, into) or weights[f"{name}.bias"].shape != (out,):
            raise ValueError(f"{path}: {name} has the wrong shape")
    return weights


# ---------- At work ----------
def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _fresh(age: float, seconds: float) -> float:
    return math.exp(-max(0.0, age) / seconds)


def _pick(scores: np.ndarray, warmth: float, dice: np.random.Generator) -> Tuple[int, float]:
    if warmth <= 0.0:
        return int(np.argmax(scores)), 0.0
    logs = scores / warmth
    logs = logs - logs.max()
    logs = logs - np.log(np.exp(logs).sum())
    n = int(np.argmax(logs - np.log(-np.log(dice.random(len(logs)) * (1 - 2e-12) + 1e-12))))
    return n, float(logs[n])


class Fighter:
    """The agent for a team, and what its robots tell each other."""

    def __init__(self, weights: Weights, nav: Any, seed: Optional[int] = None, warmth: float = 1.0) -> None:
        self.weights, self.warmth = weights, warmth
        self.dice = np.random.default_rng(seed)
        if getattr(nav, "surroundings", None) is None:
            nav.surroundings = Surroundings(nav)  # kept with the arena, for the other team and for later matches
        self.surroundings: Surroundings = nav.surroundings
        self.fighting: Dict[int, float] = {}  # by robot, when it last had an enemy in view
        self.note: Optional[Callable[..., None]] = None  # told of every choice, for learning

    def choose(self, pid: int, scene: Scene, moving: bool) -> Tuple[int, Pace]:
        scores, paces, value = run(self.weights, scene)
        look, likely = _pick(scores, self.warmth, self.dice)
        pace = Pace.USUAL
        if moving:
            n, more = _pick(paces, self.warmth, self.dice)
            pace, likely = Pace(n), likely + more
        if self.note is not None:
            self.note(pid, scene, look, int(pace), moving, likely, value)
        return look, pace


def make_fighters(chosen: Optional[Mapping[str, Any]], nav: Any, dice: Any) -> Dict[int, Optional[Fighter]]:
    """Return the agent for each team, or None for those that go by the plain rules.

    ``chosen`` has "red" and "blue": "learned" for the one that comes with the game, a file, or a network.
    """
    out: Dict[int, Optional[Fighter]] = {}
    for team, side in ((TEAM_RED, "red"), (TEAM_BLUE, "blue")):
        it = (chosen or {}).get(side)
        if it == "learned" and not FILE.exists():
            it = None
        warmth = float((chosen or {}).get("warmth", 1.0))
        out[team] = Fighter(it if isinstance(it, dict) else load(FILE if it == "learned" else it), nav, dice.getrandbits(32), warmth) if it else None
    return out


class Judgement:
    """One robot's use of the agent: what it is looking at, and what it has looked at lately."""

    def __init__(self, fighter: Fighter) -> None:
        self.fighter = fighter
        self.forget()

    def forget(self) -> None:
        self._looked = np.full(SECTORS, -1e9)  # by direction in the arena, when
        self._until = 0.0
        self._kind, self._spot, self._pace = Look.USUAL, None, Pace.USUAL
        self._hit: Optional[float] = None  # when it was, the last it knows of
        self._saw_someone = False

    def look_round(self, me: Any, view: float, now: float, fighting: bool) -> None:
        """Take note of what is in view, whatever the robot is doing."""
        if fighting:
            self.fighter.fighting[me.pid] = now
            self._saw_someone = True
        middles = np.arange(SECTORS) * 2.0 * math.pi / SECTORS
        off = np.abs((middles - me.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi)
        self._looked[off <= 0.5 * view] = now

    def __call__(self, brain: Any, me: Any, gs: Any, usual: Optional[Point], walks: bool, now: float) -> Tuple[Look, Optional[Point], bool]:
        """Return what to look at, as a kind and a place, and whether to walk."""
        hit = brain.hit_from[1] if brain.hit_from is not None else None
        if now >= self._until or self._saw_someone or hit != self._hit:
            self._until, self._saw_someone, self._hit = now + HOLD - 1e-3, False, hit
            moving = brain.mover.left(me) > 1.0
            scene, options = self.see(brain, me, gs, usual, walks, moving, now)
            n, self._pace = self.fighter.choose(me.pid, scene, moving)
            self._kind, self._spot = options[n]
        if self._kind is Look.WATCH and brain.last_decision is not None and brain.last_decision.focus is not None:
            self._spot = tuple(brain.last_decision.focus)
        return self._kind, self._spot, walks if self._pace is Pace.USUAL else self._pace is Pace.WALK

    # ---------- What it sees ----------
    def see(self, brain: Any, me: Any, gs: Any, usual: Optional[Point], walks: bool, moving: bool, now: float) -> Tuple[Scene, List[Tuple[Look, Optional[Point]]]]:
        eye = eye_of(me)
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
        mates, eyes = [], []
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
            facing = turned(-math.sin(p.yaw_rad), math.cos(p.yaw_rad))
            pace = turned(p.vx - me.vx, p.vy - me.vy)
            mates.append((*where(eye_of(p))[:4], pace[0] / 7.0, pace[1] / 7.0, *facing, _fresh(now - self.fighter.fighting.get(p.pid, -1e9), 1.0),
                          p.health, float(p.carrying_flag is not None), 1.0))
            eyes.append((p.x, p.y, p.yaw_rad))

        # Enemies: where the team saw them, and where this robot heard them
        known = [(now - at, Look.SEEN, spot, 0.0, 0.0) for spot, at in brain._enemy_memory_bucket().values()]
        known += [(now - r.at, Look.HEARD, r.spot, r.radius, r.strength) for r in brain._rumours if now - r.since >= brain.skill.reaction]
        known = sorted(known, key=lambda k: k[0])[:FOES]
        foes = [(*where(spot), _fresh(age, 1.5), _fresh(age, 6.0), float(kind is Look.HEARD), min(2.0, radius / 10.0), min(1.0, strength), 1.0)
                for age, kind, spot, radius, strength in known]

        # What there is to look at
        far, corners = self.fighter.surroundings.at(eye)
        order, decision = brain.order, brain.last_decision
        going = next((p for p in brain.mover.path if math.dist(p, (me.x, me.y)) > 1.0), None) if moving else None
        heading = math.atan2(-(going[0] - me.x), going[1] - me.y) if going is not None else me.yaw_rad
        ahead = (eye[0] - 10.0 * math.sin(heading), eye[1] + 10.0 * math.cos(heading), eye[2])
        back = (2.0 * eye[0] - ahead[0], 2.0 * eye[1] - ahead[1], eye[2])
        options: List[Tuple[Look, Optional[Point]]] = [(Look.USUAL, usual), (Look.AHEAD, None if going is not None else ahead)]
        extras: List[Tuple[float, ...]] = [(0.0, 0.0, 0.0, 0.0)] * 2  # how fresh, how vague, how loud, how deep
        for age, kind, spot, radius, strength in known:
            options.append((kind, tuple(spot)))
            extras.append((_fresh(age, 3.0), min(2.0, radius / 10.0), min(1.0, strength), 0.0))
        if decision is not None and decision.focus is not None:
            options.append((Look.WATCH, tuple(decision.focus)))
            extras.append((0.0, 0.0, 0.0, 0.0))
        if brain.hit_from is not None and now - brain.hit_from[1] < 4.0:
            options.append((Look.SHOT, tuple(brain.hit_from[0])))
            extras.append((_fresh(now - brain.hit_from[1], 3.0), 0.0, 0.0, 0.0))
        for x, y, depth in corners:
            options.append((Look.CORNER, (x, y, eye[2])))
            extras.append((0.0, 0.0, 0.0, min(1.0, depth / 15.0)))
        options.append((Look.BEHIND, back))
        extras.append((0.0, 0.0, 0.0, 0.0))
        rows = np.zeros((len(options), OPTION), np.float32)
        for i, ((kind, spot), extra) in enumerate(zip(options, extras)):
            at = spot if spot is not None else ahead
            way = math.atan2(-(at[0] - eye[0]), at[1] - eye[1])
            seen = _fresh(now - self._looked[round(way / (2.0 * math.pi) * SECTORS) % SECTORS], 4.0)
            covered = any(abs(_wrap(math.atan2(-(at[0] - x), at[1] - y) - yaw)) < 0.5 and math.dist((x, y), at[:2]) < FAR for x, y, yaw in eyes)
            same = self._spot is not None and spot is not None and math.dist(self._spot[:2], spot[:2]) < 1.5
            rows[i, int(kind)] = 1.0
            rows[i, 8:] = (*where(at), *extra, seen, float(covered), math.cos(way - heading), float(same), abs(_wrap(way - me.yaw_rad)) / math.pi)

        nearest = np.round((np.arange(SECTORS) / SECTORS + me.yaw_rad / (2.0 * math.pi)) * RAYS).astype(int) % RAYS
        sectors = np.round(np.arange(SECTORS) + me.yaw_rad / (2.0 * math.pi) * SECTORS).astype(int) % SECTORS
        capture = gs.capture
        alone = (
            *(where((*going, eye[2]))[:2] if going is not None else (0.0, 0.0)), *(v / 7.0 for v in turned(me.vx, me.vy)), min(1.5, brain.mover.left(me) / 40.0) if moving else 0.0,
            float(moving), float(walks), min(1.5, brain._spin / 4.0), me.health, me.shots_remaining / max(1, me.shots_per_mag), float(me.reload_end > now),
            float(me.carrying_flag is not None), brain.skill.wits, brain.skill.aim, brain.skill.eyes,
            *(float(order is not None and order.job is job) for job in Job), *(float(order is not None and order.stance is s) for s in Stance),
            _fresh(now - brain.hit_from[1], 2.0) if brain.hit_from is not None else 0.0, ours / 6.0, theirs / 6.0,
            float(capture is not None and capture[0] == me.team), float(capture is not None and capture[0] != me.team),
            float(self._pace is Pace.WALK), _fresh(now - self.fighter.fighting.get(me.pid, -1e9), 2.0),
        )
        about_me = np.concatenate([np.array(alone, np.float32), far[nearest] / FAR, np.exp(-np.clip(now - self._looked[sectors], 0.0, 60.0) / 4.0)]).astype(np.float32)

        def rows_of(some: List[Tuple[float, ...]], width: int) -> np.ndarray:
            return np.array(some, np.float32).reshape(len(some), width)

        return Scene(about_me, rows_of(mates, MATE), rows_of(foes, FOE), rows), options
