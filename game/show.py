"""The show at the start and the end of a match: who plays, like on a sports broadcast, and who won.

The server directs it. It lines the robots up and has them wave, spin and hop,
and tells clients where the camera flies, what to write and which tune to play.
Clients only film. So everybody sees the same, and another line or camera move
does not take a new client. What commanders say is in ``configs/show.json``.

Before the first round the clock stands still until the show is over, and the
round then begins as any other does. Nothing is given away: nobody is shown
with the blaster that they will have.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, TYPE_CHECKING

from game.constants import TEAM_BLUE, TEAM_RED

if TYPE_CHECKING:  # pragma: no cover - typing only
    from game.ecs.views import PlayerView
    from game.surface_nav import SurfaceNav
    from server import LaserTagServer

Point = Tuple[float, float, float]
TEXTS = Path("configs/show.json")
SIDES = (TEAM_RED, TEAM_BLUE)
GAP = 1.55  # metres between robots in a line
ARRIVING, OTHERS = 12.0, 4.0  # seconds to wait for those who were there in the last match: for the first one, and then for the rest
YOU = 2.4  # seconds to fly around your own robot and into its eyes, before the first round counts down as usual
LONG = {"town": 2.8, "team": 4.2}
SHORT = {"town": 1.5, "team": 2.3}  # for those who have seen it before
APPLAUSE, POSE = 1.6, 7.0  # seconds from the end of the match, and for the winners
MOVE = 1.1  # seconds that a robot's move takes
MOVES = ("wave", "spin", "hop", "salute", "nod")


class Stage(NamedTuple):
    """A place with room for a team in a line, and for a camera in front of it."""
    at: Point  # the middle, on the floor
    ahead: Tuple[float, float]  # where they look

    def spot(self, right: float, ahead: float, up: float) -> Point:
        """Return a place as seen from the camera: to its right, towards it, and above the floor."""
        (x, y, z), (dx, dy) = self.at, self.ahead
        return (x - dy * right + dx * ahead, y + dx * right + dy * ahead, z + up)


def yaw_towards(dx: float, dy: float) -> float:
    return math.atan2(-dx, dy)


def find_stage(nav: "SurfaceNav", near: Point, team_of: int = 5, reach: int = 14) -> Optional[Stage]:
    """Return the nearest place where a team can line up in front of a camera, or None."""
    cube, half = nav.cube, GAP * (team_of - 1) / 2
    best: Optional[Tuple[float, Stage]] = None
    home = nav.cell_at(near)
    spots = [(math.hypot(x, y), x, y) for x in range(-reach, reach + 1) for y in range(-reach, reach + 1) if x * x + y * y <= reach * reach]
    for away, x, y in sorted(spots):
        if best is not None and away >= best[0]:
            break
        for z in (home[2], home[2] + 1, home[2] - 1):
            if not nav.is_open_floor((home[0] + x, home[1] + y), z):
                continue
            at = nav.point((home[0] + x, home[1] + y, z))
            for turn in range(8):
                stage = Stage(at, (math.cos(turn * math.pi / 4), math.sin(turn * math.pi / 4)))
                # Rather close by, and rather with something to see behind them than with their backs to the edge.
                cost = away + 0.02 * turn
                if (best is None or cost < best[0]) and _has_room(nav, stage, half, cube):
                    best = (cost, stage)
    return best[1] if best else None


def _has_room(nav: "SurfaceNav", stage: Stage, half: float, cube: float) -> bool:
    def cell(p: Point) -> Tuple[int, int, int]:
        return (math.floor(p[0] / cube), math.floor(p[1] / cube), math.floor(p[2] / cube + 1e-6))
    floor = nav.cell_at(stage.at)[2]
    steps = [half * i / 4 for i in range(-4, 5)]
    for right in steps:
        for ahead in (-1.0, -0.4, 0.4, 1.5):
            if not nav.is_open_floor(cell(stage.spot(right, ahead, 0.0))[:2], floor):
                return False
    for right in (*steps, -half - 1.8, half + 1.0):
        for ahead in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            for up in (0.5, 1.5, 2.5):
                if cell(stage.spot(right, ahead, up)) in nav.solid:
                    return False
    return True


def texts() -> Dict[str, Any]:
    return json.loads(TEXTS.read_text(encoding="utf-8"))


# ---------- How it went before ----------
class Records:
    """How the last matches went, a line for each in a file, so that commanders can brag about them."""

    MOST = 400

    def __init__(self, file: Optional[str]) -> None:
        self.file = Path(file) if file else None

    def last(self) -> List[Dict[str, Any]]:
        try:
            lines = self.file.read_text(encoding="utf-8").splitlines()[-self.MOST:] if self.file else []
        except OSError:
            return []
        found = []
        for line in lines:
            try:
                found.append(json.loads(line))
            except ValueError:
                continue  # half a line, as the computer went off
        return found

    def add(self, attack: Optional[str], defend: Optional[str], won: int, town: str) -> None:
        if self.file is None or not attack or not defend:
            return
        try:
            with open(self.file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time()), "attack": attack, "defend": defend, "won": won, "town": town}) + "\n")
        except OSError as e:
            print(f"[show] cannot write down how the match went: {e}")

    def streak(self, attack: str, defend: str) -> Tuple[Optional[int], int]:
        """Return who won the last matches between these two, and how many in a row."""
        won = [r.get("won") for r in self.last() if r.get("attack") == attack and r.get("defend") == defend]
        n = 0
        while n < len(won) and won[-1 - n] == won[-1]:
            n += 1
        return (won[-1], n) if won else (None, 0)


# ---------- What robots do ----------
def act(move: str, t: float) -> Tuple[float, float, float]:
    """Return how far a robot has turned (radians), how high it looks and points (radians) and how high it is off the ground, at some share of a move."""
    if not 0.0 <= t <= 1.0:
        return 0.0, 0.0, 0.0
    there = math.sin(math.pi * t)  # out and back
    if move == "wave":
        return 0.35 * math.sin(6 * math.pi * t) * there, math.radians(30) * min(1.0, 2.5 * there), 0.0
    if move == "spin":
        return math.tau * (t * t * (3 - 2 * t)), 0.25 * there, 0.0
    if move == "hop":
        u = 2 * t % 1.0
        return 0.0, 0.5 * there, 0.55 * 4 * u * (1 - u)
    if move == "salute":
        return 0.0, math.radians(36) * min(1.0, 2.0 * there), 0.0
    if move == "nod":
        return 0.0, -0.45 * abs(math.sin(2 * math.pi * t)), 0.0
    return 0.0, 0.0, 0.0


class Act(NamedTuple):
    """One robot on the stage."""
    at: Point
    yaw: float
    moves: Tuple[Tuple[float, str], ...]  # when each begins, in seconds from the start of the show

    def now(self, t: float) -> Tuple[Point, float, float]:
        for begins, move in self.moves:
            if begins <= t <= begins + MOVE:
                turn, arm, up = act(move, (t - begins) / MOVE)
                return (self.at[0], self.at[1], self.at[2] + up), self.yaw + turn, arm
        return self.at, self.yaw, 0.0


def shot(begins: float, ends: float, eye: Sequence[Point], look: Sequence[Point]) -> Dict[str, Any]:
    """Describe a camera move from one place to another, while it looks from one thing to another."""
    return {"t": [round(begins, 2), round(ends, 2)], "eye": [[round(v, 2) for v in p] for p in eye], "look": [[round(v, 2) for v in p] for p in look]}


def player_of_the_match(team: Iterable["PlayerView"]) -> Optional["PlayerView"]:
    """Return who did most for the winners. If two did as much, a person rather than a robot."""
    return max(team, key=lambda p: (3 * p.captures + p.tags + p.defences, not p.is_bot, -p.outs), default=None)


def counted(n: int, one: str, more: str) -> str:
    return f"{n} {one if n == 1 else more}"


# ---------- The show ----------
class Show:
    stages: Dict[Tuple[str, int], Optional[Stage]] = {}  # by arena and team, as looking for them takes a moment

    def __init__(self, server: "LaserTagServer", expected: int = 0, records: Optional[str] = None, seed: Optional[int] = None) -> None:
        self.server = server
        self.expected = expected  # how many were there in the last match, and are on their way
        self.records = Records(records)
        self.occasion = ""  # something special about this match
        self._dice = random.Random(seed)
        self._texts = texts()
        self._waits_since: Optional[float] = None
        self._first_came: Optional[float] = None
        self._done = False  # with the introduction of this match
        self._over_since: Optional[float] = None
        self._posed = False
        self._skips: Set[Any] = set()
        self.seen_before: Set[Any] = set()  # links of those who know it
        self.kind: Optional[str] = None  # intro or outro, while one is on
        self.began = self.lasts = 0.0
        self.cast: Dict[int, Act] = {}
        self.script: Dict[str, Any] = {}
        self.you_from = -math.inf
        arena = Path(server.map_file).stem
        for team, base in ((TEAM_RED, server.mapdata.red_base), (TEAM_BLUE, server.mapdata.blue_base)):
            if (arena, team) not in self.stages:
                self.stages[arena, team] = find_stage(server.nav, base)
        self.arena = arena

    # ---------- Who is there ----------
    def audience(self) -> List[Any]:
        return [*self.server.clients.values(), *self.server.spectator_clients]

    def skip(self, who: Any) -> None:
        """Someone has seen enough. It is over once nobody wants to see more."""
        if self.kind is not None:
            self._skips.add(who)

    def holds(self, pid: int) -> bool:
        """Whether a player has to stand still for the show after the match. Before it nobody can move anyway."""
        return self.kind == "outro"

    # ---------- Every tick ----------
    def update(self, now: float) -> None:
        """Begin, go on with or end the show. Call it before the mode looks at the time."""
        mode = self.server.game_mode
        if self.server.match_over:
            self._after_the_match(now)
            return
        self._over_since, self._posed = None, False
        if self.kind == "outro":
            self._end()
        if mode.round != 1 or mode.phase != "ready":
            self._done = mode.round == 1  # and there is another one with the next match
            return
        if self._done:
            return
        if self.kind is None:
            if not self._everyone_is_there(now):
                if self._done:
                    return
            else:
                self._introduce(now)
        if self.kind == "intro" and (now - self.began >= self.lasts or self._all_skip()):
            self._end()
            self._done, self.you_from = True, now
            mode.begin_again(YOU)
            return
        mode.hold(now)

    def _everyone_is_there(self, now: float) -> bool:
        if self._waits_since is None:
            self._waits_since = now
        here = len(self.audience())
        if here and self._first_came is None:
            self._first_came = now
        if here and (here >= self.expected or now - self._first_came >= OTHERS):
            return True
        if not here and (not self.expected or now - self._waits_since >= ARRIVING):
            self._done = True  # nobody would see it
        return False

    def _all_skip(self) -> bool:
        here = self.audience()
        return not here or all(w in self._skips for w in here)

    def _after_the_match(self, now: float) -> None:
        if self._over_since is None:
            self._over_since = now
            names = self._commanders()
            if self.server.winner in SIDES:
                self.records.add(names[TEAM_RED], names[TEAM_BLUE], self.server.winner, self.arena)
            self._waits_since = self._first_came = None
            self._done = False  # the next match gets one again
        if self.kind is None and not self._posed and now - self._over_since >= APPLAUSE and self.audience():
            self._posed = True
            self._pose(now)
        elif self.kind == "outro" and (now - self.began >= self.lasts or self._all_skip()):
            skipped = now - self.began < self.lasts
            self._end()
            if skipped:
                self.server.next_match_within(0.5)

    def _end(self) -> None:
        self.kind, self.cast, self.script = None, {}, {}
        self._skips.clear()

    def place(self, now: float) -> None:
        """Put everyone on the stage where they belong. Call it when everything else has moved."""
        if self.kind is None:
            return
        for pid, part in self.cast.items():
            player = self.server.gs.players.get(pid)
            if player is None or not player.alive:
                continue
            at, yaw, arm = part.now(now - self.began)
            self.server.move_player(pid, *at)
            player.vx = player.vy = player.vz = 0.0
            player.on_ground, player.yaw_rad, player.pitch_rad = True, yaw, arm

    # ---------- What is in it ----------
    def _commanders(self) -> Dict[int, Optional[str]]:
        desk = self.server.commander_desk
        leaders = desk.commanders if desk is not None else {}
        return {team: getattr(leaders.get(team), "name", None) for team in (TEAM_RED, TEAM_BLUE)}

    def _about(self, name: Optional[str]) -> Mapping[str, Any]:
        return self._texts["commanders"].get(name or "", {})

    def _stand(self, stage: Stage, right: float, ahead: float = 0.0) -> Point:
        return stage.spot(right, ahead, 0.5 * float(self.server.cfg["gameplay"]["player_height"]) + 0.02)

    def _team(self, team: int) -> List["PlayerView"]:
        return [p for p in self.server.gs.players.values() if p.team == team]

    def _introduce(self, now: float) -> None:
        known = all(w in self.seen_before for w in self.audience())
        takes = SHORT if known else LONG
        shots, cards, cues, cast = [], [], [], {}
        top = self.server.nav.cube * (1 + max((z for _, _, z in self.server.nav.solid), default=0))
        points = self.server.mapdata.capture_points or [(0.0, 0.0, 0.0)] * 2
        red = self.server.mapdata.red_base
        at = takes["town"]
        shots.append(shot(0.0, at, ((0.75 * red[0], -0.2 * points[0][1], top + 20), (0.25 * red[0], 0.1 * points[0][1], top + 8)), (points[0], points[-1])))
        town = self._texts["towns"].get(self.arena, {})
        cards.append({"t": [0.3, at], "over": "Tonight's match is in", "title": town.get("name") or self.arena.capitalize(), "line": self.occasion or self._dice.choice(town.get("lines") or [""])})
        cues.append([0.0, "show_intro"])
        names = self._commanders()
        for team in (TEAM_RED, TEAM_BLUE):
            stage, robots = self.stages[self.arena, team], self._team(team)
            if stage is None or not robots:
                continue
            lasts = takes["team"]
            robots.sort(key=lambda p: (not p.is_bot, p.pid))  # people are at the end, where the camera stays longest
            half = GAP * (len(robots) - 1) / 2
            moves = self._dice.sample(MOVES, len(MOVES))
            for i, p in enumerate(robots):
                begins = at + lasts * (0.1 + 0.62 * i / max(1, len(robots) - 1)) - 0.1
                cast[p.pid] = Act(self._stand(stage, GAP * i - half), yaw_towards(*stage.ahead), ((begins, moves[i % len(moves)]),))
            shots.append(shot(at, at + lasts, (stage.spot(-half - 1.4, 4.6, 2.1), stage.spot(half - 0.6, 3.0, 1.45)), (stage.spot(-half + 0.4, 0, 1.0), stage.spot(half - 0.15, 0, 1.15))))
            cards.append({"t": [at + 0.25, at + lasts], "team": team, "over": {TEAM_RED: "The attackers, led by", TEAM_BLUE: "The defenders, led by"}[team],
                          "title": names[team] or {TEAM_RED: "Red", TEAM_BLUE: "Blue"}[team], "line": self._says(names, team)})
            cues.append([at, f"show_{(names[team] or 'team').lower()}"])
            at += lasts
        self._begin("intro", now, at, cast, shots, cards, cues, long=not known)

    def _says(self, names: Mapping[int, Optional[str]], team: int) -> str:
        """Return what a commander has to say, more often than not about how it went the last times."""
        me, them = names[team], names[1 - team]
        if me and them:
            won, times = self.records.streak(names[TEAM_RED], names[TEAM_BLUE])
            if won is not None and self._dice.random() < (0.75 if times > 1 else 0.4):
                which = ("winning" if times > 1 else "won_last") if won == team else ("losing" if times > 1 else "lost_last")
                return self._dice.choice(self._texts["rivals"][which]).format(me=me, them=them, n=times)
        return self._dice.choice(self._about(me).get("lines") or self._texts["anyone"]["lines"])

    def _pose(self, now: float) -> None:
        winner = self.server.winner
        if winner not in (TEAM_RED, TEAM_BLUE):
            return
        stage, robots = self.stages[self.arena, winner], self._team(winner)
        star = player_of_the_match(robots)
        if stage is None or star is None:
            return
        for p in robots:
            if not p.alive:
                self.server.respawn_player(p.pid)
        cast = {star.pid: Act(self._stand(stage, 0.0, 1.5), yaw_towards(*stage.ahead), ((0.5, "salute"), (2.0, "spin"), (3.6, "hop"), (5.2, "wave")))}
        others = [p for p in robots if p is not star]
        for i, p in enumerate(others):
            side = (i - (len(others) - 1) / 2) * 1.5
            cast[p.pid] = Act(self._stand(stage, side, -0.5), yaw_towards(*stage.ahead), tuple((0.2 + 0.3 * self._dice.random() + 1.35 * k, self._dice.choice(("hop", "hop", "wave", "spin"))) for k in range(5)))
        names, score = self._commanders(), self.server.team_captures
        did = [counted(n, *words) for n, words in ((star.captures, ("capture", "captures")), (star.tags, ("tag", "tags")), (star.defences, ("save", "saves"))) if n]
        half = POSE * 0.58
        cards = [
            {"t": [0.2, half], "team": winner, "icon": "star", "over": "Player of the match", "title": star.name, "line": ", ".join(did) or "Kept calm the whole time"},
            {"t": [half, POSE], "team": winner, "icon": "trophy", "over": f"{ {TEAM_RED: 'Red', TEAM_BLUE: 'Blue'}[winner] } wins {score[winner]} to {score[1 - winner]}",
             "title": names[winner] or {TEAM_RED: "The attackers", TEAM_BLUE: "The defenders"}[winner], "line": self._dice.choice(self._about(names[winner]).get("won") or self._texts["anyone"]["won"])},
        ]
        shots = [shot(0.0, half, (stage.spot(-3.6, 5.8, 2.3), stage.spot(-1.0, 4.2, 1.4)), (stage.spot(0, 0.6, 0.9), stage.spot(0, 1.3, 1.1))),
                 shot(half, POSE, (stage.spot(-1.0, 4.2, 1.4), stage.spot(2.4, 5.8, 2.2)), (stage.spot(0, 1.3, 1.1), stage.spot(0, 0.4, 1.0)))]
        self._begin("outro", now, POSE, cast, shots, cards, [[0.0, "show_outro"]], long=True)

    def _begin(self, kind: str, now: float, lasts: float, cast: Dict[int, Act], shots: List[Any], cards: List[Any], cues: List[Any], long: bool) -> None:
        self._skips.clear()
        self.kind, self.began, self.lasts, self.cast = kind, now, lasts, cast
        for card in cards:
            card["t"] = [round(t, 2) for t in card["t"]]
        self.script = {"kind": kind, "began": now, "of": round(lasts, 2), "long": long, "cast": list(cast), "shots": shots, "cards": cards, "cues": [[round(t, 2), name] for t, name in cues]}

    # ---------- What clients are told ----------
    def snapshot(self, now: float) -> Optional[Dict[str, Any]]:
        if self.kind is not None:
            here = self.audience()
            return {**self.script, "skip": [sum(w in self._skips for w in here), len(here)]}
        if 0.0 <= now - self.you_from < YOU + 1.0:  # clients are a little behind
            return {"kind": "you", "began": self.you_from, "of": YOU}
        return None
