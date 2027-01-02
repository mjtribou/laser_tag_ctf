"""A league of commanders that learn from playing the scripted ones, each other and their own past.

    python -m training.league --run first --hours 6 --start training/runs/start.npz
    python -m training.league --run first --hours 2        # goes on where it stopped

First comes school: one commander, without a style of its own, plays the
scripted ones and itself. Once it holds its own, or its time is up, a copy with
each style in training.rewards enters the league. There they play

- the latest version of each other and of themselves, so that both sides learn,
- frozen copies of what everyone used to be, so that old tricks keep failing,
- the scripted commanders,

and meet those they do badly against more often. Where one team attacks and the
other defends, everyone can do only one of the two, and meets only the others:

    python -m training.imitate --kind "assault school" --out training/runs/start
    python -m training.league --run towns --kind assault --shared --start training/runs/start

Ctrl+C, or stopping the
process, saves everything after the matches under way.
"""
from __future__ import annotations

import argparse
import json
import random
import signal
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from game.commander.desk import PARTS
from game.commander.orders import Fire, Job
from game.commander.policy import layout_of, load, read, save
from game.commander.spot_features import HEADS
from game.constants import TEAM_BLUE, TEAM_RED

from . import journal
from .drills import DRILLS, Collection
from .learn import Pupil, Recipe, improve_all
from .net import all_parameters, network, share, shared
from .plan import KINDS, Kind, setup
from .reflex_school import Apprentice
from .ratings import print_ratings, rate
from .rewards import Style, styles
from .crew import Crew
from .upgrade import for_side, sharper, upgrade
from .rollout import Game, Player, join, pack
from .taste import head_start

SCHOOL = "Rookie"
TOGETHER = "everyone"  # the optimiser of those who share weights
SIDES = {TEAM_RED: "attackers", TEAM_BLUE: "defenders"}  # and those of each side, where these differ


@dataclass
class Learner:
    name: str
    style: str = ""
    file: str = ""  # its latest network
    updates: int = 0
    frozen: int = 0  # copies so far
    frozen_at: int = 0  # updates by then


@dataclass
class State:
    round: int = 0
    seconds: float = 0.0  # spent so far, over all sessions
    stage: str = "school"
    kind: str = "classic"  # of game, in training.plan
    learners: List[Learner] = field(default_factory=list)
    shared: bool = False  # whether their networks have the same weights, and learn from everyone's matches
    reflex: str = ""  # the latest network for what robots do by themselves, see game.reflexes
    reflex_updates: int = 0
    past: List[Dict[str, str]] = field(default_factory=list)  # frozen copies: name, file and of whom
    # Recent score of each learner against each opponent, and how many matches it is based on
    scores: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)

    @classmethod
    def read(cls, file: Path) -> "State":
        raw = json.loads(file.read_text())
        raw["learners"] = [Learner(**x) for x in raw["learners"]]
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})  # a run may have begun with something that is gone


DOUBT = 20  # matches that a record is worth before anyone has played
SPOILT = 0.0  # a commander that foretells rounds worse than someone who always says the same has been fed nonsense; they usually get about 0.5


@dataclass
class Plan:
    matches: int = 120  # a round
    school_share: float = 0.25  # of the time, at most
    ready: float = 0.6  # score against the scripted ones to leave school early
    live: float = 0.45  # share of matches against the latest versions
    past: float = 0.3  # against frozen copies; the rest are against scripted commanders
    strongest: int = 12  # of the older copies, which are the only ones to be met
    freeze_after: int = 6  # updates, at the least
    freeze_by: int = 18  # and at the most
    better: float = 0.57  # score against its last copy that makes a new one worth keeping
    arenas: Tuple[str, ...] = ()  # to play on; all of them if there are none here
    drills: float = 0.0  # share of matches that are drills, see training.drills
    drill: str = "real"  # which
    reflexes: float = 0.0  # share of matches in which robots use what they are learning; in half of those only one team, to see what it is worth
    sure: bool = False  # those robots try nothing out: they choose what they think best, and do not learn
    only: Optional[int] = None  # the one team whose commanders learn. The others stay as they are, and are all that those play live
    overlap: bool = False  # whether the next round begins while they still learn from the last one, with them as they were before
    turns: int = 0  # where one team attacks: for so many rounds of training only one side learns, and then the other. Both at once, if 0


@dataclass
class Lessons:
    """What a round of matches has to teach."""

    round: int
    traces: Dict[str, list]
    entries: List[Dict[str, Any]]
    indulge: Dict[str, float]  # as things were at the end of it
    fights: List[Dict[str, np.ndarray]] = field(default_factory=list)  # what robots chose by themselves
    sure: bool = False  # and whether without trying anything out
    packs: Dict[str, list] = field(default_factory=dict)  # what the traces come to, if that has been worked out already


class Teacher:
    """Lets everyone learn from the last round, one after the other, while matches go on."""

    def __init__(self, league: "League", crew: Optional[Crew] = None) -> None:
        self._league, self._crew = league, crew
        self._lessons, league.lessons = league.lessons, None
        self._learners = list(league.state.learners)
        self._done: Dict[str, Learner] = {} if self._lessons else {x.name: x for x in self._learners}
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        if self._lessons:
            self._thread.start()

    def _work(self) -> None:
        try:
            for some in self._league.classes(self._learners):
                self._league._teach(some, self._lessons)
                self._done.update({x.name: x for x in some})
                if self._crew:
                    self._crew.look_again()
            if self._league.apprentice is not None:
                self._league.apprentice.learn(self._lessons.round, self._lessons.fights, self._lessons.entries, self._lessons.sure)
        except BaseException as error:
            self._error = error
            if self._crew:
                self._crew.look_again()

    def ready(self, game: Game) -> Optional[Game]:
        """Return a match with everyone as they are now, or None if one of them is still learning.

        With ``overlap`` they play as they were before that. What they learn from
        such matches later is one update behind, which makes next to no
        difference as every choice comes with how likely it was. But otherwise
        all computers wait, which was a quarter of the time.
        """
        if self._error:
            raise self._error
        who = {}
        for side in ("red", "blue"):
            player = getattr(game, side)
            if any(player.name == x.name for x in self._learners):
                if player.name not in self._done and not self._league.plan.overlap:
                    return None
                who[side] = replace(player, file=next(x.file for x in self._learners if x.name == player.name))
        latest = self._league.state.reflex  # matches do not wait for this one: it learns from what its last few versions did just as well
        return replace(game, **who, reflexes=tuple(f and latest for f in game.reflexes))

    def finish(self) -> None:
        if self._lessons:
            self._thread.join()
        if self._error:
            raise self._error


class League:
    def __init__(self, folder: Path, plan: Plan, recipe: Recipe, seed: int = 1, kind: str = "classic", device: str = "cpu") -> None:
        self.device = device  # to learn on
        self.folder, self.plan, self.recipe = Path(folder), plan, recipe
        self.weights = self.folder / "weights"
        self.weights.mkdir(parents=True, exist_ok=True)
        self.dice = random.Random(seed)
        self.nets: Dict[str, Net] = {}
        self.optimisers: Dict[str, torch.optim.Optimizer] = {}
        self.lessons: Optional[Lessons] = None  # from the last round, for the next
        self.moments = Collection()  # of its matches, for drills
        if (self.folder / "moments.json").exists():
            self.moments.add(json.loads((self.folder / "moments.json").read_text()))
        self.state = State(kind=kind)
        if (self.folder / "league.json").exists():
            self.state = State.read(self.folder / "league.json")
            memory = torch.load(self.folder / "learners.pt", weights_only=True)
            for learner in self.state.learners:
                self._seat(learner, load(learner.file)[0], memory.get(learner.name))
            if self.state.shared:
                self._join(memory)
            self.dice.seed(f"{seed}/{self.state.round}")
        self.apprentice = Apprentice(self.folder, self.state, device) if plan.reflexes else None

    @property
    def kind(self) -> Kind:
        return KINDS[self.state.kind]

    @property
    def styles(self) -> Dict[str, Style]:
        return styles(self.state.kind)

    # ---------- Who is in it ----------
    def side(self, name: str) -> Optional[int]:
        """Return the only team that a learner can play for, if there is one. Its older copies are the same."""
        style = self.styles.get(name)
        return style.side if style else None

    def classes(self, learners: List[Learner]) -> List[List[Learner]]:
        """Return who learns together: all who share weights, but those who attack have others than those who defend."""
        if not self.state.shared:
            return [[x] for x in learners]
        return [some for side in (None, *SIDES) if (some := [x for x in learners if self.side(x.name) == side])]

    def _together(self, learners: List[Learner]) -> str:
        """Return the name of the optimiser for some who learn together."""
        return SIDES.get(self.side(learners[0].name), TOGETHER) if self.state.shared else learners[0].name

    def _seat(self, learner: Learner, weights: Dict[str, np.ndarray], memory: Optional[Dict[str, Any]] = None) -> None:
        net = network(self.kind.layout)
        net.set_weights(weights)
        net.to(self.device)
        self.nets[learner.name] = net
        self.optimisers[learner.name] = torch.optim.Adam(net.parameters(), self.recipe.rate, eps=1e-5)
        if memory:
            self._recall(self.optimisers[learner.name], memory)

    def _recall(self, optimiser: torch.optim.Optimizer, memory: Dict[str, Any]) -> None:
        """Go on where an optimiser was, but as fast as asked for now: it also remembers how fast it was."""
        optimiser.load_state_dict(memory)
        for group in optimiser.param_groups:
            group["lr"] = self.recipe.rate

    def _join(self, memory: Optional[Dict[str, Any]] = None) -> None:
        """Have everyone on a side share weights from now on, and learn as one."""
        self.optimisers = {}
        for some in self.classes(self.state.learners):
            nets, name = [self.nets[x.name] for x in some], self._together(some)
            share(nets)
            self.optimisers[name] = torch.optim.Adam(all_parameters(nets), self.recipe.rate, eps=1e-5)
            if memory:
                self._recall(self.optimisers[name], memory[name])

    def _enter(self, name: str, style: str, weights: Dict[str, np.ndarray]) -> None:
        learner = Learner(name, style)
        self.state.learners.append(learner)
        self._seat(learner, weights)
        self._write(learner)

    def _write(self, learner: Learner) -> None:
        file = self.weights / f"{learner.name}-{learner.updates:04d}.npz"
        about = self.styles[learner.style].about if learner.style else "Learned from everyone, and copies no one"
        save(file, self.nets[learner.name].weights(), {"name": learner.name, "about": about, "updates": learner.updates}, self.kind.layout)
        learner.file = str(file)

    def begin_sides(self, start: Optional[Path], together: bool = False) -> None:
        """Begin where one team attacks and the other defends: those with the same side start alike, each with a push towards its style."""
        layout = self.kind.layout
        weights = {side: load(start / f"{part}.npz")[0] if start else for_side(network(layout).weights(), part, layout) for side, part in PARTS.items()}
        self.state.stage, self.state.shared = "league", together
        for style in self.styles.values():
            self._enter(style.name, style.name, head_start(weights[style.side], style.likes, layout=layout))
        if together:
            self._join()
        for x in self.state.learners:
            self._freeze(x)
        self.save()

    def adopt(self, agent: Path) -> None:
        """Go on with what the robots of another league have learned to do by themselves."""
        if self.apprentice is None or self.state.round:
            raise ValueError("Only a new league that trains them can take over an agent for robots")
        self.apprentice.adopt(agent)
        self.save()

    def begin(self, start: Optional[Path]) -> None:
        self._enter(SCHOOL, "", load(start)[0] if start else network(self.kind.layout).weights())
        self.save()

    def take_over(self, folder: Path, olds: int = 3, steady: float = 0.0, together: bool = False, warmth: float = 1.0) -> None:
        """Go on with the commanders of another league, given a map if they had none.

        They meet those they were, some from before, and the very first.
        ``steady`` makes them likelier to keep an order: who never does cannot
        find out what it is worth. Commanders who gave new orders 96% of the
        time won as much against each other with a push of 6, which made it 57%,
        but two or three rounds in a hundred less against the scripted ones.
        ``together`` is for those who share weights already, see training.unite.
        ``warmth`` below 1 has them choose what they like best more often, from then on.
        """
        before = State.read(folder / "league.json")
        for x in before.learners:
            self.state.past.append({"name": f"{x.name}-old", "file": self._bring(folder, x.file), "of": x.name})
            past = [p for p in before.past if p["of"] == x.name]
            for p in past[:1] * (len(past) > olds + 1) + past[-olds - 1:-1]:
                self.state.past.append({**p, "name": f"{p['name']}-old", "file": self._bring(folder, p["file"])})
            weights, about = load(self._bring(folder, x.file))
            weights = weights if about["version"] == self.kind.layout.version else upgrade(weights, to=self.kind.layout)
            weights = sharper(weights, warmth)
            weights["orders.bias"] = np.array(weights["orders.bias"])
            weights["orders.bias"][self.kind.layout.slices["keep"].start + 1] += steady
            self._enter(x.name, x.style, weights)
        if together:
            self.state.shared = True
            if not all(shared([self.nets[x.name].weights() for x in some]) for some in self.classes(self.state.learners)):
                raise ValueError(f"The commanders in {folder} do not share weights. training.unite makes a run of some who do")
            self._join()
        self.state.stage = "league"
        self.save()

    def _bring(self, folder: Path, file: str) -> str:
        """Copy a network from another league, which may have been moved, and return where it is now."""
        to = self.folder / "olds" / f"{Path(folder).name}_{Path(file).name}"  # others may have the same name
        to.parent.mkdir(exist_ok=True)
        there = [folder / part / Path(file).name for part in ("weights", "olds")] + [Path(file)]  # the last for those it had from yet another
        weights, about = read(next(f for f in there if f.exists()))
        layout = layout_of(about["version"])
        if layout is None:  # from before the latest change; the others can play as they are
            layout = self.kind.layout
            weights = upgrade(weights, to=layout)
        save(to, weights, about, layout)
        return str(to)

    def graduate(self) -> None:
        """Everyone with a style of their own starts from what the first one has learned, with a push in their direction."""
        rookie = self.state.learners[0]
        self._freeze(rookie)
        weights = self.nets[rookie.name].weights()
        self.state.learners, self.state.stage = [], "league"
        self.nets.clear()
        self.optimisers.clear()
        for style in self.styles.values():
            self._enter(style.name, style.name, head_start(weights, style.likes, layout=self.kind.layout))
        print(f"School is over after {rookie.updates} updates. In the league: {', '.join(self.styles)}", flush=True)

    def _freeze(self, learner: Learner) -> None:
        learner.frozen += 1
        learner.frozen_at = learner.updates
        name = f"{learner.name}-{learner.frozen}"
        self.state.past.append({"name": name, "file": learner.file, "of": learner.name})
        print(f"{name} is frozen, after {learner.updates} updates", flush=True)

    def save(self) -> None:
        torch.save({name: o.state_dict() for name, o in self.optimisers.items()}, self.folder / "learners.partial")
        (self.folder / "learners.partial").replace(self.folder / "learners.pt")
        partial = self.folder / "moments.partial"
        partial.write_text(json.dumps(self.moments.all(), separators=(",", ":")))
        partial.replace(self.folder / "moments.json")
        partial = self.folder / "league.partial"
        partial.write_text(json.dumps(asdict(self.state), indent=1))
        partial.replace(self.folder / "league.json")

    # ---------- Who plays whom ----------
    def score(self, me: str, you: str) -> float:
        return self.state.scores.get(me, {}).get(you, [0.5, 0])[0]

    def _tough(self, me: str, names: List[str]) -> str:
        """Pick an opponent, those that ``me`` does badly against most often. The others teach little, but must not be forgotten."""
        return self.dice.choices(names, [0.03 + (1.0 - self.score(me, n)) ** 2 for n in names])[0]

    def _rivals(self, side: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
        """Return the older copies worth playing for someone on a ``side``: the strongest, and those that have played too little to tell.

        How strong is judged by all commanders together, as each has met them only so often.
        """
        def record(name: str) -> Tuple[float, int]:
            cells = [self.state.scores.get(x.name, {}).get(name, [0.5, 0]) for x in self.state.learners]  # nobody plays their own side
            played = sum(n for _, n in cells)
            return (sum(score * n for score, n in cells) + 0.5 * DOUBT) / (played + DOUBT), played

        past = {p["name"]: (p, *record(p["name"])) for p in self.state.past if side is None or self.side(p["of"]) != side}
        known = sorted((n for n, (_, _, played) in past.items() if played >= 2 * DOUBT), key=lambda n: past[n][1])
        chosen = {*known[: self.plan.strongest], *(n for n, (_, _, played) in past.items() if played < 2 * DOUBT)}
        return {n: p for n, (p, _, _) in past.items() if n in chosen}

    def _latest(self, learner: Learner) -> Player:
        return Player(learner.name, learner.file, learner.style)

    def opponent(self, learner: Learner) -> Tuple[Player, bool]:
        """Return who to play next, and whether they learn from it as well."""
        plan, roll, side = self.plan, self.dice.random(), self.side(learner.name)
        if roll < plan.live:
            rival = self.dice.choice([x for x in self.state.learners if side is None or self.side(x.name) != side])
            return self._latest(rival), True
        if roll < plan.live + plan.past and self.state.past:
            if side is not None:
                past = self._rivals(side)
                pick = self._tough(learner.name, list(past))
                return Player(pick, past[pick]["file"]), False
            mine, past = f"{learner.name}-{learner.frozen}", self._rivals()
            past.update((p["name"], p) for p in self.state.past if p["name"] == mine)
            # A quarter against its own last copy, to see whether it has got better
            pick = mine if mine in past and self.dice.random() < 0.25 else self._tough(learner.name, list(past))
            return Player(pick, past[pick]["file"]), False
        return Player(self._tough(learner.name, list(self.kind.scripted))), False

    def _whose_turn(self, number: int) -> Optional[int]:
        """Return the only team that learns in a round of training, or None if everyone does.

        Against someone who changes as well, it is hard to find out what works.
        """
        if self.plan.only is not None or not self.plan.turns:
            return self.plan.only
        return (TEAM_BLUE, TEAM_RED)[(number - 1) // self.plan.turns % 2]

    def draw(self) -> List[Game]:
        """Draw up a round of matches."""
        only = self._whose_turn(self.state.round + 1)
        games, pupils = [], [x for x in self.state.learners if only is None or self.side(x.name) == only]
        for i in range(self.plan.matches):
            learner = pupils[i % len(pupils)]
            me, (you, live) = self._latest(learner), self.opponent(learner)
            side = self.side(learner.name)
            home = self.dice.random() < 0.5 if side is None else side == TEAM_RED
            keep = (TEAM_RED, TEAM_BLUE) if live and only is None else (TEAM_RED if home else TEAM_BLUE,)
            roll, latest = self.dice.random() / self.plan.reflexes if self.plan.reflexes else 1.0, self.state.reflex
            reflexes = ("", "") if roll >= 1.0 else (latest, latest) if roll >= 0.5 else (latest, "") if roll >= 0.25 else ("", latest)
            games.append(Game(setup(self.dice, kind=self.state.kind, arenas=self.plan.arenas, drills=self.plan.drills,
                                    moments=self.moments if self.plan.drill != "point" else None, drill=self.plan.drill), *((me, you) if home else (you, me)), keep=keep, reflexes=reflexes, sure=self.plan.sure and any(reflexes)))
        # The longest first, so that nobody waits for them: they take longer with more robots
        return sorted(games, key=lambda g: (g.setup.arena not in self.kind.lengthy, -g.setup.per_team))

    # ---------- Learning ----------
    def _note(self, me: str, you: str, score: float) -> None:
        cell = self.state.scores.setdefault(me, {}).setdefault(you, [0.5, 0])
        cell[1] += 1
        cell[0] += (score - cell[0]) * max(0.06, 1.0 / (cell[1] + 1))

    def round(self, crew: Crew) -> None:
        """Play a round of matches, while everyone learns from the one before.

        Nobody plays before they have learned from it, unless the plan has an
        overlap. But they do not wait for the others, so that the workers have
        something to do in the meantime.
        """
        began, state = time.time(), self.state
        games = self.draw()
        teacher = Teacher(self, crew)
        state.round += 1
        traces: Dict[str, list] = {x.name: [] for x in state.learners}
        packs: Dict[str, list] = {x.name: [] for x in state.learners}
        entries, fights = [], []
        for played in crew.play(games, ready=teacher.ready):
            entry = journal.match_entry(played, round=state.round, stage=state.stage)
            if played.game.setup.seed % 30:  # what drills began from takes a lot of room, so keep it for a few to watch
                entry.pop("moments", None)
            journal.add(self.folder / "matches.jsonl", entry)
            entries.append(entry)
            self.moments.add(played.moments)
            fights += played.fights
            players = (played.game.red, played.game.blue)
            for team, me, you in ((TEAM_RED, *players), (TEAM_BLUE, *players[::-1])):
                if team in played.traces:
                    trace = played.traces[team]
                    traces[me.name].append(trace)
                    if trace.views:
                        packs[me.name].append(pack([trace]))  # now, while others play, as it takes a while for a whole round
                        trace.views = []  # which takes a lot of room, and has done its work
                    if me.name != you.name and not played.game.setup.drill:
                        self._note(me.name, you.name, played.result.score(team))
        teacher.finish()
        self.lessons = Lessons(state.round, traces, entries, {x.name: self.indulge(x) for x in state.learners}, fights, self.plan.sure, packs)
        waited = time.time() - began
        state.seconds += waited
        self.save()
        print(f"round {state.round} ({state.stage}, {state.seconds / 3600:.2f} h): {len(entries) / waited * 60:.0f} matches a minute, "
              + (", ".join(f"{x.name} {self.against_scripted(x):.2f}" for x in state.learners) if self._whose_turn(state.round) is None else self._against_still(entries)) + self._practised(entries), flush=True)

    def _practised(self, entries: List[Dict[str, Any]]) -> str:
        """Return how attackers did in each kind of practice."""
        if not self.kind.sides:
            return ""
        out = []
        for drill in DRILLS:
            won, lost = np.array([e["captures"] for e in entries if e.get("drill") == drill]).reshape(-1, 2).sum(axis=0)
            if won + lost:
                out.append(f"{drill} {100 * won / (won + lost):.0f}% of {won + lost}")
        return "; attackers won in practice: " + ", ".join(out) if out else ""

    def _against_still(self, entries: List[Dict[str, Any]]) -> str:
        """Return how those who learn did in a round against those who do not."""
        side = self._whose_turn(self.state.round)
        rounds = np.array([e["captures"][::-1 if side == TEAM_BLUE else 1] for e in journal.whole(entries) if all(e[s]["name"] in self.nets for s in ("red", "blue"))]).reshape(-1, 2).sum(axis=0)
        return f"{SIDES[side]} learn, {100 * rounds[0] / max(1, rounds.sum()):.1f}% of {rounds.sum()} rounds won against those who stay as they are"

    def learn(self) -> None:
        """Learn from the last round, if that is still to be done."""
        Teacher(self).finish()
        self.save()

    def _teach(self, learners: List[Learner], lessons: "Lessons") -> None:
        """Have one commander learn, or several who share weights."""
        found = [(x, lessons.traces.pop(x.name)) for x in learners if lessons.traces.get(x.name)]
        if not found:
            return
        pupils = [Pupil(self.nets[x.name], join(lessons.packs.pop(x.name)) if lessons.packs.get(x.name) else pack(traces), self.styles.get(x.style), lessons.indulge[x.name], self.kind.sides and self.side(x.name) == TEAM_RED) for x, traces in found]
        logs = improve_all(pupils, self.optimisers[self._together(learners)], self.recipe)
        for (learner, traces), log in zip(found, logs):
            self._graded(learner, traces, lessons, log)

    def _graded(self, learner: Learner, traces: list, lessons: "Lessons", log: Dict[str, float]) -> None:
        """Save what a commander has become, and write down how it did."""
        entries = lessons.entries
        learner.updates += 1
        if log.get("explained", 0.0) < SPOILT and learner.updates > 5:
            print(f"WARNING: {learner.name} could not make sense of round {lessons.round} (explained {log['explained']}). Look for numbers that are far too large in what commanders see", flush=True)
        self._write(learner)
        habits = [e["habits"][side == "blue"] for e in entries for side in ("red", "blue") if e[side]["name"] == learner.name]
        scores = self.state.scores.get(learner.name, {})
        mine = scores.get(f"{learner.name}-{learner.frozen}", [0.5, 0])
        journal.add(self.folder / "updates.jsonl", {
            "round": lessons.round, "hours": round(self.state.seconds / 3600, 3), "learner": learner.name, "update": learner.updates,
            "file": Path(learner.file).name, "matches": len(traces), "decisions": sum(len(t.rewards) for t in traces),
            "new_orders": round(sum(sum(t.sent) for t in traces) / max(1, sum(int(k.sum()) for t in traces for k in t.may_keep)), 3),
            "reward": round(float(np.mean([t.rewards.sum() for t in traces])), 4), "style": round(float(np.mean([t.style.sum() for t in traces])), 4),
            "scripted": round(self.against_scripted(learner), 4), "last_copy": round(mine[0], 4), **log,
            **({"finer": self._finer(traces)} if self.kind.spots else {}),
            "habits": {h: round(float(np.mean([x[h] for x in habits])), 3) for h in habits[0]} if habits else {},
        })
        since = learner.updates - learner.frozen_at
        if self.state.stage == "league" and (since >= self.plan.freeze_by or (since >= self.plan.freeze_after and mine[0] >= self.plan.better)):
            self._freeze(learner)

    @staticmethod
    def _finer(traces: list) -> Dict[str, float]:
        """Return how often new orders made use of what only commanders with a map can say."""
        given = np.concatenate([a[a[:, 0] == 0] for t in traces for a in t.actions])
        column = {name: i for i, name in enumerate(HEADS)}
        going = given[given[:, column["job"]] == int(Job.GO)]
        return {"timed": round(float((given[:, column["when"]] > 0).mean()), 3), "watching": round(float((going[:, column["eyes"]] > 0).mean()), 3),
                **{f"fire_{f.name.lower()}": round(float((given[:, column["fire"]] == f).mean()), 3) for f in Fire if f}}

    def indulge(self, learner: Learner) -> float:
        """Return how much a learner may play to its own taste: only as much as it can afford."""
        return float(np.clip((self.against_scripted(learner) - 0.55) / 0.15, 0.1, 1.0))

    def against_scripted(self, learner: Learner) -> float:
        return float(np.mean([self.score(learner.name, n) for n in self.kind.scripted]))

    def run(self, crew: Crew, hours: float, enough: Optional[int] = None) -> None:
        """Go on for this many hours, counting only this session, or this many rounds."""
        stopping = []
        for sign in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sign, lambda *_: stopping.append(1))
        began, first, longest = time.time(), self.state.round, 0.0
        while not stopping and (enough is None or self.state.round - first < enough):
            spent = time.time() - began
            if spent + longest > hours * 3600:
                break
            if self.state.stage == "school":
                rookie = self.state.learners[0]
                if spent > hours * 3600 * self.plan.school_share or (rookie.updates >= 15 and self.against_scripted(rookie) >= self.plan.ready):
                    self.learn()
                    self.graduate()
                    self.save()
            start = time.time()
            self.round(crew)
            longest = max(longest, time.time() - start)
        self.learn()
        self.report()

    def report(self) -> None:
        entries = list(journal.read(self.folder / "matches.jsonl"))
        entries, scripted = journal.whole(entries)[-4000:], list(self.kind.scripted)
        if self.kind.sides:
            entries, scripted = journal.sided(entries), [f"{n} {does}" for n in scripted for does in journal.DOES.values()]
        ratings = rate(journal.results(entries), scripted)
        (self.folder / "ratings.json").write_text(json.dumps({k: list(v) for k, v in ratings.items()}, indent=1))
        print(print_ratings(ratings), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="a name; everything goes to training/runs/NAME")
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--rounds", type=int, help="stop after this many")
    parser.add_argument("--start", type=Path, help="a network to start a new run from, or for --kind assault a folder with two")
    parser.add_argument("--agent", type=Path, help="what robots do by themselves to start a new run from, with --reflexes")
    parser.add_argument("--upgrade", type=Path, help="another run for rounds: start with its commanders, given a map if they had none. Needs --kind spots or plans")
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--helpers", action="store_true", help="let other computers help, see training.crew. Then --workers may be 0")
    parser.add_argument("--threads", type=int, default=8, help="for learning, while the workers rest")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="for learning")
    parser.add_argument("--matches", type=int, default=Plan.matches, help="in a round")
    parser.add_argument("--live", type=float, default=Plan.live, help="share of matches against the latest versions of each other")
    parser.add_argument("--past", type=float, default=Plan.past, help="share against older copies. The rest are against the scripted commanders")
    parser.add_argument("--rate", type=float, default=Recipe.rate, help="how fast to learn")
    parser.add_argument("--openness", type=float, default=Recipe.openness, help="reward for keeping an open mind")
    parser.add_argument("--only", choices=list(SIDES.values()), help="with --kind assault: just these learn, and the others stay as they are")
    parser.add_argument("--taste", type=float, default=Recipe.taste, help="how much their styles matter")
    parser.add_argument("--steady", type=float, default=0.0, help="with --upgrade: how much likelier they are to keep an order to begin with")
    parser.add_argument("--warmth", type=float, default=1.0, help="with --upgrade: below 1 they leave less to chance, from then on")
    parser.add_argument("--turns", type=int, default=0, metavar="ROUNDS", help="with --kind assault: for so many rounds of training only one side learns, and then the other")
    parser.add_argument("--overlap", action="store_true", help="begin the next round while they still learn from the last one")
    parser.add_argument("--shared", action="store_true", help="with --upgrade of a run from training.unite, or --kind assault: everyone learns from all matches, or all of their side")
    parser.add_argument("--duty", type=float, default=Recipe.duty, help="what it costs attackers to leave the flag lying with nobody sent for it, each time they decide, when winning a round is worth 1")
    parser.add_argument("--effort", type=float, default=Recipe.effort, help="what a new order costs, when winning a round is worth 1")
    parser.add_argument("--arenas", default="", help="only play on these, with commas between them")
    parser.add_argument("--drills", type=float, default=Plan.drills, help="share of matches that are short drills, for rounds only")
    parser.add_argument("--drill", choices=(*DRILLS, "mixed"), default=Plan.drill, help="which: from moments of its own matches, around a point, or, where one team attacks, taking a point and taking it back. Or all but the second")
    parser.add_argument("--reflexes", type=float, default=Plan.reflexes, help="share of matches in which robots learn where to look and how to fight, for rounds only")
    parser.add_argument("--sure", action="store_true", help="have those robots do what they think best instead of trying things out; they do not learn meanwhile")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--kind", choices=KINDS, default="classic", help="of game, for a new run")
    args = parser.parse_args()
    if min(args.live, args.past) < 0 or args.live + args.past > 1:
        parser.error("--live and --past are shares of all matches, and cannot be more than 1 together")
    arenas = tuple(a for a in args.arenas.split(",") if a)
    if unknown := set(arenas) - set(KINDS[args.kind].arenas):
        parser.error(f"--arenas: nobody plays {args.kind} on {', '.join(sorted(unknown))}")
    if (args.only or args.turns) and args.kind != "assault":
        parser.error("--only and --turns are for --kind assault")
    if args.reflexes and args.kind == "classic":
        parser.error("--reflexes are for rounds")
    if args.drills and args.kind == "classic":
        parser.error("--drills are for rounds")
    if args.drill in ("take", "retake", "mixed") and args.kind != "assault":
        parser.error("That drill is for --kind assault")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    league = League(journal.RUNS / args.run, Plan(matches=args.matches, live=args.live, past=args.past, arenas=arenas, drills=args.drills, drill=args.drill, reflexes=args.reflexes, sure=args.sure, only=next((side for side, name in SIDES.items() if name == args.only), None), turns=args.turns, overlap=args.overlap), Recipe(rate=args.rate, taste=args.taste, effort=args.effort, duty=args.duty, openness=args.openness), args.seed, args.kind, args.device)
    with Crew(args.workers, kind=league.state.kind, door=league.folder / "helpers.sock" if args.helpers else None) as crew:
        if not league.state.learners:
            if args.upgrade:
                league.take_over(args.upgrade, steady=args.steady, together=args.shared, warmth=args.warmth)
            elif league.kind.sides:
                league.begin_sides(args.start, args.shared)
            else:
                league.begin(args.start)
            if args.agent:
                league.adopt(args.agent)
        league.run(crew, args.hours, args.rounds)


if __name__ == "__main__":
    main()
