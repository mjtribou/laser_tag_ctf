"""Make a page about a run: ratings, progress, who beats whom, and how everyone plays.

    python -m training.report first --out replays/training.html

It is one file, and can be made while the run is going on. With ``--every 60``
it is made again every minute, with its numbers in a file beside it, and an open
page keeps up with them if it comes from a web server.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from game.blasters import BLASTERS
from game.commander.assault import ABOUT
from game.commander.point_scripted import POINT_PERSONALITIES
from game.commander.scripted import PERSONALITIES
from game.gadgets import GADGETS

from . import journal, situations
from .plan import KINDS
from .ratings import Rating, rate, table
from .rewards import ASSAULT_STYLES, HABITS, ROUND_STYLES, STYLES

RECENT = 3000  # matches that count for ratings and for who beats whom
WINDOW, FAR_BACK, ENOUGH = 10, 30, 80  # rounds of training behind a point of a line made of few matches, at least and at most, and points to have
POINTS = 80  # of a line, at most


def _won(matches: List[Dict[str, Any]], hours: Dict[int, float]) -> Dict[str, Dict[str, List[List[float]]]]:
    """Return what share of the points each learner took off each scripted commander, through time.

    A point is a round won, or a flag captured in the classic game. They say more
    than whole matches, of which there are few against any one opponent.
    """
    points: Dict[Any, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for e in matches:
        for i, (side, other) in enumerate((("red", "blue"), ("blue", "red"))):
            if e[side].get("file") and not e[other].get("file"):
                cell = points[e[side]["name"], e[other]["name"]][e["round"]]
                cell[0] += e["captures"][i]
                cell[1] += e["captures"][1 - i]
    out: Dict[str, Dict[str, List[List[float]]]] = defaultdict(dict)
    for (me, you), by_round in points.items():
        first, last, line = min(by_round), max(by_round), []
        for r in range(min(first + 3, last), last + 1, max(1, (last - first) // POINTS)):
            mine = total = 0
            for q in range(r, max(first, r - FAR_BACK + 1) - 1, -1):
                if q <= r - WINDOW and total >= ENOUGH:
                    break
                if q in by_round:
                    mine, total = mine + by_round[q][0], total + sum(by_round[q])
            if total >= ENOUGH // 2 and r in hours:
                line.append([hours[r], round(mine / total, 3), total])
        if line:
            out[me][you] = line
    return out


def _rated(matches: List[Dict[str, Any]], recent: int, scripted: Iterable[str]) -> Dict[str, Rating]:
    """Rate everyone as they are now, from all matches of the run.

    Those who never change can be judged by every match they played. Those who
    learn were somebody else before the last ``recent`` matches.
    """
    files: Dict[str, set] = defaultdict(set)
    for e in matches:
        for side in ("red", "blue"):
            files[e[side]["name"]].add(e[side].get("file"))
    now = {e[side]["name"] for e in matches[-recent:] for side in ("red", "blue")}
    results = []
    for back, e in zip(range(len(matches) - 1, -1, -1), matches):
        red, blue = ((name, back // recent if len(files[name]) > 1 else 0) for name in (e["red"]["name"], e["blue"]["name"]))
        results.append((red, blue, journal.score_of(e)))
    rated = rate(results, [(name, 0) for name in scripted])
    return {name: r for (name, age), r in rated.items() if age == 0 and (name in now or len(files[name]) == 1)}


def _turns(updates: Sequence[Dict[str, Any]], sides: Sequence[Sequence[str]]) -> List[List[float]]:
    """Return when each turn at learning began, in hours, and whose it was: 0 for attackers. Empty if they did not take turns."""
    who: Dict[int, set] = defaultdict(set)
    hours = {u["round"]: u["hours"] for u in updates}
    for u in updates:
        who[u["round"]].update(i for i, names in enumerate(sides) if u["learner"] in names)
    out: List[List[float]] = []
    began = 0.0  # a round is listed by when it was over, and the next one begins then
    for number in sorted(who):
        if len(who[number]) != 1:
            return []
        side = next(iter(who[number]))
        if not out or out[-1][1] != side:
            out.append([began, side])
        began = hours[number]
    return out if len(out) > 1 else []


def _speed(matches: List[Dict[str, Any]], hours: Dict[int, float]) -> List[List[float]]:
    """Return how many matches a minute were played, through time."""
    count: Dict[int, int] = defaultdict(int)
    for e in matches:
        count[e["round"]] += 1
    return [[hours[r], round(count[r] / (60.0 * (hours[r + 1] - hours[r])), 1)] for r in sorted(hours) if hours.get(r + 1, 0.0) > hours[r]]


# ---------- Attack and defend ----------
RUSHER = "Comet attacks"


def _balance(matches: List[Dict[str, Any]], hours: Dict[int, float], since: int = 0) -> Dict[str, Any]:
    """Return what share of the rounds attackers win, and who only rushes, by round of training and by arena, all against commanders who learn."""
    kinds = {"learned": lambda e: e["red"].get("file") and "-" not in e["red"]["name"], "rush": lambda e: e["red"]["name"] == RUSHER}
    found = {k: [e for e in matches if test(e) and e["blue"].get("file") and "-" not in e["blue"]["name"]] for k, test in kinds.items()}
    out: Dict[str, Any] = {"lines": {}, "arenas": {}}
    for kind, some in found.items():
        by_round: Dict[int, List[List[int]]] = defaultdict(list)
        for e in some:
            by_round[e["round"]].append(e["captures"])
        out["lines"][kind] = []
        for r in sorted(by_round):
            pairs = [c for q in range(r - WINDOW + 1, r + 1) for c in by_round.get(q, ())]
            won, total = sum(c[0] for c in pairs), sum(map(sum, pairs))
            if total >= ENOUGH and r in hours:
                out["lines"][kind].append([hours[r], round(won / total, 3), total])
        late = [e for e in some if e["round"] >= max(since, max(hours, default=0) - LATELY + 1)]
        out["arenas"][kind] = {a: _share([e["captures"] for e in late if e["arena"] == a]) for a in sorted({e["arena"] for e in late})}
        out["arenas"][kind]["all"] = _share([e["captures"] for e in late])
    return out


# ---------- Blasters ----------
REACHES = (4, 8, 12, 18, 26)  # metres between two robots, where one band ends and the next begins


def _by_reach(matches: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Return how often each blaster puts out each other one rather than the other way round, by how far apart they were.

    "all" is against both others, which count the same however often they meet.
    """
    count: Dict[str, Counter] = defaultdict(Counter)
    for e in matches:
        for who, metres in e.get("ranges", {}).items():
            count[who].update(bisect_right(REACHES, m) for m in metres)
    if not count:
        return {}
    pairs: Dict[str, Dict[str, List[Optional[List[float]]]]] = {}
    for a in BLASTERS:
        pairs[a] = {}
        for b in BLASTERS:
            if a != b:
                met = [(count[f"{a}>{b}"][i], count[f"{b}>{a}"][i]) for i in range(len(REACHES) + 1)]
                pairs[a][b] = [[round(won / (won + lost), 3), won + lost] if won + lost else None for won, lost in met]
        both = list(zip(*pairs[a].values()))
        pairs[a]["all"] = [[round(float(np.mean([s[0] for s in two])), 3), sum(s[1] for s in two)] if all(two) else None for two in both]
    return {"ends": REACHES, "pairs": pairs}


# ---------- Grenades ----------
def _gadgets(matches: Sequence[Dict[str, Any]], late: Sequence[Dict[str, Any]], hours: Dict[int, float]) -> Dict[str, Any]:
    """Return what share of each commander's robots begin a round with each kind of grenade, now and, for those who learn, by round of training."""
    now: Dict[str, Counter] = defaultdict(Counter)
    through: Dict[str, Dict[int, Counter]] = defaultdict(lambda: defaultdict(Counter))

    def share(has: Counter, gadget: str) -> List[float]:
        return [round(has[gadget] / sum(has.values()), 3), sum(has.values())]

    for e in late:
        for side, has in zip(("red", "blue"), e.get("gadgets", ())):
            now[e[side]["name"]].update(has)
    for e in matches:
        for side, has in zip(("red", "blue"), e.get("gadgets", ())):
            if e["round"] in hours and e[side].get("file") and "-" not in e[side]["name"]:  # no older copies
                through[e[side]["name"]][e["round"]].update(has)
    return {
        "now": {n: {g: share(has, g) for g in GADGETS} for n, has in now.items() if has},
        "lines": {n: {g: [[hours[r], *share(has, g)] for r, has in sorted(rows.items()) if has] for g in GADGETS} for n, rows in through.items()},
    } if any(now.values()) else {}


def _beyond_luck(unlike: float, free: int) -> bool:
    """Return whether groups differ by more than luck explains, all but once in a hundred times. ``unlike`` is their chi-squared (Wilson and Hilferty's rule)."""
    return free > 0 and ((unlike / free) ** (1 / 3) - 1 + 2 / (9 * free)) / (2 / (9 * free)) ** 0.5 > 2.33


def _of_rounds(pairs: Sequence[Sequence[int]]) -> Optional[List[float]]:
    """Return what share of all rounds the first one won, how unsure that is as whole matches go one way or the other, and how many matches it is from."""
    a, b = np.array(pairs, float).reshape(-1, 2).T
    total = float((a + b).sum())
    if not total:
        return None
    share = float(a.sum()) / total
    return [share, 1.96 * float(((a - share * (a + b)) ** 2).sum()) ** 0.5 / total, len(a)]


def _meetings(matches: List[Dict[str, Any]], hours: Dict[int, float]) -> Dict[str, Any]:
    """Return how each attacker who learns does against each defender who does, the newest of both, through time.

    Both keep changing, so what moves here is who has found an answer to whom. Few
    matches are behind each point, so it also says how far luck could move it, and
    whether separate stretches of the training differ by more than that.
    """
    found: Dict[Tuple[str, str], Dict[int, List[List[int]]]] = defaultdict(lambda: defaultdict(list))
    for e in matches:
        if all(e[side].get("file") and "-" not in e[side]["name"] for side in ("red", "blue")):
            found[e["red"]["name"], e["blue"]["name"]][e["round"]].append(e["captures"])
    pairs: Dict[str, Dict[str, Any]] = defaultdict(dict)
    unlike, free = 0.0, 0
    for (red, blue), by_round in sorted(found.items()):
        first, last, line = min(by_round), max(by_round), []
        for r in range(first, last + 1, max(1, (last - first) // POINTS)):
            s = _of_rounds([c for q in range(r - WINDOW + 1, r + 1) for c in by_round.get(q, ())])
            if s and s[2] >= ENOUGH and r in hours:
                line.append([hours[r], round(s[0], 3), s[2], round(s[1], 3)])
        stretches = [s for start in range(first, last + 1, WINDOW) if (s := _of_rounds([c for q in range(start, start + WINDOW) for c in by_round.get(q, ())])) and s[2] >= ENOUGH and s[1]]
        if not line:
            continue
        sure = [(1.96 / margin) ** 2 for _, margin, _ in stretches]
        middle = sum(w * s[0] for w, s in zip(sure, stretches)) / sum(sure) if sure else 0.0
        apart = sum(w * (s[0] - middle) ** 2 for w, s in zip(sure, stretches))
        unlike, free = unlike + apart, free + max(0, len(stretches) - 1)
        pairs[red][blue] = {"line": line, "moved": _beyond_luck(apart, len(stretches) - 1)}
    return {"pairs": pairs, "moved": _beyond_luck(unlike, free), "stretches": free > 0, "window": WINDOW}


ENOUGH_EACH = 8  # matches of two commanders for their share to count


def _evenly(met: Dict[Any, List[Tuple[int, int, int]]], mine: Sequence[str], theirs: Sequence[str], version: str, last: int) -> Optional[List[float]]:
    """Return what share of the rounds some win against others of one version, how unsure that is, and how many matches it is from, up to a round of training.

    Everyone counts the same, however often they met: the league has them play the
    hard ones more often, so a plain average would make old copies look strong.
    """
    cells = []
    for me in mine:
        for you in theirs:
            pairs = [c for r, *c in met.get((me, you, version), ()) if last - LATELY < r <= last]
            if len(pairs) < ENOUGH_EACH or not (share := _of_rounds(pairs)):
                return None
            cells.append(share)
    return [round(float(np.mean([c[0] for c in cells])), 4), round(sum(c[1] ** 2 for c in cells) ** 0.5 / len(cells), 4), sum(c[2] for c in cells)]


def _then_and_now(matches: List[Dict[str, Any]], hours: Dict[int, float], sides: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Return how today's commanders do against the other side as it was at some time and as it is now. What they do worse now is what the others have learned."""
    met: Dict[Any, List[Tuple[int, int, int]]] = defaultdict(list)
    age = {"now": None}
    for e in matches:
        for i, (side, other) in enumerate((("red", "blue"), ("blue", "red"))):
            me, you = e[side], e[other]
            if not me.get("file") or "-" in me["name"] or not you.get("file"):
                continue
            name, _, copy = you["name"].partition("-")
            if copy.isdigit():
                made = Path(you["file"]).stem.rpartition("-")[2]
                age[copy] = hours.get(int(made), 0.0) if made.isdigit() else 0.0
            elif copy == "old":  # what this run began with. Those of runs before have longer names
                age[copy] = 0.0
            elif copy:
                continue
            met[me["name"], name, copy or "now"].append((e["round"], e["captures"][i], e["captures"][1 - i]))
    then = sorted((v for v in age if v != "now"), key=lambda v: age[v])
    last = max(hours, default=0)
    if not then or not last:
        return {}
    out: Dict[str, Any] = {"window": LATELY, "first": age[then[0]], "sides": [], "versions": [[v, age[v]] for v in then] + [["now", None]]}
    for mine, theirs in (sides, sides[::-1]):
        lines = {v: [[hours[r], s[0], s[2], s[1]] for r in range(LATELY, last + 1, max(1, last // POINTS)) if r in hours and (s := _evenly(met, mine, theirs, v, r))] for v in (then[0], "now")}
        rows = {n: {v: _evenly(met, some, theirs, v, last) for v in age} for n, some in [("all", mine), *((n, [n]) for n in mine)]}
        out["sides"].append({"then": lines[then[0]], "now": lines["now"], "rows": rows})
    return out if any(s["now"] for s in out["sides"]) else {}


# ---------- The agent that robots share ----------
# By name, where a match says which teams had it. Before there was one for everything, there was one for fights and one for looking.
AGENTS = {"reflex": "reflexes", "duel": "duels", "fighter": "fighters"}
LATELY = 20  # rounds of training that count for how an agent does now
_TENDENCIES: Dict[Any, Any] = {}  # they take a second, so only when the agent has learned something


def _share(pairs: Sequence[Sequence[int]]) -> Optional[List[float]]:
    """Return the first one's share of the points, how unsure that is, and how many matches it is from."""
    shares = [a / (a + b) for a, b in pairs if a + b]
    if not shares:
        return None
    return [round(float(np.mean(shares)), 4), round(1.96 * float(np.std(shares)) / len(shares) ** 0.5, 4), len(shares)]


def _tendencies(folder: Path, file: Path) -> Optional[Dict[str, Any]]:
    """Return what the agent would do in certain situations, now and before it learned anything."""
    moments = folder / situations.FILE
    if not moments.exists() or not file.exists():
        return None
    key = (str(file), moments.stat().st_mtime)
    if key not in _TENDENCIES:
        from game.reflexes import blank, load

        scenes = situations.moments(moments)
        now, first = (situations.tendencies(w, scenes) for w in (load(file), blank()))
        _TENDENCIES.clear()
        _TENDENCIES[key] = {sort: {name: {what: [share, first[sort][name][what][0], n] for what, (share, n) in row.items()} for name, row in rows.items()} for sort, rows in now.items()}
    return _TENDENCIES[key]


def _agent(folder: Path, name: str, matches: List[Dict[str, Any]], hours: Dict[int, float], since: int = 0) -> Optional[Dict[str, Any]]:
    """Return how teams with an agent do against teams without it, and what it chooses."""
    side, steps = AGENTS[name], list(journal.read(folder / f"{name}.jsonl"))
    if not steps:
        return None
    first, last = steps[0]["round"], steps[-1]["round"]
    alone: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    rush: Dict[str, List[List[int]]] = {"with": [], "without": []}
    for e in matches:
        if not first <= e["round"] <= last or e.get("drill"):
            continue
        has = e.get(side, ("", ""))
        if any(has) and not all(has):
            alone[e["round"]].append(e)
        elif e["round"] >= max(since, last - 2 * LATELY + 1):  # nobody or everyone has it: does that make rushing pay?
            for i, (me, you) in enumerate((("red", "blue"), ("blue", "red"))):
                if e[me]["name"] in ("Comet", RUSHER) and e[you].get("file"):
                    rush["with" if all(has) else "without"].append([e["captures"][i], e["captures"][1 - i]])

    def ours(some: Iterable[Dict[str, Any]], what: str) -> List[List[int]]:
        return [e[what] if e[side][0] else e[what][::-1] for e in some]

    def line(what: str) -> List[List[float]]:
        out = []
        for r in range(min(first + 2, last), last + 1, max(1, (last - first) // POINTS)):
            found = _share(ours((e for q in range(max(first, r - WINDOW + 1), r + 1) for e in alone[q]), what))
            if found and r in hours:
                out.append([hours[r], found[0], found[2]])
        return out

    now = max(first, last - LATELY + 1, since)
    late = [e for r in range(now, last + 1) for e in alone[r]]
    picks: Dict[str, List[List[float]]] = defaultdict(list)
    for s in steps:
        looks = {"as usual" if what == "usual" and "moves" in s else what: share for what, share in s.get("looks", {}).items()}  # moves have a usual, too
        for what, share in {**s.get("moves", {}), **looks, **{k: s[k] for k in ("others", "held") if k in s}, **({"walk": s["paces"]["walk"]} if "paces" in s else {})}.items():
            picks[what].append([s["hours"], share])
    file = folder / "weights" / f"{name}-{steps[-1]['update']:04d}.npz"
    return {
        "updates": steps[-1]["update"], "choices": sum(s.get("choices", 0) for s in steps), "began": steps[0]["hours"], "ended": steps[-1]["hours"],
        "active": last >= max(hours, default=last) - 3, "won": line("captures"), "out": line("tags"), "lately": max(1, last - now + 1),
        "now": {"won": _share(ours(late, "captures")), "out": _share(ours(late, "tags"))},
        "arenas": {a: _share(ours((e for e in late if e["arena"] == a), "captures")) for a in sorted({e["arena"] for e in late})},
        "rush": {k: _share(v) for k, v in rush.items()}, "picks": picks, "situations": _tendencies(folder, file) if name == "reflex" else None,
    }


def collect(folder: Path, recent: int = RECENT, since: int = 0) -> Dict[str, Any]:
    """Return the numbers for the page. If the rules changed, only what was played ``since`` that round says how everyone does now."""
    played = list(journal.read(folder / "matches.jsonl"))
    towns = any(e["arena"] in KINDS["assault"].arenas for e in played[:1])
    matches = journal.sided(journal.whole(played)) if towns else journal.whole(played)
    updates = list(journal.read(folder / "updates.jsonl"))
    late = [e for e in matches[-recent:] if e["round"] >= since] or matches[-recent:]
    hours = {u["round"]: u["hours"] for u in updates}
    school = [e["round"] for e in matches if e.get("stage") == "school"]
    names = {e[side]["name"] for e in late for side in ("red", "blue")}
    rounds = len(names & set(POINT_PERSONALITIES)) > len(names & set(PERSONALITIES))
    people, likes = (POINT_PERSONALITIES, ROUND_STYLES) if rounds else (PERSONALITIES, STYLES)
    scripted = {n: p.about for n, p in people.items()}
    if towns:  # everyone does one of two things, and those with a script are listed for each
        scripted, likes = {f"{n} {does}": ABOUT[n][i] for i, does in enumerate(journal.DOES.values()) for n in POINT_PERSONALITIES}, ASSAULT_STYLES
    ratings = _rated([e for e in matches if e["round"] >= since] or matches, recent, scripted)
    scores = table(journal.results(late))
    habits: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    for e in late:
        for i, side in enumerate(("red", "blue")):
            habits[e[side]["name"]].append(e["habits"][i])
    arms: Dict[str, Counter] = defaultdict(Counter)
    duels: Counter = Counter()
    for e in late:
        duels.update(e.get("duels", {}))
        for side, has in zip(("red", "blue"), e.get("arms", ())):
            arms[e[side]["name"]].update(has)
    arenas: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for e in late:
        score = journal.score_of(e)
        for side, other, mine in (("red", "blue", score), ("blue", "red", 1 - score)):
            if e[side].get("file") and not e[other].get("file"):
                arenas[e[side]["name"]][e["arena"]].append(mine)
    kinds = {n: "scripted" if n in scripted else "learner" if n in likes else "past" for n in ratings}
    # Of the many older copies some seem strong after a few lucky matches, so what counts is how strong they are at least
    ranked = sorted(ratings, key=lambda n: -(ratings[n].rating - (ratings[n].unsure if kinds[n] == "past" else 0.0)))
    lines: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for u in updates:
        lines[u["learner"]].append({k: u.get(k) for k in ("hours", "update", "scripted", "last_copy", "reward", "style", "openness", "change", "explained", "new_orders", "habits")})
    return {
        "name": folder.name, "made": time.time(), "kind": "assault" if towns else "rounds" if rounds else "classic", "scripted": scripted,
        "played": (folder / "updates.jsonl").stat().st_mtime if updates else time.time(), "school": hours.get(max(school) + 1) if school else None,
        "won": _won(matches, hours), "speed": _speed(played, hours), "matches": len(played), "recent": len(late),
        "rounds": max((u["round"] for u in updates), default=0), "hours": max((u["hours"] for u in updates), default=0.0),
        "decisions": sum(sum(e["decisions"]) for e in played),
        "ratings": [{"name": n, "kind": kinds[n], "rating": ratings[n].rating, "unsure": ratings[n].unsure, "matches": ratings[n].matches} for n in ranked],
        "scores": {a: {b: [round(s, 3), n] for b, (s, n) in row.items()} for a, row in scores.items()},
        "habits": {n: {h: round(float(np.mean([x.get(h, 0.0) for x in rows])), 3) for h in HABITS} for n, rows in habits.items()},
        "arms": {n: {b: round(has[b] / sum(has.values()), 3) for b in BLASTERS} for n, has in arms.items() if has},
        "duels": {a: {b: [round(duels[f"{a}>{b}"] / n, 3), n] for b in BLASTERS if a != b and (n := duels[f"{a}>{b}"] + duels[f"{b}>{a}"])} for a in BLASTERS} if duels else {},
        "reach": _by_reach(late), "gadgets": _gadgets(matches, late, hours),
        "arenas": {n: {a: [round(float(np.mean(v)), 3), len(v)] for a, v in row.items()} for n, row in arenas.items()},
        "agents": {name: agent for name in AGENTS if (agent := _agent(folder, name, matches, hours, since))},
        "sides": {what: [s.name for s in likes.values() if s.side == team] for team, what in enumerate(("Attackers", "Defenders"))} if towns else {},
        "balance": _balance(matches, hours, since) if towns else {}, "meetings": _meetings(matches, hours) if towns else {},
        "then": _then_and_now(matches, hours, [[s.name for s in likes.values() if s.side == team] for team in (0, 1)]) if towns else {}, "turns": _turns(updates, [[s.name for s in likes.values() if s.side == team] for team in (0, 1)]) if towns else [], "lines": lines, "styles": {s.name: s.about for s in likes.values()},
        "captures": round(float(np.mean([sum(e["captures"]) for e in late])), 2) if late else 0,
    }


def _put(file: Path, text: str) -> None:
    """Write a file in one go, as somebody may be reading it."""
    partial = file.with_name(file.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(file)


def write(folder: Path, out: Path, recent: int = RECENT, live: Optional[Dict[str, Any]] = None, marks: Sequence[Tuple[Any, str]] = (), since: int = 0) -> Path:
    """Make the page. If it is ``live``, its numbers also go into a file beside it, with what else is known."""
    page = (Path(__file__).with_name("report.html")).read_text(encoding="utf-8")
    numbers = collect(folder, recent, since)
    if live is not None:
        numbers["live"] = {**live, "file": out.with_suffix(".json").name}
    numbers["marks"] = [[float(hours), text] for hours, text in marks]
    data = json.dumps(numbers, separators=(",", ":"))
    out.parent.mkdir(parents=True, exist_ok=True)
    if live is not None:
        _put(out.with_suffix(".json"), data)
    _put(out, page.replace("/*DATA*/null", data.replace("</", "<\\/")))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="its name, or its folder")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recent", type=int, default=RECENT, help="matches that count for ratings")
    parser.add_argument("--every", type=float, help="make it again after so many seconds, for as long as this runs")
    parser.add_argument("--before", help="a command to run each time first, for example to fetch the run from another computer")
    parser.add_argument("--ends", help="when the run should be over, for the page to show, as in 2026-05-31T18:30")
    parser.add_argument("--mark", nargs=2, action="append", default=[], metavar=("HOURS", "TEXT"), help="something that changed during the run, for the page to show")
    parser.add_argument("--since", type=int, default=0, metavar="ROUND", help="only what was played from this round of training on says how everyone does now, as the rules were others before")
    args = parser.parse_args()
    folder = Path(args.run) if Path(args.run).is_dir() else journal.RUNS / args.run
    out = args.out or folder / "report.html"
    live = {"every": args.every, "ends": datetime.fromisoformat(args.ends).timestamp() if args.ends else None} if args.every else None
    while True:
        if args.before:
            subprocess.run(args.before, shell=True, timeout=300)
        try:
            print(write(folder, out, args.recent, live, args.mark, args.since), flush=True)
        except Exception as error:
            if not args.every:
                raise
            print(f"Not this time: {error!r}", flush=True)  # it may work in a minute
        if not args.every:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
