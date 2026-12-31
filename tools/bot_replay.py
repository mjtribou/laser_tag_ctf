#!/usr/bin/env python3
"""Play out a bot match or scenario and add it to the replay page.

    python tools/bot_replay.py                                  # 60 s match on the default map
    python tools/bot_replay.py --map skyline --seconds 120 --seed 3
    python tools/bot_replay.py --scenario escort_home           # from configs/scenarios/
    python tools/bot_replay.py --red Hammer --blue Spider       # commanders; see game/commander/scripted.py
    python tools/bot_replay.py --all                            # every arena and scenario

Replays are kept in replays/. Open replays/index.html in any browser, or add
--open, and pick one from the list. The same options always give the same
match, so a fix can be compared before and after. A scenario file lists the
players, and optionally the flag:

    "players": [{"name": "R1", "team": "red", "x": -20, "y": 0, "yaw": 0, "still": false}]
    "flag": {"x": 5, "y": 0}   or   {"carrier": "R1"}

"still" players stand in place, and nobody respawns unless "respawn" is true.
Bots choose for themselves unless there are "commanders": {"red": "Hammer"}.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import time
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.commander.assault import ABOUT, AssaultCommander
from game.constants import TEAM_BLUE, TEAM_RED

TICK_HZ = 60
FRAME_TICKS = 4  # record 15 frames per second
TEAMS = {"red": TEAM_RED, "blue": TEAM_BLUE}
FORMAT = 3  # raise this and the page's when replays change in a way that older pages cannot show
SUMMARY = "//replay "
STAND_HEIGHT = 0.95  # from the floor to a player's centre


def _height_map(mapdata) -> Dict[str, Any]:
    """Return the top of the highest block in every cell, for drawing the map."""
    cube = float(mapdata.cube_size or 1.0)
    cells: Dict[Any, float] = {}
    for block in mapdata.blocks:
        (x, y, z), (w, d, h) = block.pos, block.size
        for i in range(round((x - w / 2) / cube), round((x + w / 2) / cube)):
            for j in range(round((y - d / 2) / cube), round((y + d / 2) / cube)):
                cells[i, j] = max(cells.get((i, j), -1e9), z + h / 2)
    x0, y0 = min(i for i, _ in cells), min(j for _, j in cells)
    x1, y1 = max(i for i, _ in cells), max(j for _, j in cells)
    rows = [[round(cells[i, j], 2) if (i, j) in cells else None for i in range(x0, x1 + 1)] for j in range(y0, y1 + 1)]
    return {"x": x0 * cube, "y": y0 * cube, "cube": cube, "rows": rows}


def _height_at(heights: Dict[str, Any], x: float, y: float) -> float:
    j = int((y - heights["y"]) // heights["cube"])
    i = int((x - heights["x"]) // heights["cube"])
    rows = heights["rows"]
    if not (0 <= j < len(rows) and 0 <= i < len(rows[0])) or rows[j][i] is None:
        raise ValueError(f"there is no floor at ({x}, {y})")
    return rows[j][i]


def _set_up(server, scenario: Dict[str, Any], heights: Dict[str, Any]) -> None:
    pids = {}
    for spec in scenario["players"]:
        pid = pids[spec["name"]] = server.add_player(spec["name"], is_bot=True, team=TEAMS[spec["team"]])
        player = server.gs.players[pid]
        x, y = float(spec["x"]), float(spec["y"])
        z = _height_at(heights, x, y) + STAND_HEIGHT
        server.move_player(pid, x, y, z)
        # Face the enemy base unless told otherwise.
        yaw = float(spec.get("yaw", -90.0 if spec["team"] == "red" else 90.0))
        player.yaw_rad = math.radians(yaw)
        server.inputs[pid] = {"yaw": yaw}
        if spec.get("still"):
            server.bot_brains.pop(pid)
    flag_spec = scenario.get("flag")
    if flag_spec:
        team, flag = next(iter(server.gs.flags.items()))
        if "carrier" in flag_spec:
            player = server.gs.players[pids[flag_spec["carrier"]]]
            flag.carried_by, player.carrying_flag = player.pid, team
            flag.x, flag.y, flag.z = player.x, player.y, player.z
            flag.at_base = False
        else:
            x, y = float(flag_spec["x"]), float(flag_spec["y"])
            server._drop_flag(team, x, y, _height_at(heights, x, y))


def _about(commander, team: int) -> str:
    if isinstance(commander, AssaultCommander):
        return ABOUT[commander.name][team == TEAM_BLUE]
    return getattr(getattr(commander, "personality", None), "about", "") or getattr(commander, "about", "")


class Recorder:
    def __init__(self, server, start: float) -> None:
        self.server, self.start = server, start
        self.players: Dict[int, Dict[str, Any]] = {}
        self.flags: List[List[Any]] = [[] for _ in server.gs.flags]  # frame by frame, for each flag
        self.shots: List[Any] = []
        self.effects: List[Any] = []
        # [thrower, team, first frame, places frame by frame, when it went off, and where]; no time if it never did
        self.gadgets: Dict[Tuple[str, int], List[Any]] = {}
        self.grenades: Dict[int, List[Any]] = {}
        self.commanders: Dict[int, Dict[str, Any]] = {}
        self.events: List[Any] = []
        self.counts: Counter = Counter()
        self.frames = 0
        self._last_shot = start - 1.0
        self._carrier = {t: f.carried_by for t, f in server.gs.flags.items()}
        # In modes with rounds: every phase as [when, round, phase, red's rounds, blue's rounds], and who was on the
        # capture point as [when, team, which point], or [when, None, None] for nobody.
        self.rounds: List[Any] = []
        self.capturing: List[Any] = []
        self._minds: Dict[int, Any] = {}  # by team, to find out why it gives its orders
        if server.mapdata.capture_points:
            server.commander_desk.watchers.append(self.decided)

    def decided(self, s, commander, orders) -> None:
        """Note what a commander ordered, what had happened, and which of that made the difference."""
        from game.commander.orders import Job
        from game.commander.situation import FlagState
        from training.insight import Insight, choice_of, manner, words

        ground, team = s.ground, s.team
        d = self._minds.setdefault(team, Insight()).follow(s, commander, orders, {pid: p.name for pid, p in self.server.gs.players.items()})
        told, seats = {}, Counter()
        for m in s.bots:
            o = orders.get(m.pid)
            if o is None or not m.alive:
                continue
            to = None
            if o.job is Job.GO:
                turn = seats[choice_of(o)]
                seats[choice_of(o)] += 1
                to = [round(float(v), 1) for v in ground.stand(team, o, turn)[:2]]
            end = ground.end_of(o.place)
            told[m.pid] = [o.job.name.lower(), None if end is None else int(end), words(o, s.flag is FlagState.OURS), manner(o, s.now), to,
                           [round(float(v), 1) for v in ground.look_out(team, o, 0)[:2]] if o.job is Job.GO and o.watch >= 0 else None]
        known = [[e.pid, *(round(float(v), 1) for v in ground.seen_by(team, *e.spot)[:2]), round(e.seen_ago, 1)] for e in s.known_enemies(12.0)]
        self.commanders.setdefault(team, self._introduce(commander, team))["decisions"].append({
            "f": self.frames, "fresh": d.fresh, "why": list(self.server.commander_desk.why[team]), "orders": told, "changed": list(d.changed), "known": known,
            "facts": [[f.group, f.text, round(f.weight, 2)] for f in d.facts],
            **({"value": round(d.value, 2)} if d.value is not None and told else {}), **({"weights": d.weights} if d.weights else {}),
        })

    @staticmethod
    def _introduce(commander, team: int) -> Dict[str, Any]:
        layout = getattr(commander, "layout", None)
        return {"name": commander.name, "about": _about(commander, team), "plans": [], "version": layout.version if layout else 0, "decisions": []}

    def after_tick(self, t: float) -> None:
        """Collect everything that happens between frames."""
        when = round(t - self.start, 2)
        new = [b for b in self.server.recent_beams if b["t"] > self._last_shot]
        for b in new:
            self.shots.append([when, b["team"], *(round(b[k], 1) for k in ("sx", "sy", "ex", "ey")), int(b.get("hit", True))])
        if new:
            self._last_shot = max(b["t"] for b in new)
        for e in self.server.take_effects():
            self.effects.append([when, e["kind"], round(e["x"], 1), round(e["y"], 1)])
        self._follow_grenades(when)
        self._follow_gadgets(when)
        self._follow_rounds(when)
        for team, flag in self.server.gs.flags.items():
            before, now_ = self._carrier.get(team), flag.carried_by
            if before == now_:
                continue
            if now_ is not None:
                self._event(when, "pickup", now_)
            elif not (flag.at_base and self.rounds):  # it is only put back for the next round
                self._event(when, "capture" if flag.at_base else "drop", before)
            self._carrier[team] = now_

    def _follow_grenades(self, when: float) -> None:
        for _, gid, x, y, _ in self.server.explosions():
            if gid in self.grenades and self.grenades[gid][4] is None:
                self.grenades[gid][4:] = [when, [round(x, 1), round(y, 1)]]
        for g in self.server.thrown():
            if g.gid not in self.grenades:
                self.grenades[g.gid] = [g.owner, g.team, self.frames, [], None, None]
                self.counts["grenade"] += 1

    def _follow_gadgets(self, when: float) -> None:
        """Note which clouds and sensors there are, from when, and until when at last."""
        field = self.server.field
        for kind, things in (("smoke", [(c.cid, None, c.at, c.radius) for c in field.clouds]), ("sensor", [(s.sid, s.team, s.at, s.reach) for s in field.sensors])):
            for number, team, at, reach in things:
                if (kind, number) not in self.gadgets:
                    self.gadgets[kind, number] = [kind, team, round(at[0], 1), round(at[1], 1), reach, when, when]
                    self.counts[kind] += 1
                self.gadgets[kind, number][6] = when

    def _follow_rounds(self, when: float) -> None:
        mode = self.server.game_mode
        state = mode.snapshot(time.time())
        if not state:
            return
        score = [self.server.team_captures[t] for t in (TEAM_RED, TEAM_BLUE)]
        if not self.rounds or self.rounds[-1][1:3] != [state["round"], state["phase"]]:
            self.rounds.append([when, state["round"], state["phase"], *score])
            if state["phase"] in ("over", "complete"):
                team, why = mode.result["team"], mode.result["why"]
                if why == "capture":
                    self._event(when, "capture", mode.holder)
                self.counts["rounds"] += 1
                self.events.append([when, "round", None, None, team, why])
        now_ = [state["capture"]["team"], state["capture"]["point"]] if state["capture"] else [None, None]
        if now_ != (self.capturing[-1][1:] if self.capturing else [None, None]):
            self.capturing.append([when, *now_])

    def tagged(self, t: float, victim: int, attacker: Optional[int], cause: str = "") -> None:
        self._event(round(t - self.start, 2), "fall" if attacker is None else "tag", attacker, victim)
        if cause == "grenade" and attacker is not None:
            self.events[-1] += [None, cause]

    def _event(self, when: float, kind: str, who: Optional[int], other: Optional[int] = None) -> None:
        self.counts[kind] += 1
        self.events.append([when, kind, who, other])

    def frame(self) -> None:
        for pid, p in self.server.gs.players.items():
            track = self.players.setdefault(
                pid, {"name": p.name, "team": p.team, "from": self.frames, "pos": [], "plans": [], "arms": [], "skill": self._skill(pid)}
            )
            if not track["arms"] or track["arms"][-1][1] != p.blaster:
                track["arms"].append([self.frames, p.blaster])
            track["pos"].append([round(p.x, 2), round(p.y, 2), round(p.z, 1), round(p.yaw_rad, 2), int(p.alive)])
            brain = self.server.bot_brains.get(pid)
            if brain is not None and p.alive and getattr(brain, "last_decision", None) is not None:
                self._plan(track["plans"], brain)
        for flag, track in zip(self.server.gs.flags.values(), self.flags):
            away = max(0.0, flag.away_until - time.time())
            track.append([round(flag.x, 2), round(flag.y, 2), flag.carried_by, *([round(away, 1)] if away else [])])
        for g in self.server.thrown():
            self.grenades[g.gid][3].append([round(g.spot[0], 1), round(g.spot[1], 1)])
        for team, commander in self.server.commander_desk.commanders.items():
            if commander is not None:
                told = self.commanders.setdefault(team, self._introduce(commander, team))
                if not told["plans"] or told["plans"][-1][1] != commander.plan:
                    told["plans"].append([self.frames, commander.plan])
        self.frames += 1

    def _skill(self, pid: int) -> Optional[Dict[str, float]]:
        brain = self.server.bot_brains.get(pid)
        return {"wits": brain.skill.wits, "aim": brain.skill.aim, "eyes": brain.skill.eyes} if brain is not None else None

    def _plan(self, plans: List[Any], brain) -> None:
        d = brain.last_decision
        plan = {
            "job": d.name,
            "score": round(d.score),
            "target": [round(d.target[0], 1), round(d.target[1], 1)],
            "path": [[round(x, 1), round(y, 1)] for x, y in brain.mover.path],
            "options": [[name, round(score)] for name, score in brain.last_candidates],
            "role": brain._squad_role.name if brain._squad_role else "",
            "state": brain._micro_state,
            "order": brain._ground.tell(brain.order) if brain.order is not None else "",
            "sees": sorted(p.pid for p in brain.last_visible),
        }
        if not plans or plans[-1][1] != plan:
            plans.append([self.frames, plan])


def record(
    map_name: str = "reactor",
    seconds: float = 60.0,
    seed: int = 1,
    scenario: Optional[Dict[str, Any]] = None,
    per_team: int = 5,
    title: str = "",
    red: Any = "random",
    blue: Any = "random",
    setup: Any = None,
) -> Dict[str, Any]:
    """Simulate faster than real time and return the replay data.

    ``red`` and ``blue`` are commanders, by name or as objects. A ``setup`` from
    training.match replays that very match, and replaces the other choices.
    """
    from training.match import Match, Setup

    if scenario:
        map_name, seconds = scenario.get("map", map_name), scenario.get("seconds", seconds)
    if setup is None:
        setup = Setup(map_name, red, blue, seed, seconds, per_team, to_win=10**6)
    map_name, seed = setup.arena, setup.seed

    def prepare(cfg: Dict[str, Any]) -> None:
        if not scenario:
            return
        cfg["server"]["bot"].update(
            fill=False,
            commanders=scenario.get("commanders", {}),
            skill=scenario.get("skill", {}),  # the same every time, unless it says otherwise
        )
        if not scenario.get("respawn", False):
            cfg["server"]["respawn_seconds"] = 10**6

    match = Match(setup, prepare, headless=False)
    server, cfg = match.server, match.server.cfg
    with match.world():
        heights = _height_map(server.mapdata)
        if scenario:
            _set_up(server, scenario, heights)
        recorder = Recorder(server, match.clock)
        handle_death = server._handle_player_death

        def on_death(victim_pid, attacker=None, *args, **kwargs):
            handle_death(victim_pid, attacker, *args, **kwargs)
            recorder.tagged(match.clock, victim_pid, attacker, kwargs.get("cause", ""))

        server._handle_player_death = on_death
        tick = 0
        while not match.over:
            moment = match.clock
            match.tick()
            recorder.after_tick(moment)
            if tick % FRAME_TICKS == 0:
                recorder.frame()
            tick += 1

    m = server.mapdata
    return {
        "format": FORMAT,
        "kind": "scenario" if scenario else "match",
        "title": title or (scenario or {}).get("name") or _title(map_name, seed, recorder.commanders),
        "commanders": recorder.commanders,
        "about": (scenario or {}).get("about", ""),
        "fps": TICK_HZ / FRAME_TICKS,
        "fov": cfg["server"]["bot"]["fov_deg"][0],
        "frames": recorder.frames,
        "map": {**heights, "bases": [m.red_base[:2], m.blue_base[:2]],
                "points": [p[:2] for p in m.capture_points],
                "pads": [pad.pos[:2] for pad in m.pads], "portals": [[p.a[:2], p.b[:2]] for p in m.portals]},
        "nav": [[round(v, 1) for v in n.pos[:2]] for n in (m.nav_nodes or ())],
        "players": recorder.players,
        "flags": recorder.flags,
        "shots": recorder.shots,
        "effects": recorder.effects,
        "grenades": list(recorder.grenades.values()),
        "gadgets": list(recorder.gadgets.values()),
        "blast": cfg["gameplay"]["grenade_radius"],
        "events": recorder.events,
        "rounds": recorder.rounds,
        "capturing": recorder.capturing,
        "counts": dict(recorder.counts),
        "errors": [line for line in match.log.getvalue().splitlines() if "error" in line.lower()][:20],
    }


def _title(map_name: str, seed: int, commanders: Dict[int, Dict[str, Any]]) -> str:
    who = [commanders[t]["name"] if t in commanders else "nobody" for t in (TEAM_RED, TEAM_BLUE)]
    return f"{map_name}: {who[0]} v {who[1]}" if commanders else f"{map_name}, seed {seed}"


def load_scenario(name: str) -> Dict[str, Any]:
    path = Path(name) if name.endswith(".json") else ROOT / "configs" / "scenarios" / f"{name}.json"
    return {"name": path.stem, **json.loads(path.read_text())}


# ---------- The replay page ----------
def _summary(replay: Dict[str, Any], name: str, made: float, code: str) -> Dict[str, Any]:
    """Return what the page's list shows about a replay."""
    teams = {pid: p["team"] for pid, p in ((int(k), p) for k, p in replay["players"].items())}
    captures = [0, 0]
    for _, kind, who, *_ in replay["events"]:
        if kind == "capture" and who in teams:
            captures[teams[who]] += 1
    if replay.get("rounds"):
        captures = replay["rounds"][-1][3:5]
    return {
        "name": name,
        "title": replay["title"],
        # Old replays do not say. Only scenarios had a description.
        "kind": replay.get("kind") or ("scenario" if replay.get("about") else "match"),
        "seconds": replay["frames"] / replay["fps"],
        "captures": captures,
        "made": time.strftime("%Y-%m-%d %H:%M", time.localtime(made)),
        "stamp": round(made),
        "code": code,
        "version": max((c.get("version", 0) for c in replay.get("commanders", {}).values()), default=0),  # of learned commanders
    }


def _write(path: Path, text: str) -> None:
    """Replace a file in one go, so that a browser never gets half of it."""
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def _file_name(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name)


def save(replay: Dict[str, Any], folder: Path, name: str, made: Optional[float] = None, code: str = "") -> Path:
    """Write a replay's data. Call ``refresh`` afterwards to list it."""
    folder.mkdir(parents=True, exist_ok=True)
    name = _file_name(name)
    made = time.time() if made is None else made
    path = folder / f"{name}.js"
    # The list is put together from these first lines, without reading the rest.
    head = SUMMARY + json.dumps(_summary(replay, name, made, code))
    _write(path, f"{head}\nloadReplay({json.dumps(name)},{json.dumps(replay, separators=(',', ':'))});\n")
    return path


def _import_old_pages(folder: Path) -> None:
    """Move replays out of the single pages this tool used to write."""
    for page in folder.glob("*.html"):
        text = page.read_text(encoding="utf-8")
        start = text.find("const R = {")
        if page.name == "index.html" or start < 0:
            continue
        if not (folder / f"{page.stem}.js").exists():
            replay, _ = json.JSONDecoder().raw_decode(text, start + len("const R = "))
            save(replay, folder, page.stem, page.stat().st_mtime)
        page.unlink()


def refresh(folder: Path) -> List[Dict[str, Any]]:
    """Bring the page and its list up to date with the replays in a folder."""
    folder.mkdir(parents=True, exist_ok=True)
    _import_old_pages(folder)
    entries = []
    for path in folder.glob("*.js"):
        with path.open(encoding="utf-8") as file:
            first = file.readline()
        if first.startswith(SUMMARY):
            entries.append(json.loads(first[len(SUMMARY):]))
    entries.sort(key=lambda e: (e["kind"], e["name"]))
    _write(folder / "list.js", f"listReplays({json.dumps(entries)});\n")
    _write(folder / "index.html", Path(__file__).with_suffix(".html").read_text(encoding="utf-8"))
    return entries


def _code_version() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _make(job: Dict[str, Any]) -> str:
    """Record and save one replay. Returns a line about it."""
    replay = record(**job["record"])
    path = save(replay, job["folder"], job["name"], code=job["code"])
    counts = replay["counts"]
    line = f"{path.stem}: " + ", ".join(f"{counts.get(k, 0)} {k}s" for k in ("tag", "fall", "pickup", "drop", "capture"))
    return "\n".join([line, *replay["errors"]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", default="reactor", help="map name from configs/maps")
    parser.add_argument("--scenario", help="scenario name from configs/scenarios, or a path to a .json file")
    parser.add_argument("--all", action="store_true", help="record every arena and scenario, a few at a time")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--per-team", type=int, default=5)
    parser.add_argument("--red", default="random", help="who commands red: a name, random or none")
    parser.add_argument("--blue", default="random", help="who commands blue")
    parser.add_argument("--name", help="what to call it, to keep it beside others made with the same options")
    parser.add_argument("--folder", type=Path, default=ROOT / "replays", help="where replays are kept (default: replays/)")
    parser.add_argument("--refresh", action="store_true", help="only bring the page and its list up to date")
    parser.add_argument("--open", action="store_true", help="open the replay in a browser")
    args = parser.parse_args()

    maps, scenarios = ([], [args.scenario]) if args.scenario else ([args.map], [])
    if args.all:
        maps, scenarios = (sorted(p.stem for p in (ROOT / "configs" / kind).glob("*.json")) for kind in ("maps", "scenarios"))
    options = {"seconds": args.seconds, "seed": args.seed, "per_team": args.per_team, "red": args.red, "blue": args.blue}
    jobs = [{"name": f"{m}_seed{args.seed}", "record": {"map_name": m, **options}} for m in maps]
    for scenario in map(load_scenario, scenarios):
        jobs.append({"name": scenario["name"], "record": {**options, "scenario": scenario}})
    if args.refresh:
        jobs = []
    if args.name and len(jobs) == 1:
        jobs[0]["name"] = args.name
        jobs[0]["record"]["title"] = args.name
    code = _code_version()
    jobs = [{**job, "folder": args.folder, "code": code} for job in jobs]
    if len(jobs) > 1:
        with multiprocessing.get_context("spawn").Pool(min(4, os.cpu_count() or 1)) as pool:
            for line in pool.imap(_make, jobs):
                print(line, flush=True)
    else:
        for job in jobs:
            print(_make(job))
    entries = refresh(args.folder)
    page = args.folder / "index.html"
    print(f"{page}: {len(entries)} replays")
    if args.open:
        webbrowser.open(page.resolve().as_uri() + (f"#replay={_file_name(jobs[0]['name'])}" if jobs else ""))


if __name__ == "__main__":
    main()
