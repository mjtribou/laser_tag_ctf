#!/usr/bin/env python3
"""Play out a bot match or scenario and save a top-down replay page.

    python tools/bot_replay.py                                  # 60 s match on the default map
    python tools/bot_replay.py --map skyline --seconds 120 --seed 3
    python tools/bot_replay.py --scenario escort_home           # from configs/scenarios/

Saves to replays/, one page per match or scenario, for any browser (add --open
to show it right away). The same options always
give the same match, so a fix can be compared before and after. A scenario file
lists the players, and optionally the flag:

    "players": [{"name": "R1", "team": "red", "x": -20, "y": 0, "yaw": 0, "still": false}]
    "flag": {"x": 5, "y": 0}   or   {"carrier": "R1"}

"still" players stand in place, and nobody respawns unless "respawn" is true.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import random
import sys
import time
import webbrowser
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.constants import TEAM_BLUE, TEAM_RED

TICK_HZ = 60
FRAME_TICKS = 4  # record 15 frames per second
TEAMS = {"red": TEAM_RED, "blue": TEAM_BLUE}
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
        server._char_np[pid].setPos(x, y, z)
        server._last_safe_pos[pid] = (x, y, z)
        player.x, player.y, player.z = x, y, z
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


class Recorder:
    def __init__(self, server, start: float) -> None:
        self.server, self.start = server, start
        self.players: Dict[int, Dict[str, Any]] = {}
        self.flags: List[Any] = []
        self.shots: List[Any] = []
        self.events: List[Any] = []
        self.counts: Counter = Counter()
        self.frames = 0
        self._last_shot = start - 1.0
        self._carrier = {t: f.carried_by for t, f in server.gs.flags.items()}
        self._kills = 0

    def after_tick(self, t: float) -> None:
        """Collect everything that happens between frames."""
        when = round(t - self.start, 2)
        new = [b for b in self.server.recent_beams if b["t"] > self._last_shot]
        for b in new:
            self.shots.append([when, b["team"], *(round(b[k], 1) for k in ("sx", "sy", "ex", "ey"))])
        if new:
            self._last_shot = max(b["t"] for b in new)
        for team, flag in self.server.gs.flags.items():
            before, now_ = self._carrier.get(team), flag.carried_by
            if before == now_:
                continue
            if now_ is not None:
                self._event(when, "pickup", now_)
            else:
                self._event(when, "capture" if flag.at_base else "drop", before)
            self._carrier[team] = now_

    def tagged(self, t: float, victim: int, attacker: Optional[int]) -> None:
        self._event(round(t - self.start, 2), "tag", attacker, victim)

    def _event(self, when: float, kind: str, who: Optional[int], other: Optional[int] = None) -> None:
        self.counts[kind] += 1
        self.events.append([when, kind, who, other])

    def frame(self) -> None:
        for pid, p in self.server.gs.players.items():
            track = self.players.setdefault(
                pid, {"name": p.name, "team": p.team, "from": self.frames, "pos": [], "plans": []}
            )
            track["pos"].append([round(p.x, 2), round(p.y, 2), round(p.z, 1), round(p.yaw_rad, 2), int(p.alive)])
            brain = self.server.bot_brains.get(pid)
            if brain is not None and p.alive and getattr(brain, "last_decision", None) is not None:
                self._plan(track["plans"], brain)
        flag = next(iter(self.server.gs.flags.values()))
        self.flags.append([round(flag.x, 2), round(flag.y, 2), flag.carried_by])
        self.frames += 1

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
            "sees": len(brain.last_visible),
        }
        if not plans or plans[-1][1] != plan:
            plans.append([self.frames, plan])


def record(
    map_name: str = "reactor",
    seconds: float = 60.0,
    seed: int = 1,
    scenario: Optional[Dict[str, Any]] = None,
    per_team: int = 5,
) -> Dict[str, Any]:
    """Simulate faster than real time and return the replay data."""
    from server import LaserTagServer

    cfg = json.loads((ROOT / "configs" / "defaults.json").read_text())
    if scenario:
        map_name, seconds = scenario.get("map", map_name), scenario.get("seconds", seconds)
    cfg["map"]["file"] = str(ROOT / "configs" / "maps" / f"{map_name}.json")
    cfg["server"]["captures_to_win"] = 10**6
    cfg["server"]["bot"].update(fill=scenario is None, per_team_target=per_team)
    if scenario and not scenario.get("respawn", False):
        cfg["server"]["respawn_seconds"] = 10**6

    clock = start = 1_000_000.0
    real_time, random_state = time.time, random.getstate()
    log = io.StringIO()
    try:
        time.time = lambda: clock
        random.seed(seed)
        with contextlib.redirect_stdout(log):
            server = LaserTagServer(cfg)
            heights = _height_map(server.mapdata)
            if scenario:
                _set_up(server, scenario, heights)
            recorder = Recorder(server, start)
            handle_death = server._handle_player_death

            def on_death(victim_pid, attacker=None, *args, **kwargs):
                handle_death(victim_pid, attacker, *args, **kwargs)
                recorder.tagged(clock, victim_pid, attacker)

            server._handle_player_death = on_death
            for tick in range(int(seconds * TICK_HZ)):
                server.tick(clock, 1.0 / TICK_HZ)
                recorder.after_tick(clock)
                if tick % FRAME_TICKS == 0:
                    recorder.frame()
                clock += 1.0 / TICK_HZ
    finally:
        time.time = real_time
        random.setstate(random_state)

    m = server.mapdata
    return {
        "title": (scenario or {}).get("name") or f"{map_name}, seed {seed}",
        "about": (scenario or {}).get("about", ""),
        "fps": TICK_HZ / FRAME_TICKS,
        "frames": recorder.frames,
        "map": {**heights, "bases": [m.red_base[:2], m.blue_base[:2]],
                "pads": [pad.pos[:2] for pad in m.pads], "portals": [[p.a[:2], p.b[:2]] for p in m.portals]},
        "nav": [[round(v, 1) for v in n.pos[:2]] for n in (m.nav_nodes or ())],
        "players": recorder.players,
        "flag": recorder.flags,
        "shots": recorder.shots,
        "events": recorder.events,
        "counts": dict(recorder.counts),
        "errors": [line for line in log.getvalue().splitlines() if "error" in line.lower()][:20],
    }


def load_scenario(name: str) -> Dict[str, Any]:
    path = Path(name) if name.endswith(".json") else ROOT / "configs" / "scenarios" / f"{name}.json"
    return {"name": path.stem, **json.loads(path.read_text())}


def write_page(replay: Dict[str, Any], path: Path) -> None:
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(replay, separators=(",", ":")).replace("</", "<\\/")
    path.write_text(page.replace("/*REPLAY*/null", data), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", default="reactor", help="map name from configs/maps")
    parser.add_argument("--scenario", help="scenario name from configs/scenarios, or a path to a .json file")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--per-team", type=int, default=5)
    parser.add_argument("--out", type=Path, help="file to write (default: replays/<name>.html)")
    parser.add_argument("--open", action="store_true", help="open the replay in a browser")
    args = parser.parse_args()
    scenario = load_scenario(args.scenario) if args.scenario else None
    replay = record(args.map, args.seconds, args.seed, scenario, args.per_team)
    out = args.out or ROOT / "replays" / f"{args.scenario and scenario['name'] or f'{args.map}_seed{args.seed}'}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_page(replay, out)
    counts = replay["counts"]
    print(f"{out}: " + ", ".join(f"{counts.get(k, 0)} {k}s" for k in ("tag", "pickup", "drop", "capture")))
    for line in replay["errors"]:
        print(line)
    if args.open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
