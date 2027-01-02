"""Sends robots whose level is known up the ladder as new players, to see whether they end up where they belong.

    python -m training.climb --rounds 70 --workers 12

They play real matches, chosen and counted by the ladder's own code, against
robots of the other levels. Ratings of levels are found in matches between
whole teams of one level; here one robot has to be told from its mates.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import secrets
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from game.ladder import host, lobby
from game.ladder.accounts import Accounts
from game.ladder.leagues import LEAGUES, STARS, standing
from game.ladder.levels import levels
from game.ladder.rating import Skill
from server import LaserTagServer

TICK = 1.0 / 60.0
LONGEST = 900.0  # seconds of a match
LATE = 25  # rounds at the end that count


class Climb(host.LadderMatch):
    """A match whose guest is a robot."""

    def __init__(self, job: Dict[str, Any], skill: float) -> None:
        self._guests_skill = skill
        super().__init__(job)
        self.headless = True

    def add_player(self, name: str, is_bot: bool = False, team: Optional[int] = None) -> int:
        if not is_bot or team != self.people_team or self.guests:
            return super().add_player(name, is_bot, team)
        self.cfg["server"]["bot"]["skill"] = {"level": self._guests_skill, "spread": 0.0}
        pid = LaserTagServer.add_player(self, name, True, team)
        self.guests[pid] = self.job["people"][0]
        return pid


def climb(job: Tuple[int, int, int]) -> List[Dict[str, Any]]:
    """Let a robot of a level play so many rounds. Returns what was thought of it after each."""
    level, seed, rounds = job
    heard: List[Dict[str, Any]] = []
    clock, real, tell, found = [1_000_000.0], (time.time, time.monotonic, time.perf_counter), host.tell, []
    host.tell = lambda **what: heard.append(what)
    time.time = time.monotonic = time.perf_counter = lambda: clock[0]
    try:
        with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as folder:
            book = Accounts(str(Path(folder) / "players.db"))
            desk = lobby.Lobby(book, [0], seed=seed)
            me = book.open(secrets.token_hex(16), secrets.token_hex(32), "Sgt Spike")
            while len(found) < rounds:
                match, accounts = Climb(desk.job([me], 0), levels()[level - 1].skill), {me.number: me}
                desk.reports[me.number] = lobby.Report(me.shown(), me.shown())
                for _ in range(int(LONGEST / TICK)):
                    match.tick(clock[0], TICK)
                    clock[0] += TICK
                    for event in heard:
                        desk._count(accounts, event)
                        me = accounts[me.number]
                        shown = me.shown()
                        found.append({"level": level, "seed": seed, "won": event["won"], "rating": round(me.skill.rating), "unsure": round(me.skill.unsure), "league": shown["number"], "stars": shown["stars"]})
                    heard.clear()
                    if match.game_mode.phase == "complete":
                        break
            book.close()
    finally:
        time.time, time.monotonic, time.perf_counter = real
        host.tell = tell
    return found


def stars(league: int, more: int) -> int:
    return league * (STARS + 1) + more


def summary(climbs: Sequence[Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    """Return how far from where they belong they were in the end, in rating and in stars, and how often their league still changed."""
    off, apart, changes = [], [], []
    for c in climbs:
        true, late = levels()[c[0]["level"] - 1].rating, c[-LATE:]
        belongs = stars(*standing(Skill(true, 0.0))[:2])
        off.append(statistics.mean(r["rating"] for r in late) - true)
        apart += [stars(r["league"], r["stars"]) - belongs for r in late]
        changes.append(sum(a["league"] != b["league"] for a, b in zip(late, late[1:])))
    return {"climbs": len(climbs), "rating_off": round(statistics.mean(off)), "rating_off_typically": round(statistics.mean(map(abs, off))),
            "stars_off": round(statistics.mean(apart), 2), "within_one_star": round(statistics.mean(abs(a) <= 1 for a in apart), 2), "changes_of_league": round(statistics.mean(changes), 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=70)
    parser.add_argument("--each", type=int, default=2, help="robots of every level")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() // 2))
    parser.add_argument("--keep", type=Path, help="write every round to this file, a line of JSON each")
    args = parser.parse_args()
    jobs, climbs = [(level, seed, args.rounds) for seed in range(1, args.each + 1) for level in range(len(levels()), 0, -1)], []
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for c in pool.imap_unordered(climb, jobs, chunksize=1):
            climbs.append(c)
            true = levels()[c[0]["level"] - 1].rating
            print(f"level {c[0]['level']:2}, {true:.0f}, {LEAGUES[standing(Skill(true, 0.0)).league]}: thought to be {c[-1]['rating']}, in {LEAGUES[c[-1]['league']]} with {c[-1]['stars']} stars", flush=True)
    if args.keep:
        args.keep.write_text("".join(json.dumps(r) + "\n" for c in climbs for r in c))
    print(json.dumps(summary(climbs), indent=1))


if __name__ == "__main__":
    main()
