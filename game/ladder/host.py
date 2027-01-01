"""Plays one match for one player, or a few who play together, against robots chosen for them.

    python -m game.ladder.host < job.json

The lobby (lobby.py) runs this for every match. What to play comes in as one
line of JSON, and what happened goes out as lines that begin with a mark; all
other lines are what the server prints anyway. After a round the lobby may say,
in lines of the same kind, what it now thinks of a player. It ends with the
match, or when everyone has left.
"""
from __future__ import annotations

import asyncio
import gc
import json
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional

from game.constants import TEAM_BLUE, TEAM_RED
from game.ladder.levels import SPREAD, levels
from server import LaserTagServer, load_config

MARK = "@ladder "
COMING = 25.0  # seconds that people have to turn up
EMPTY = 40.0  # seconds without anyone after which there is no point in going on


def tell(**what: Any) -> None:
    """Tell the lobby something."""
    print(MARK + json.dumps(what), flush=True)


def settings(job: Mapping[str, Any]) -> Dict[str, Any]:
    cfg = load_config(job.get("config") or "configs/defaults.json")
    cfg["map"]["file"] = f"configs/maps/{job['map']}.json"
    if job.get("theme"):
        cfg["theme"] = job["theme"]
    cfg["gameplay"].update(job.get("gameplay") or {})
    cfg["server"].update(port=int(job["port"]), lan_discovery_port=0, join_code="", max_players=len(job["people"]), max_spectators=0)
    cfg["server"]["bot"].update(fill=True, per_team_target=int(job.get("per_team", 5)), skill={}, commanders={"red": "learned", "blue": "learned"}, reflexes={"red": "learned", "blue": "learned"})  # as when levels were rated
    for key, value in (job.get("server") or {}).items():
        if isinstance(value, dict):
            cfg["server"].setdefault(key, {}).update(value)
        else:
            cfg["server"][key] = value
    return cfg


class LadderMatch(LaserTagServer):
    """A match whose people were invited, and whose robots each have a level."""

    def __init__(self, job: Mapping[str, Any]) -> None:
        self.job = job
        self.people_team = int(job["team"])  # the team that people play in
        self.level_of: Dict[int, int] = {}
        self.guests: Dict[int, Dict[str, Any]] = {}  # by their number in the game
        self._put_out: Dict[int, List[int]] = defaultdict(list)  # in this round: who by whom
        self._playing: Dict[int, Dict[str, Any]] = {}  # guests who were there when the round began
        self._phase = ""
        super().__init__(settings(job))

    # ---------- Who plays ----------
    def _let_in(self, hello: Dict[str, Any], name: str) -> Optional[int]:
        ticket = hello.get("ticket")
        guest = next((g for g in self.job["people"] if isinstance(ticket, str) and g["ticket"] == ticket), None)
        if guest is None or any(g is guest for g in self.guests.values()):
            return None
        pid = self.add_player(guest["name"], team=self.people_team)
        self.guests[pid] = guest
        return pid

    def add_player(self, name: str, is_bot: bool = False, team: Optional[int] = None) -> int:
        if not is_bot:
            return super().add_player(name, is_bot, team)
        wanted = list(self.job["mates" if team == self.people_team else "foes"])
        for pid, level in self.level_of.items():
            if pid in self.gs.players and self.gs.players[pid].team == team and level in wanted:
                wanted.remove(level)
        # There is one too few only while someone who should be here is not. The weakest stands in for them.
        number = wanted[0] if wanted else min(self.job["mates" if team == self.people_team else "foes"], default=1)
        self.cfg["server"]["bot"]["skill"] = {"level": levels()[number - 1].skill, "spread": SPREAD}
        pid = super().add_player(name, is_bot, team)
        self.level_of[pid] = number
        return pid

    def remove_player(self, pid: int) -> None:
        self.level_of.pop(pid, None)
        self.guests.pop(pid, None)
        super().remove_player(pid)

    def rating(self, pid: int) -> Dict[str, Any]:
        if pid in self.guests:
            return dict(self.guests[pid].get("shown") or {})
        return {"rating": round(levels()[self.level_of[pid] - 1].rating)} if pid in self.level_of else {}

    def heard(self, news: Mapping[str, Any]) -> None:
        """Take in what the lobby now thinks of a player."""
        for guest in self.job["people"]:
            if guest["player"] == news["player"]:
                guest["shown"] = news["shown"]

    # ---------- What happens ----------
    def build_snapshot(self) -> Dict[str, Any]:
        snapshot = super().build_snapshot()
        snapshot.pop("match_restart_in", None)  # there is no next match here
        return snapshot

    def _handle_player_death(self, victim_pid: int, attacker: Optional[int] = None, *rest: Any, **more: Any) -> None:
        if attacker is not None and self._phase == "live":
            self._put_out[victim_pid].append(attacker)
        super()._handle_player_death(victim_pid, attacker, *rest, **more)

    def tick(self, *args: Any, **more: Any) -> None:
        super().tick(*args, **more)
        phase = getattr(self.game_mode, "phase", "")
        if phase == self._phase:
            return
        self._phase = phase
        if phase == "live":
            self._put_out.clear()
            self._playing = dict(self.guests)
        elif phase in ("over", "complete") and self._playing:
            self._report()

    def _report(self) -> None:
        """Say how the round went for everyone who was there from its beginning to its end."""
        result, guests = self.game_mode.result, self._playing
        self._playing = {}
        if not result or result["team"] is None:
            return

        def who(pid: int) -> Dict[str, Any]:
            return {"player": guests[pid]["player"]} if pid in guests else {"level": self.level_of.get(pid, 1)}

        team = {side: [p.pid for p in self.gs.players.values() if p.team == side] for side in (TEAM_RED, TEAM_BLUE)}
        foes = team[1 - self.people_team]
        for pid, guest in guests.items():
            if self.guests.get(pid) is not guest:
                continue
            tell(
                event="round", player=guest["player"], won=result["team"] == self.people_team, why=result["why"], attacked=self.people_team == TEAM_RED,
                mates=[who(p) for p in team[self.people_team] if p != pid], foes=[who(p) for p in foes],
                put_out=[who(v) for v, by in self._put_out.items() for a in by if a == pid and v in foes], out_by=[who(a) for a in self._put_out.get(pid, ()) if a in foes],
            )


async def listen(match: LadderMatch) -> None:
    """Hear what the lobby says during the match."""
    reader = asyncio.StreamReader()
    try:
        await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    except (ValueError, OSError):
        return  # the job came from a file, and there is nobody to hear
    while line := await reader.readline():
        match.heard(json.loads(line))


async def host(job: Mapping[str, Any]) -> None:
    match = LadderMatch(job)
    match.commander_desk.prepare()
    match.put_on_a_show()
    if match.show is not None:
        match.show.occasion = str(job.get("occasion") or "")
    gc.collect()
    gc.freeze()
    door = await asyncio.start_server(match.handle_client, "0.0.0.0", match.cfg["server"]["port"])
    tell(event="ready", port=door.sockets[0].getsockname()[1])
    over = asyncio.Event()
    match.after_match = over.set
    broadcast = asyncio.create_task(match._broadcast_loop())
    ears = asyncio.create_task(listen(match))
    until = time.monotonic() + COMING
    while len(match.guests) < len(job["people"]) and time.monotonic() < until:
        await asyncio.sleep(0.05)
    tasks = [broadcast]
    if match.guests:
        tasks.append(asyncio.create_task(match.run()))
        lonely = 0.0
        while not over.is_set() and lonely < EMPTY and not any(t.done() for t in tasks):
            await asyncio.sleep(0.25)
            lonely = 0.0 if match.guests else lonely + 0.25
    door.close()
    tasks.append(ears)
    for t in tasks:
        t.cancel()
    problems = [r for r in await asyncio.gather(*tasks, return_exceptions=True) if isinstance(r, Exception)]
    captures = [match.gs.teams[t].captures for t in (TEAM_RED, TEAM_BLUE)]
    tell(event="end", finished=over.is_set(), score=[captures[match.people_team], captures[1 - match.people_team]], problem=repr(problems[0]) if problems else None)
    for writer in list(match.links):
        writer.close()
    await asyncio.sleep(0.1)


def main() -> None:
    asyncio.run(host(json.loads(sys.stdin.readline())))


if __name__ == "__main__":
    main()
