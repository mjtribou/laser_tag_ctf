"""Where ladder players come in: it knows their accounts, and starts a match for each of them, or for a few together.

    python -m game.ladder.lobby --port 50008 --players players.db

Messages are lines of JSON, as in the game. A device says whose account it
means and answers a question to show that it may (see accounts.py), and is told
how the player stands. After that it can ask for a match, on its own or for a
group, and is sent to a port where that is played. When the match is over it
comes back here, and hears what has changed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import secrets
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from common.door import Door, Listener
from common.net import lan_discovery_server, send_json
from game.constants import TEAM_BLUE, TEAM_RED

from .accounts import Account, Accounts, names
from .choice import choose, wanted
from .host import MARK
from .leagues import LEAGUES
from .levels import levels
from .rating import Round, after
from .secret import ALPHABET
from .visit import PORT

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
MAPS = ("saltmarket", "terraces", "quayside")
MOST_IN_GROUP = 4
STARTING = 60.0  # seconds that a match may take to be ready
IDLE = 1800.0  # seconds after which a device that says nothing has to come in again


def occasion(player: Account) -> str:
    """Say so if a player may soon reach the next league, for the show before the match."""
    at = player.shown()
    if at["stars"] < at["of"] or at["number"] + 1 >= len(LEAGUES):
        return ""
    return f"Will {player.name} make it to {LEAGUES[at['number'] + 1]}?"


@dataclass(eq=False)
class Visitor:
    """A device that is in the lobby."""

    account: Account
    writer: asyncio.StreamWriter
    host: str
    group: Optional["Group"] = None


@dataclass(eq=False)
class Group:
    code: str
    members: List[Visitor] = field(default_factory=list)  # whoever made it comes first
    busy: bool = False


@dataclass
class Report:
    """How the last match went for a player."""

    before: Dict[str, Any]
    after: Dict[str, Any]
    won: int = 0
    lost: int = 0


class Lobby:
    def __init__(self, accounts: Accounts, ports: Sequence[int], name: str = "Ladder", gameplay: Optional[Mapping[str, Any]] = None, seed: Optional[int] = None,
                 server: Optional[Mapping[str, Any]] = None, log: Optional[Path] = None) -> None:
        self.accounts, self.name = accounts, name
        self._ports, self._used = list(ports), set()  # one for each match at a time
        self._gameplay, self._server = dict(gameplay or {}), dict(server or {})
        self._dice = random.Random(seed)
        self._log = log
        self.door = Door(players=200)
        self.visitors: List[Visitor] = []
        self.groups: Dict[str, Group] = {}
        self.playing: Dict[int, int] = {}  # which match a player is in, by its port
        self._going: Dict[int, Dict[str, Any]] = {}  # how to get back into it, for those who fall out
        self.reports: Dict[int, Report] = {}
        self._sides: Dict[int, int] = {}  # what each player did last
        self._matches: set = set()
        themes = json.loads((ROOT / "configs" / "themes.json").read_text())
        self._themes = [t for t in themes if not t.startswith("_")]

    # ---------- Coming in ----------
    def stats(self) -> Dict[str, Any]:
        return {"ladder": VERSION, "players": len(self.playing) + len(self.visitors), "max_players": 0, "in_progress": bool(self.playing)}

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        address = str((writer.get_extra_info("peername") or ("",))[0])
        if not self.door.knock(address):
            writer.transport.abort()
            return
        listener, visitor = Listener(reader), None
        try:
            try:
                hello = await asyncio.wait_for(listener.read(), self.door.PATIENCE)
            finally:
                self.door.answered(address)
            if not isinstance(hello, dict):
                return
            if hello.get("type") == "info":
                await send_json(writer, {"type": "info", "name": self.name, "stats": self.stats(), "ladder": VERSION})
                return
            if hello.get("type") != "ladder":
                await send_json(writer, {"type": "refused", "why": "ladder"})  # someone who takes this for a usual server
                return
            account = await self._who(hello, listener, writer)
            if account is None:
                return
            visitor = Visitor(account, writer, address)
            for other in [v for v in self.visitors if v.account.number == account.number]:
                self._leave(other)  # the same player on another device, or who lost the connection
                other.writer.close()
            self.visitors.append(visitor)
            await self._show(visitor)
            while True:
                message = await asyncio.wait_for(listener.read(), IDLE)
                if not message:
                    return
                if isinstance(message, dict):
                    await self._do(visitor, message)
        except (asyncio.TimeoutError, ValueError, OSError, asyncio.IncompleteReadError):
            pass  # they are gone, or make no sense
        finally:
            if visitor is not None:
                self._leave(visitor)
            writer.close()

    async def _who(self, hello: Dict[str, Any], listener: Listener, writer: asyncio.StreamWriter) -> Optional[Account]:
        """Find out who this is, and make an account for someone new."""
        who, question = hello.get("who"), secrets.token_hex(16)
        known = self.accounts.find(who) is not None
        await send_json(writer, {"type": "question", "question": question, "known": known, "version": VERSION, "names": None if known else names()})
        reply = await asyncio.wait_for(listener.read(), 600.0 if not known else self.door.PATIENCE)  # choosing a name takes a while
        if not isinstance(reply, dict):
            return None
        if reply.get("type") == "answer" and known:
            account = self.accounts.check(who, question, reply.get("answer"))
        elif reply.get("type") == "new" and not known:
            account = self.accounts.open(who, reply.get("digest"), reply.get("name"), bool(reply.get("young")))
        else:
            account = None
        if account is None:
            await send_json(writer, {"type": "sorry", "why": "account"})
        return account

    def _leave(self, visitor: Visitor) -> None:
        if visitor in self.visitors:
            self.visitors.remove(visitor)
        self._quit(visitor)

    def _quit(self, visitor: Visitor) -> None:
        """Leave a group, if in one. It ends with the last."""
        group, visitor.group = visitor.group, None
        if group is None:
            return
        group.members.remove(visitor)
        if not group.members:
            self.groups.pop(group.code, None)
        else:
            self._later(self._show_all(group.members))

    def _later(self, what: Any) -> None:
        task = asyncio.ensure_future(what)
        self._matches.add(task)
        task.add_done_callback(self._matches.discard)

    # ---------- What they see ----------
    async def _show(self, visitor: Visitor) -> None:
        report, group = self.reports.get(visitor.account.number), visitor.group
        message: Dict[str, Any] = {"type": "home", "you": visitor.account.shown(), "group": None, "last": None}
        if report is not None:
            message["last"] = {"won": report.won, "lost": report.lost, "before": report.before, "after": report.after}
        if group is not None:
            message["group"] = {"code": group.code, "busy": group.busy, "members": [{"name": m.account.name, "you": m is visitor} for m in group.members]}
        await self._send(visitor, message)

    async def _show_all(self, visitors: Sequence[Visitor]) -> None:
        for v in list(visitors):
            await self._show(v)

    @staticmethod
    async def _send(visitor: Visitor, message: Dict[str, Any]) -> None:
        try:
            await send_json(visitor.writer, message)
        except OSError:
            pass  # the one who reads from them will notice

    # ---------- What they do ----------
    async def _do(self, visitor: Visitor, message: Dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "play":
            self._later(self._play(visitor))
        elif kind == "group":
            self._quit(visitor)
            code = next(c for c in iter(lambda: "".join(self._dice.choices(ALPHABET[:23], k=4)), None) if c not in self.groups)
            visitor.group = self.groups[code] = Group(code, [visitor])
            await self._show(visitor)
        elif kind == "join":
            group = self.groups.get(str(message.get("code") or "").strip().upper())
            if group is None or len(group.members) >= MOST_IN_GROUP or group.busy:
                await self._send(visitor, {"type": "sorry", "why": "group" if group is None else "full"})
            elif group is not visitor.group:
                self._quit(visitor)
                visitor.group = group
                group.members.append(visitor)
                await self._show_all(group.members)
        elif kind == "leave":
            self._quit(visitor)
            await self._show(visitor)
        elif kind == "rename":
            visitor.account = self.accounts.rename(visitor.account, message.get("name"))
            await self._show_all(visitor.group.members if visitor.group else [visitor])
        elif kind == "young":
            visitor.account = self.accounts.set_young(visitor.account, bool(message.get("on")))
            await self._show(visitor)
        elif kind == "names":
            await self._send(visitor, {"type": "names", "names": names()})
        elif kind == "forget":
            self.accounts.forget(visitor.account)
            self.reports.pop(visitor.account.number, None)
            await self._send(visitor, {"type": "forgotten"})
            visitor.writer.close()

    # ---------- Matches ----------
    def job(self, people: Sequence[Account], port: int) -> Dict[str, Any]:
        """Choose what to play: the other side than last time, and robots that make it even."""
        last = self._sides.get(people[0].number)
        team = self._dice.choice((TEAM_RED, TEAM_BLUE)) if last is None else 1 - last
        for p in people:
            self._sides[p.number] = team
        odds = max(wanted(p.young or p.new, p.lost_in_a_row) for p in people)
        robots = choose([p.skill.rating for p in people], 5, team == TEAM_RED, odds)
        return {
            "port": port, "map": self._dice.choice(MAPS), "theme": self._dice.choice(self._themes), "team": team, "per_team": 5,
            "people": [{"player": p.number, "name": p.name, "ticket": secrets.token_urlsafe(18), "shown": p.skill.shown()} for p in people],
            "mates": [m.number for m in robots.mates], "foes": [f.number for f in robots.foes], "gameplay": self._gameplay, "server": self._server,
            "occasion": next((words for words in map(occasion, people) if words), ""),
        }

    async def _play(self, visitor: Visitor) -> None:
        group = visitor.group
        some = list(group.members) if group else [visitor]
        if visitor.account.number in self._going:
            await self._send(visitor, self._going[visitor.account.number])
            return
        if group and group.busy or any(v.account.number in self.playing for v in some):
            await self._send(visitor, {"type": "sorry", "why": "busy"})
            return
        port = next((p for p in self._ports if p not in self._used), None)
        if port is None:
            await self._send(visitor, {"type": "sorry", "why": "full"})
            return
        self._used.add(port)
        if group:
            group.busy = True
        job = self.job([v.account for v in some], port)
        for v in some:
            self.playing[v.account.number] = port
            self.reports[v.account.number] = Report(v.account.shown(), v.account.shown())
            await self._send(v, {"type": "wait"})
        accounts = {v.account.number: v.account for v in some}
        process, ready = None, False
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "game.ladder.host", cwd=ROOT, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                limit=2**20)
            process.stdin.write((json.dumps(job) + "\n").encode())
            await process.stdin.drain()
            until = time.monotonic() + STARTING
            while True:
                line = await asyncio.wait_for(process.stdout.readline(), None if ready else max(0.1, until - time.monotonic()))
                if not line:
                    break
                text = line.decode("utf-8", "replace").rstrip()
                if not text.startswith(MARK):
                    self._write(port, text)
                    continue
                event = json.loads(text[len(MARK):])
                if event["event"] == "ready":
                    ready = True
                    for v, guest in zip(some, job["people"]):
                        go = self._going[v.account.number] = {"type": "go", "port": port, "ticket": guest["ticket"], "map": job["map"], "attack": job["team"] == TEAM_RED}
                        await self._send(v, go)
                elif event["event"] == "round":
                    self._count(accounts, event)
                    shown = accounts[event["player"]].skill.shown()
                    process.stdin.write((json.dumps({"player": event["player"], "shown": shown}) + "\n").encode())  # for the scores
                else:
                    for number in accounts:
                        self._going.pop(number, None)
                    self._write(port, text)
        except (asyncio.TimeoutError, OSError) as e:
            self._write(port, f"the match did not start: {e!r}")
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
            self._used.discard(port)
            for number in accounts:
                self.playing.pop(number, None)
                self._going.pop(number, None)
            if group:
                group.busy = False
            for v in self.visitors:
                if v.account.number in accounts:  # those who came back before this was over
                    v.account = accounts[v.account.number]
                    if not ready:
                        await self._send(v, {"type": "sorry", "why": "start"})
                    await self._show(v)

    def _count(self, accounts: Dict[int, Account], event: Dict[str, Any]) -> None:
        """Learn from a round what a player is like."""
        account = accounts[event["player"]]

        def ratings(some: Sequence[Mapping[str, Any]]) -> Tuple[float, ...]:
            return tuple(accounts[w["player"]].skill.rating if "player" in w else levels()[w["level"] - 1].rating for w in some)

        played = Round(event["won"], ratings(event["mates"]), ratings(event["foes"]), event["attacked"], ratings(event["put_out"]), ratings(event["out_by"]))
        account = accounts[event["player"]] = self.accounts.played(account, after(account.skill, played), played.won, {
            "attacked": played.attacked, "foes": round(sum(played.foes) / len(played.foes)), "put_out": len(played.put_out), "out": len(played.out_by)})
        report = self.reports[account.number]
        report.after = account.shown()
        report.won, report.lost = report.won + played.won, report.lost + (not played.won)
        for v in self.visitors:
            if v.account.number == account.number:
                v.account = account

    def _write(self, port: int, text: str) -> None:
        if self._log is not None:
            with open(self._log, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {port} {text}\n")

    async def close(self) -> None:
        tasks = list(self._matches)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def serve(args: argparse.Namespace) -> None:
    lobby = Lobby(Accounts(args.players), range(args.port + 1, args.port + 1 + args.matches), args.name, log=args.log,
                  gameplay={"same_blaster_limit": args.same_blasters} if args.same_blasters is not None else None)
    door = await asyncio.start_server(lobby.handle, "0.0.0.0", args.port)
    print(f"[ladder] open on port {args.port}, with room for {args.matches} matches on the ports after it", flush=True)
    seekers = asyncio.create_task(lan_discovery_server(args.name, args.port, args.discovery, lobby.stats)) if args.discovery else None
    async with door:
        try:
            await door.serve_forever()
        finally:
            await lobby.close()
            if seekers:
                seekers.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--players", default="players.db", help="the file with the accounts, which is made if there is none")
    parser.add_argument("--matches", type=int, default=max(1, (os.cpu_count() or 2) // 4), help="how many may go on at once. Each needs a port of its own, from the one after this")
    parser.add_argument("--name", default="Ladder")
    parser.add_argument("--same-blasters", type=int, help="how many in a team may have the same blaster, if not as usual")
    parser.add_argument("--discovery", type=int, default=0, help="the port to answer those who look for servers on, or 0 not to")
    parser.add_argument("--log", type=Path, help="a file for what matches print")
    try:
        asyncio.run(serve(parser.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
