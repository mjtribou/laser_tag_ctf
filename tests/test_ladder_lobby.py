"""The lobby and the matches it starts, with devices that talk to it over real connections."""
import asyncio
import json
import socket

import pytest

from game.ladder import accounts as acc, secret as sec
from game.ladder.host import LadderMatch
from game.ladder.levels import levels
from game.ladder.lobby import Lobby

QUICK = {"show": {"on": False}, "captures_to_win": 1, "match_restart_seconds": 0.5, "rounds": {"after_seconds": 0.5}, "assault": {"ready_seconds": 0.5, "round_seconds": 4.0}}


def free_ports(n):
    held = [socket.socket() for _ in range(n)]
    for s in held:
        s.bind(("", 0))
    ports = [s.getsockname()[1] for s in held]
    for s in held:
        s.close()
    return ports


class Device:
    def __init__(self, port, code=None):
        self.port, self.secret = port, sec.read_code(code or sec.new_code())

    async def say(self, **message):
        self.writer.write((json.dumps(message) + "\n").encode())
        await self.writer.drain()

    async def hear(self, *kinds, patience=30.0):
        while True:
            line = await asyncio.wait_for(self.reader.readline(), patience)
            if not line:
                return {"type": "gone"}
            message = json.loads(line)
            if not kinds or message["type"] in kinds:
                return message

    async def come_in(self, name="Brave Badger", young=False, lie=False):
        self.reader, self.writer = await asyncio.open_connection("127.0.0.1", self.port, limit=2**20)
        await self.say(type="ladder", who=sec.label(self.secret))
        asked = await self.hear("question")
        if asked["known"]:
            await self.say(type="answer", answer=sec.answer(sec.digest(b"x" if lie else self.secret), asked["question"]))
        else:
            assert asked["names"]["first"]
            await self.say(type="new", digest=sec.digest(self.secret), name=name, young=young)
        return await self.hear("home", "sorry")

    async def play(self, go):
        """Go to the match and stay until it is over."""
        reader, writer = await asyncio.open_connection("127.0.0.1", go["port"], limit=2**22)
        writer.write((json.dumps({"type": "hello", "name": "Whatever", "ticket": go["ticket"]}) + "\n").encode())
        welcome, last = json.loads(await reader.readline()), None
        while line := await asyncio.wait_for(reader.readline(), 40.0):
            last = json.loads(line)
        writer.close()
        return welcome, last


def with_lobby(tmp_path, story, matches=1):
    async def run():
        port, *ports = free_ports(1 + matches)
        book = acc.Accounts(str(tmp_path / "players.db"))
        lobby = Lobby(book, ports, seed=1, server=QUICK, log=tmp_path / "log.txt")
        door = await asyncio.start_server(lobby.handle, "127.0.0.1", port)
        try:
            await asyncio.wait_for(story(lobby, port), 80.0)
        finally:
            door.close()
            await lobby.close()
            book.close()

    try:
        asyncio.run(run())
    except BaseException:
        print((tmp_path / "log.txt").read_text()[-3000:] if (tmp_path / "log.txt").exists() else "no log")
        raise


def test_a_player_comes_back_and_nobody_else_gets_in(tmp_path):
    async def story(lobby, port):
        me = Device(port)
        home = await me.come_in(young=True)
        assert home["you"]["name"] == "Brave Badger" and home["you"]["young"] and home["you"]["league"] == "Bronze" and home["last"] is None
        assert home["you"]["rating"] == round(levels()[0].rating) and home["you"]["guess"]
        await me.say(type="rename", name="Something Rude")
        assert (await me.hear("home"))["you"]["name"] == "Brave Badger"
        await me.say(type="rename", name="Clever Otter")
        assert (await me.hear("home"))["you"]["name"] == "Clever Otter"
        again = Device(port, sec.write_code(me.secret))
        assert (await again.come_in())["you"]["name"] == "Clever Otter"
        assert (await me.hear("gone"))["type"] == "gone"  # one device at a time
        assert (await again.come_in(lie=True)) == {"type": "sorry", "why": "account"}
        assert (await Device(port).come_in("Tiny Yeti"))["you"]["name"] == "Tiny Yeti"
        await again.come_in()
        await again.say(type="forget")
        await again.hear("forgotten")
        assert lobby.accounts.find(sec.label(again.secret)) is None

    with_lobby(tmp_path, story)


def test_a_match_changes_what_is_known_about_a_player(tmp_path):
    async def story(lobby, port):
        me = Device(port)
        await me.come_in()
        before = lobby.accounts.find(sec.label(me.secret))
        await me.say(type="play")
        assert (await me.hear("wait", "sorry"))["type"] == "wait"
        go = await me.hear("go", "sorry", patience=60.0)
        assert go["type"] == "go"
        other = Device(port)
        await other.come_in("Tiny Yeti")
        await other.say(type="play")
        assert (await other.hear("sorry", "wait")) == {"type": "sorry", "why": "full"}  # there is room for one match
        assert (await Device(port).play({**go, "ticket": "guess"}))[0] == {"type": "refused", "why": "code"}
        await me.say(type="play")
        assert await me.hear("go", "sorry") == go  # who falls out can go back
        welcome, last = await me.play(go)
        assert welcome["type"] == "welcome" and welcome["team"] == (0 if go["attack"] else 1)
        mine = next(p for p in last["players"] if p["pid"] == welcome["pid"])
        assert mine["name"] == "Brave Badger" and len(last["players"]) == 10 and all(p["rating"] for p in last["players"])
        home = await me.hear("home", patience=20.0)
        now = lobby.accounts.find(sec.label(me.secret))
        assert now.rounds >= 1 and now.skill != before.skill and home["last"]["won"] + home["last"]["lost"] == now.rounds == home["you"]["rounds"]
        assert mine["rating"] == home["last"]["after"]["rating"] != home["last"]["before"]["rating"]  # the scores keep up with every round
        assert len(lobby.accounts.history(now)) == now.rounds and not lobby.playing

    with_lobby(tmp_path, story)


def test_friends_play_together(tmp_path):
    async def story(lobby, port):
        parent, child, late = Device(port), Device(port), Device(port)
        await parent.come_in("Wise Owl")
        await child.come_in("Tiny Yeti", young=True)
        await late.come_in("Quick Fox")
        await parent.say(type="group")
        code = (await parent.hear("home"))["group"]["code"]
        await child.say(type="join", code=" " + code.lower())
        group = (await child.hear("home"))["group"]
        assert [m["name"] for m in group["members"]] == ["Wise Owl", "Tiny Yeti"] and [m["you"] for m in group["members"]] == [False, True]
        await late.say(type="join", code="NOPE")
        assert (await late.hear("sorry"))["why"] == "group"
        await child.say(type="play")
        one, two = await parent.hear("go", patience=60.0), await child.hear("go", patience=60.0)
        assert one["port"] == two["port"] and one["ticket"] != two["ticket"]
        await late.say(type="join", code=code)
        assert (await late.hear("sorry"))["why"] == "full"
        (a, last), (b, _) = await asyncio.gather(parent.play(one), child.play(two))
        assert a["team"] == b["team"] and len(last["players"]) == 10
        assert (await parent.hear("home", patience=20.0))["last"] is not None
        for d, n in ((parent, "Wise Owl"), (child, "Tiny Yeti")):
            assert lobby.accounts.find(sec.label(d.secret)).rounds >= 1

    with_lobby(tmp_path, story)


def test_robots_have_the_levels_that_were_chosen(monkeypatch, run_ticks, clock):
    from pathlib import Path

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    match = LadderMatch({"port": 0, "map": "saltmarket", "team": 1, "people": [{"player": 5, "name": "Tiny Yeti", "ticket": "t", "shown": {"rating": 777, "guess": True}}], "mates": [2, 2, 3, 3], "foes": [1, 1, 1, 2, 2]})
    assert match._let_in({"ticket": "nope"}, "x") is None and match._let_in({}, "x") is None
    pid = match._let_in({"ticket": "t"}, "x")
    assert match.gs.players[pid].name == "Tiny Yeti" and match._let_in({"ticket": "t"}, "x") is None
    run_ticks(match, 0.5)

    def found(team):
        return sorted(match.level_of[p.pid] for p in match.gs.players.values() if p.team == team and p.pid in match.level_of)

    assert found(1) == [2, 2, 3, 3] and found(0) == [1, 1, 1, 2, 2]
    assert all(match.bot_brains[p].reflex is not None for p in match.level_of)  # they fight as they have learned to
    shown = {p["pid"]: p.get("rating") for p in match.build_snapshot()["players"]}
    assert shown.pop(pid) == 777 and all(shown[p] == round(levels()[level - 1].rating) for p, level in match.level_of.items())
    match.heard({"player": 5, "shown": {"rating": 790, "guess": False}})
    mine = next(p for p in match.build_snapshot()["players"] if p["pid"] == pid)
    assert mine["rating"] == 790 and not mine["guess"]
    skills = [match.bot_brains[p].skill.aim for p, level in match.level_of.items() if level == 1]
    assert max(skills) < -0.6
    match.remove_player(pid)  # someone stands in, and goes again
    run_ticks(match, 0.5)
    assert found(1) == [2, 2, 2, 3, 3]
    assert match._let_in({"ticket": "t"}, "x") is not None
