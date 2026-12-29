"""A server that strangers can reach: who gets in, and what the worst of them can do."""
import asyncio
import json
import random
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

import server as game_server
from common.door import Allowance, Door, clean_name
from common.net import is_near
from tests.test_network import ROOT, Client, _config, _free_port, running_server

pytestmark = pytest.mark.slow


async def _refused(port, **hello):
    client = await Client.join(port, **hello)
    try:
        assert client.welcome["type"] == "refused", client.welcome
        assert await asyncio.wait_for(client.reader.readline(), 5) == b"", "and then it hangs up"
        return client.welcome["why"]
    finally:
        client.writer.close()


def test_only_those_with_the_code_come_in():
    async def scenario():
        async with running_server(join_code="green-duck") as (game, port):
            for hello in ({}, {"code": ""}, {"code": "Green-duck"}, {"code": None}, {"code": ["green-duck"]}, {"code": "\u00e9\ud800"}, {"spectator": True}):
                assert await _refused(port, **hello) == "code", hello
            assert not game.gs.players and not game.links
            friend, watcher = await Client.join(port, code=" green-duck "), await Client.join(port, code="green-duck", spectator=True)
            assert friend.welcome["type"] == watcher.welcome["type"] == "welcome" and friend.pid is not None
            await friend.state_where(lambda s: s["players"])
            await friend.leave()
            await watcher.leave()

    asyncio.run(scenario())


def test_a_full_server_says_so_until_somebody_leaves():
    async def scenario():
        async with running_server(max_players=2, max_spectators=1) as (game, port):
            here = [await Client.join(port, "a"), await Client.join(port, "b"), await Client.join(port, "c", spectator=True)]
            assert await _refused(port) == await _refused(port, spectator=True) == "full"
            await here[0].leave()
            while len(game.clients) > 1:
                await asyncio.sleep(0.02)
            assert (await Client.join(port, "d")).pid is not None and len(here) == 3

    asyncio.run(asyncio.wait_for(scenario(), 30))


def test_silent_strangers_are_sent_away(monkeypatch):
    monkeypatch.setattr(Door, "PATIENCE", 0.5)

    async def scenario():
        async with running_server() as (game, port):
            idle = [await asyncio.open_connection("127.0.0.1", port) for _ in range(30)]
            await asyncio.wait([asyncio.create_task(r.read()) for r, _ in idle], timeout=5)
            assert all(r.at_eof() or r.exception() for r, _ in idle)
            assert (await Client.join(port)).pid is not None

    asyncio.run(scenario())


def test_nothing_that_one_client_sends_stops_the_game_for_the_rest():
    odd = [None, True, -1, 0, 1e308, -1e308, float("nan"), float("inf"), 10**400, "", "x", "\ud800\n\x1b[2J", [], [[]], {}, {"a": []}, "9" * 5000, [1] * 400]
    dice = random.Random(5)
    messages = [{"type": "input", "time": t, "data": {}} for t in odd]
    messages += [{"type": "input", "time": 1, "data": {k: v}} for k in ("mx", "yaw", "pitch", "grenade", "fire_t", "shot", "moves", "jump") for v in odd]
    messages += [{"type": "input", "time": 1, "data": {"fire": True, "fire_t": a, "shot": b, "yaw": c}} for a, b, c in zip(odd, odd[3:], odd[5:])]
    messages += [{"type": "input", "time": 1, "data": {"moves": [[1 + n, *(dice.choice(odd) for _ in range(4))]]}} for n in range(60)]
    messages += [{"type": t, "seen": a, "pulled": [[a, b, 1]], "on": a, "data": b} for t in ("seen", "bot_debug", "input", 5) for a, b in zip(odd, odd[4:])]
    raw = [b"\xff\xfe\n", b"\n", b"[" * 60000 + b"\n", b"x" * 200_000 + b"\n", b"5\n", b'"hello"\n', b"\0" * 1000]
    hellos = [{"name": v} for v in odd] + [{"hat": v} for v in odd] + [{"hat": {"type": v, "skin": v}} for v in odd] + [{"spectator": v, "packed": True} for v in odd]

    async def scenario(monkeypatch):
        monkeypatch.setattr(Door, "VISITS_AT_ONCE", 1e6)
        async with running_server(max_players=400, max_spectators=400) as (game, port):
            player = await Client.join(port, "Ann")

            async def pester(hello, lines):
                reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=2**22)
                try:
                    writer.write(b"".join([json.dumps({"type": "hello", **hello}).encode() + b"\n", *lines]))
                    await writer.drain()
                    await asyncio.wait_for(reader.read(200_000), 0.3)
                    await asyncio.sleep(0.1)
                except (ConnectionError, TimeoutError, asyncio.TimeoutError):
                    pass
                finally:
                    writer.close()

            everything = [({}, [json.dumps(m).encode() + b"\n"]) for m in messages] + [({}, [r]) for r in raw] + [(h, []) for h in hellos]
            for i in range(0, len(everything), 12):
                await asyncio.gather(*(pester(*e) for e in everything[i : i + 12]))
                await player.state_where(lambda s: True)
            for r in raw:  # and without a word of greeting
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.write(r)
                await writer.drain()
                writer.close()
            for _ in range(200):
                if list(game.gs.players) == [player.pid]:
                    break
                await asyncio.sleep(0.05)
            assert list(game.gs.players) == [player.pid] == list(game.clients), "nobody stays behind"
            text = json.dumps(await player.state_where(lambda s: True), allow_nan=False)
            assert "Ann" in text

    with pytest.MonkeyPatch.context() as m:
        asyncio.run(asyncio.wait_for(scenario(m), 100))


def test_someone_who_never_stops_talking_only_slows_down_themselves():
    async def scenario():
        async with running_server() as (game, port):
            loud, player = await Client.join(port, "Loud"), await Client.join(port, "Ann")
            heard, inputs = [], game.apply_client_input
            game.apply_client_input = lambda pid, data: (heard.append(pid), inputs(pid, data))
            shout = b'{"type": "input", "data": {"mx": 1}}\n' * 2000

            async def talk():
                while True:
                    loud.writer.write(shout)
                    await loud.writer.drain()

            talking = asyncio.create_task(talk())
            loop, longest, last = asyncio.get_running_loop(), 0.0, None
            begun = loop.time()
            while loop.time() - begun < 3.0:
                await player.state_where(lambda s: True)
                longest, last = max(longest, loop.time() - (last or begun)), loop.time()
            talking.cancel()
            assert longest < 0.5 and len(heard) < 5 * 500, (longest, len(heard))

    asyncio.run(scenario())


def test_allowance_comes_back(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("common.door.time.monotonic", lambda: clock[0])
    a = Allowance(2.0, 4.0)
    assert [a.spend(2.0), a.spend(2.0), a.spend(1.0)] == [0.0, 0.0, 0.5] and not a.full
    clock[0] += 10.0
    assert a.full and a.spend(4.0) == 0.0


def test_one_address_cannot_knock_all_the_time(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("common.door.time.monotonic", lambda: clock[0])
    door = Door()

    def visit(address):
        return door.knock(address) and (door.answered(address) or True)

    assert sum(visit("a") for _ in range(100)) == 40 and visit("b")
    clock[0] += 5.0
    assert sum(visit("a") for _ in range(100)) == 10
    assert sum(door.knock("c") for _ in range(100)) == Door.FROM_ONE_ADDRESS, "so many may be waiting"
    for n in range(3000):
        clock[0] += 0.01
        door._waiting.clear()
        visit(f"n{n}")
    assert len(door._visits) < 2500, "those who are long gone are forgotten"


@pytest.mark.parametrize("given, shown", [
    ("Ann", "Ann"), ("  Zo\u00eb \n Q ", "Zo\u00eb Q"), ("\ud800\x1b[2J", "[2J"), ("\u202eevil", "evil"), ("", "Player"), (None, "Player"), (["x"], "Player"), (5, "Player"), ("a" * 99, "a" * 32),
])
def test_names_can_be_shown_anywhere(given, shown):
    assert clean_name(given) == shown


def test_the_code_comes_from_a_file(tmp_path):
    (tmp_path / "code").write_text("green-duck\n")
    assert game_server.join_code(str(tmp_path / "code")) == "green-duck"
    (tmp_path / "none").write_text(" \n")
    for name in ("none", "missing"):
        with pytest.raises(SystemExit):  # rather than letting everybody in
            game_server.join_code(str(tmp_path / name))


def test_a_server_that_breaks_down_says_so(tmp_path):
    """So that whatever runs it starts it again. It also takes its code from the file."""
    (tmp_path / "config.json").write_text(json.dumps(_config(port=_free_port())))
    (tmp_path / "code").write_text("green-duck")
    script = f"""
import sys, server
sys.argv = ["server.py", "--config", {str(tmp_path / 'config.json')!r}, "--code-file", {str(tmp_path / 'code')!r}, "--no-discovery"]
def tick(self, *_):
    assert self.door.code == "green-duck" and not self.cfg["server"]["lan_discovery_port"]
    raise RuntimeError("oh dear")
server.LaserTagServer.tick = tick
server.main()
"""
    done = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "oh dear" in done.stdout + done.stderr and "[discovery]" not in done.stdout, done.stdout + done.stderr


def test_desktop_client_gives_its_code(monkeypatch):
    monkeypatch.chdir(ROOT)
    from client import NetworkClient

    async def scenario():
        async with running_server(join_code="green-duck") as (_, port):
            for code, why in (("", "asks for a join code"), ("blue-duck", "does not accept")):
                with pytest.raises(ConnectionError, match=why):
                    await NetworkClient({}, code=code).connect("127.0.0.1", port)
            friend = NetworkClient({}, code="green-duck")
            await friend.connect("127.0.0.1", port)
            assert friend.pid is not None
            friend.writer.close()

    asyncio.run(scenario())


def test_memory_does_not_grow_with_every_move():
    """Panda3D remembered every position, some 12 MB a minute."""
    from panda3d.core import TransformState

    cfg = _config()
    cfg["server"]["bot"]["fill"] = True
    game = game_server.LaserTagServer(cfg, headless=True)
    kept = []
    for n in range(240):
        game.tick(game_server.now(), 1 / 60)
        if n % 120 == 119:
            kept.append(TransformState.getNumStates())
    assert len(game.gs.players) == 10 and kept[1] < kept[0] + 200, kept


def test_a_server_tells_lists_about_itself():
    async def scenario():
        async with running_server(join_code="green-duck", name="Den \x07") as (game, port):
            here = await Client.join(port, code="green-duck")
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b'{"type": "info"}\n')
            told = json.loads(await asyncio.wait_for(reader.readline(), 5))
            writer.close()
            await here.leave()
            assert told["name"] == "Den" and told["map"] == "reactor" and "green-duck" not in json.dumps(told)
            stats = told["stats"]
            assert stats["code"] is True and stats["id"] == game.identity and stats["players"]["humans"] == 1 and stats["players"]["max"] == 10
        async with running_server() as (game, _):
            assert game.name and game.get_public_stats()["code"] is False, "called after the computer"

    asyncio.run(scenario())


def test_only_the_neighbours_are_answered():
    near = ["127.0.0.1", "192.168.1.5", "10.1.2.3", "172.16.0.9", "100.92.1.1", "169.254.3.3"]
    assert all(map(is_near, near)) and not any(map(is_near, ["8.8.8.8", "100.128.0.1", "nobody", ""]))


def test_the_game_goes_on_when_it_cannot_be_listed(monkeypatch, capsys):
    monkeypatch.setattr(game_server, "asyncio", SimpleNamespace(**{**vars(asyncio), "sleep": lambda _: asyncio.sleep(0)}))

    async def scenario():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken:
            taken.bind(("0.0.0.0", 0))
            server = SimpleNamespace(name="x", get_public_stats=dict, cfg={"server": {"port": 1, "lan_discovery_port": taken.getsockname()[1]}})
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(game_server.answer_seekers(server), 1.0)

    asyncio.run(scenario())
    assert "not in the list" in capsys.readouterr().out
