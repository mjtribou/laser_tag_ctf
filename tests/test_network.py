"""The real server loop talking to real TCP clients."""
import asyncio
import json
import signal
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from common.link import Link, PackedReader
from common.net import lan_discovery_query, lan_discovery_server, read_json, send_json

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]


def _free_port(kind=socket.SOCK_STREAM):
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _config(**server):
    cfg = json.loads((ROOT / "configs" / "defaults.json").read_text())
    cfg["server"]["bot"]["fill"] = False
    cfg["server"].update(server)
    return cfg


@asynccontextmanager
async def running_server(**server):
    """Run a server on a free port and check its loops are alive at the end."""
    from server import LaserTagServer

    game = LaserTagServer(_config(**server))
    listener = await asyncio.start_server(game.handle_client, "127.0.0.1", 0)
    loops = [asyncio.create_task(game.run()), asyncio.create_task(game._broadcast_loop())]
    try:
        yield game, listener.sockets[0].getsockname()[1]
        for task in loops:
            assert not task.done(), f"server loop stopped: {task.exception()!r}"
    finally:
        for task in loops:
            task.cancel()
        await asyncio.gather(*loops, return_exceptions=True)
        listener.close()


class Client:
    def __init__(self, reader, writer, welcome):
        self.reader, self.writer, self.welcome = reader, writer, welcome
        self.pid = welcome.get("pid")

    @classmethod
    async def join(cls, port, name="Tester", **hello):
        reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=2 ** 20)
        await send_json(writer, {"type": "hello", "name": name, **hello})
        reader = PackedReader(reader) if hello.get("packed") else reader
        return cls(reader, writer, await asyncio.wait_for(read_json(reader), 5))

    async def send(self, **data):
        await send_json(self.writer, {"type": "input", "time": time.time(), "data": data})

    async def state_where(self, condition, timeout=5.0):
        """Return the first snapshot that satisfies ``condition``."""

        async def _wait():
            while True:
                snap = await read_json(self.reader)
                assert snap, "server closed the connection"
                if condition(snap):
                    return snap

        return await asyncio.wait_for(_wait(), timeout)

    def me(self, snap):
        return next(p for p in snap["players"] if p["pid"] == self.pid)

    async def leave(self):
        self.writer.close()
        await self.writer.wait_closed()


def test_join_move_shoot_and_leave():
    async def scenario():
        async with running_server() as (game, port):
            a, b = await Client.join(port, "Ann"), await Client.join(port, "Bob")
            assert {a.welcome["team"], b.welcome["team"]} == {0, 1}

            start = a.me(await a.state_where(lambda s: len(s["players"]) == 2))
            await a.send(yaw=0.0, mz=1.0)
            await a.state_where(lambda s: a.me(s)["y"] > start["y"] + 2.0)
            await a.send(yaw=0.0, mz=0.0)

            # The shot and its release arrive together; it must still fire.
            await a.send(yaw=0.0, pitch=0.0, fire=True)
            await a.send(yaw=0.0, pitch=0.0, fire=False)
            seen = await b.state_where(lambda s: any(x["owner"] == a.pid for x in s["beams"]))
            assert a.me(seen)["name"] == "Ann"

            await a.leave()
            await b.state_where(lambda s: [p["pid"] for p in s["players"]] == [b.pid])
            await b.leave()

    asyncio.run(scenario())


def test_spectator_sees_the_game_without_joining():
    async def scenario():
        async with running_server() as (game, port):
            player = await Client.join(port, "Ann")
            spectator = await Client.join(port, "Watcher", spectator=True)
            assert spectator.pid is None
            snap = await spectator.state_where(lambda s: True)
            assert [p["name"] for p in snap["players"]] == ["Ann"]
            await spectator.leave()
            await player.leave()

    asyncio.run(scenario())


def test_clients_churning_does_not_disturb_a_player():
    async def visitor(port, i):
        for _ in range(4):
            client = await Client.join(port, f"V{i}")
            await client.send(yaw=float(i), mz=1.0, fire=True)
            await asyncio.sleep(0.03 * (i % 4))
            if i % 2:
                client.writer.transport.abort()  # vanish without a goodbye
            else:
                await client.leave()

    async def scenario():
        async with running_server() as (game, port):
            stayer = await Client.join(port, "Stayer")
            await asyncio.gather(*(visitor(port, i) for i in range(8)))
            # The first updates to be read are from before anyone came, so look at the game as well
            await stayer.state_where(lambda s: list(game.gs.players) == [stayer.pid] and [p["name"] for p in s["players"]] == ["Stayer"])
            await stayer.leave()

    asyncio.run(scenario())


BAD_MESSAGES = [
    b"not json\n",
    b"[]\n",
    b"{}\n",
    b"\xff\xfe\n",
    b'{"type": "input"}\n',
    b'{"type": "input", "data": "x", "time": "x"}\n',
    b'{"type": "input", "data": {"yaw": NaN, "mx": "left"}}\n',
    b'{"type": "hello", "name": {"a": 1}}\n',
    b"x" * 200_000,
]


def test_malformed_messages_do_not_affect_others():
    async def send_raw(port, payload, hello_first):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        if hello_first:
            await send_json(writer, {"type": "hello", "name": "Bad"})
            await read_json(reader)
        writer.write(payload)
        await asyncio.sleep(0.1)
        writer.transport.abort()

    async def scenario():
        async with running_server() as (game, port):
            good = await Client.join(port, "Good")
            await asyncio.gather(
                *(send_raw(port, raw, first) for raw in BAD_MESSAGES for first in (False, True))
            )
            snap = await good.state_where(lambda s: len(s["players"]) == 1)
            assert good.me(snap)["alive"]
            await good.leave()

    asyncio.run(scenario())


def test_bot_debugging_is_only_sent_to_those_who_ask(monkeypatch):
    monkeypatch.chdir(ROOT)

    async def scenario():
        async with running_server() as (game, port):
            game.bot_debug[99] = {"state": "testing"}
            asks, quiet = await Client.join(port), await Client.join(port, spectator=True)
            await send_json(asks.writer, {"type": "bot_debug", "on": True})
            shown = await asks.state_where(lambda s: "bot_debug" in s)
            assert shown["bot_debug"]["99"] and "bot_debug" not in await read_json(quiet.reader)
            await send_json(asks.writer, {"type": "bot_debug", "on": False})
            await asks.state_where(lambda s: "bot_debug" not in s)

    asyncio.run(scenario())


def test_everyone_is_told_which_hat_a_player_chose():
    async def scenario():
        async with running_server() as (_, port):
            chooser = await Client.join(port, name="Ann", hat={"type": "crown", "skin": "camo", "junk": "x"})
            plain = await Client.join(port, name="Bob", hat={"type": "sombrero"})
            late = await Client.join(port, spectator=True)
            for viewer in (plain, late):
                snap = await viewer.state_where(lambda s: len(s["players"]) == 2)
                seen = {p["pid"]: p.get("hat") for p in snap["players"]}
                assert seen == {chooser.pid: {"type": "crown", "skin": "camo"}, plain.pid: None}

    asyncio.run(scenario())


def test_a_predicting_client_is_told_where_it_is():
    async def scenario():
        async with running_server() as (_, port):
            client = await Client.join(port)
            assert client.welcome["gameplay"]["run_speed"] > 0
            assert (await client.state_where(lambda s: True))["you"] is None  # nothing predicted yet
            await client.send(moves=[[n, 0, 1, 0, 0] for n in range(5)])
            you = (await client.state_where(lambda s: s["you"] and s["you"]["done"] == 4))["you"]
            assert len(you["at"]) == 6

    asyncio.run(scenario())


def test_lan_discovery_reports_live_stats():
    async def scenario():
        udp = _free_port(socket.SOCK_DGRAM)
        async with running_server() as (game, port):
            player = await Client.join(port, "Ann")
            task = asyncio.create_task(lan_discovery_server("Test Arena", port, udp, game.get_public_stats))
            await asyncio.sleep(0.05)
            info = await lan_discovery_query("127.0.0.1", udp, timeout=2.0)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await player.leave()
            return port, info

    port, info = asyncio.run(scenario())
    assert info["name"] == "Test Arena" and info["tcp_port"] == port
    assert info["stats"]["players"]["humans"] == 1


def test_server_program_starts_serves_and_stops_cleanly(tmp_path):
    port, udp = _free_port(), _free_port(socket.SOCK_DGRAM)
    config = tmp_path / "server.json"
    config.write_text(json.dumps(_config(port=port, lan_discovery_port=udp)))
    proc = subprocess.Popen(
        [sys.executable, "server.py", "--config", str(config)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        async def join():
            for _ in range(100):
                try:
                    client = await Client.join(port)
                    break
                except ConnectionRefusedError:
                    await asyncio.sleep(0.1)
            await client.state_where(lambda s: s["players"])
            await client.leave()

        asyncio.run(asyncio.wait_for(join(), 20))
        proc.send_signal(signal.SIGTERM)
        output, _ = proc.communicate(timeout=10)
    finally:
        proc.kill()
    assert proc.returncode == 0, output
    assert "Traceback" not in output, output


def test_server_tells_clients_which_arena_to_load(monkeypatch):
    monkeypatch.chdir(ROOT)
    from client import arena_from_server

    async def scenario():
        async with running_server() as (_, port):
            return await asyncio.to_thread(arena_from_server, "127.0.0.1", port)

    assert asyncio.run(scenario()) == ("configs/maps/reactor.json", "night")


@pytest.mark.parametrize("name", ["../../secrets", "/etc/passwd", "no_such_arena", None, ["reactor"]])
def test_client_only_loads_arenas_it_has(monkeypatch, name):
    monkeypatch.chdir(ROOT)
    from client import arena_from_server

    async def scenario():
        async def answer(reader, writer):
            await reader.readline()
            await send_json(writer, {"type": "info", "map": name, "theme": name})
            writer.close()

        async with await asyncio.start_server(answer, "127.0.0.1", 0) as fake:
            port = fake.sockets[0].getsockname()[1]
            return await asyncio.to_thread(arena_from_server, "127.0.0.1", port)

    arena, theme = asyncio.run(scenario())
    assert arena is None and (theme is None or theme == "no_such_arena")


def test_a_client_that_stops_listening_does_not_stop_the_game(monkeypatch):
    """As a phone does that loses coverage. It is dropped after a while."""
    monkeypatch.setattr("common.link.Link.GIVE_UP", 1.5)

    async def scenario():
        async with running_server() as (game, port):
            player = await Client.join(port, "Ann")
            stuck = [await Client.join(port, "Phone"), await Client.join(port, "Watcher", spectator=True)]
            for client in stuck:
                client.writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
                client.reader._transport.pause_reading()
            for w in [*game.clients.values(), *game.spectator_clients]:
                w.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            longest, last, end = 0.0, time.monotonic(), time.monotonic() + 30.0
            while (len(game.clients) > 1 or game.spectator_clients) and time.monotonic() < end:
                await player.state_where(lambda s: True)
                longest, last = max(longest, time.monotonic() - last), time.monotonic()
            assert longest < 0.5 and list(game.clients) == [player.pid] and not game.spectator_clients
            assert list(game.gs.players) == [player.pid]
            await player.leave()
            for client in stuck:
                client.writer.close()

    asyncio.run(scenario())


def test_updates_can_be_packed():
    async def scenario():
        async with running_server() as (game, port):
            plain, packed = await Client.join(port, "Ann"), await Client.join(port, "Phone", packed=True)
            assert packed.welcome["gameplay"] == plain.welcome["gameplay"]
            links = {link.name: link for link in game.links.values()}
            for client in (plain, packed):
                await client.state_where(lambda s: len(s["players"]) == 2)
            for link in links.values():
                link._start_counting()
            for client in (plain, packed):
                until = time.time() + 1.0
                assert client.me(await client.state_where(lambda s: s["time"] > until))["alive"]
            assert links["'Phone'"]._bytes * 5 < links["'Ann'"]._bytes
            await plain.leave()
            await packed.leave()

    asyncio.run(scenario())


def test_a_slow_connection_brings_fewer_updates_and_not_old_ones(capsys):
    """The client here reads nothing for a while, and what was under way by then is all that is old."""
    async def scenario():
        async with running_server() as (game, port):
            client = await Client.join(port, "Phone", packed=True)
            snap = await client.state_where(lambda s: True)
            await send_json(client.writer, {"type": "input", "seen": snap["time"], "data": {}, "pulled": [[1.25, 7, 0.4], "x", [None, 1, 2]]})
            await asyncio.sleep(1.5)
            waiting = []
            while not waiting or time.time() - waiting[-1] > 0.6:  # one is sent every second, to see if the client is still there
                waiting.append((await client.state_where(lambda s: True))["time"])
            assert 10 <= sum(t < snap["time"] + 0.9 for t in waiting) <= 20 and len(waiting) <= 22
            await send_json(client.writer, {"type": "input", "seen": waiting[-1], "data": {}})
            asked = time.time()
            await client.state_where(lambda s: s["time"] > asked, timeout=0.5)
            (link,) = game.links.values()
            assert link._skipped >= 15
            link._noted -= 60
            await client.state_where(lambda s: s["time"] > asked + 0.1)
            await client.leave()

    asyncio.run(scenario())
    said = capsys.readouterr().out
    assert "'Phone' was pulled back 1.2 m at (" in said and "7 moves without an answer, last update 400 ms before" in said
    assert "pulled back 1x, at most 1.2 m" in said


def test_a_client_that_falls_silent_is_dropped(monkeypatch):
    """Little is sent to it, so it could take very long until the connection counts as lost."""
    monkeypatch.setattr(Link, "SILENCE", 0.5)

    async def scenario():
        async with running_server() as (game, port):
            old, new = await Client.join(port, "Old"), await Client.join(port, "New", packed=True)
            await send_json(new.writer, {"type": "input", "seen": (await new.state_where(lambda s: True))["time"], "data": {}})
            await old.state_where(lambda s: [p["name"] for p in s["players"]] == ["Old"] and new.pid not in game.clients)
            await old.leave()

    asyncio.run(scenario())
