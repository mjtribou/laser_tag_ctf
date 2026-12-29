"""A server that plays each match on another arena."""
import asyncio
import itertools
import json
import socket
from types import SimpleNamespace

import pytest

import server as game_server


async def _say(port, message):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write((json.dumps(message) + "\n").encode())
    return json.loads(await asyncio.wait_for(reader.readline(), 10)), reader, writer


async def _until(test, seconds=60.0):
    for _ in range(int(seconds / 0.05)):
        if test():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("it took too long")


def test_players_go_on_to_the_next_arena(tmp_path, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = json.loads(open("configs/defaults.json").read())
    cfg["server"].update(port=port, lan_discovery_port=0, match_restart_seconds=0.2)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    args = SimpleNamespace(config=str(tmp_path / "config.json"), commanders=None)
    made = []
    make = game_server.LaserTagServer.__init__

    def note(self, *a, **k):
        make(self, *a, **k)
        made.append(self)

    monkeypatch.setattr(game_server.LaserTagServer, "__init__", note)

    async def evening():
        for number, (arena, theme) in enumerate((("crossroads", "dawn"), ("bearpit", "aurora")), 1):
            serving = asyncio.create_task(game_server.main_async(args, game_server.arena_file(arena), only=False, theme=theme))
            await _until(lambda: len(made) == number)
            await asyncio.sleep(0.2)
            about = (await _say(port, {"type": "info"}))[0]
            assert (about["map"], about["theme"]) == (arena, theme)
            welcome, reader, writer = await _say(port, {"type": "hello", "name": "me"})
            assert welcome["type"] == "welcome" and welcome["pid"] is not None
            idle = await asyncio.open_connection("127.0.0.1", port)  # someone who never says a word does not hold things up
            await asyncio.sleep(0.2)
            assert not serving.done()
            made[-1].match_over = True
            assert await asyncio.wait_for(serving, 10) is False, "there is more to come"
            while await asyncio.wait_for(reader.readline(), 5):
                pass  # until the server has hung up
            writer.close()
            idle[1].close()

    asyncio.run(evening())


def test_an_arena_has_to_exist():
    assert game_server.arena_file("wormhole") == "configs/maps/wormhole.json"
    with pytest.raises(SystemExit, match="wormhole"):
        game_server.arena_file("nowhere")


@pytest.mark.parametrize("arenas, themes", [(5, 4), (4, 4), (2, 4), (1, 3), (6, 4)])
def test_every_arena_gets_every_lighting(arenas, themes):
    seen = list(itertools.islice(game_server.programme(list(range(arenas)), list("abcdefg"[:themes])), 60))
    assert len(set(seen[: arenas * themes])) == arenas * themes
    for (arena, theme), (next_arena, next_theme) in zip(seen, seen[1:]):
        assert next_arena == (arena + 1) % arenas and (next_theme != theme)
