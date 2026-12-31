import json
from pathlib import Path

import pytest

from game.bot_names import BotNames, read_names
from game.commander.policy import learned
from game.commander.point_scripted import POINT_PERSONALITIES
from game.commander.scripted import PERSONALITIES
from game.constants import TEAM_BLUE, TEAM_RED

ROOT, CATALOGUE = Path(__file__).resolve().parents[1], "configs/bot_names.json"


def _teams(server):
    out = {TEAM_RED: [0, 0], TEAM_BLUE: [0, 0]}  # [humans, bots]
    for p in server.gs.players.values():
        out[p.team][1 if p.is_bot else 0] += 1
    return out


def test_bots_make_room_for_humans_and_come_back(make_server, run_ticks):
    server = make_server(bots=3)
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [0, 3], TEAM_BLUE: [0, 3]}

    humans = [server.add_player("H1"), server.add_player("H2")]
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [1, 2], TEAM_BLUE: [1, 2]}

    for pid in humans:
        server.remove_player(pid)
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [0, 3], TEAM_BLUE: [0, 3]}


def test_bots_have_names_from_the_catalogue_and_nobody_shares_one(make_server, run_ticks):
    names = read_names(CATALOGUE)
    server = make_server(bots=5)
    server.add_player(names[0].upper())
    seen = set()
    for _ in range(12):
        run_ticks(server, 0.05)
        bots = [p for p in server.gs.players.values() if p.is_bot]
        here = [p.name.casefold() for p in server.gs.players.values()]
        assert len(bots) == 9 and len(set(here)) == 10 and {p.name for p in bots} <= set(names)
        seen |= {p.name for p in bots}
        for p in bots:
            server.remove_player(p.pid)
    assert len(seen) > 30  # not always the same ones


def test_the_catalogue_is_fit_for_the_screen():
    names = read_names(CATALOGUE)
    commanders = {n.casefold() for n in (*PERSONALITIES, *POINT_PERSONALITIES, *learned(), *learned(True))}
    assert len(names) >= 100 and len({n.casefold() for n in names}) == len(names) == len(json.loads((ROOT / CATALOGUE).read_text()))
    assert not any("error" in n.casefold() for n in names)  # or it would look like trouble in the log
    assert max(map(len, names)) <= 18 and not commanders & {n.casefold() for n in names}


@pytest.mark.parametrize("text", [None, "[]", "{", "7", '["", 3, null]'])
def test_without_a_catalogue_bots_have_numbers(tmp_path, text):
    path = tmp_path / "names.json"
    if text is not None:
        path.write_text(text)
    names, taken = BotNames(path), set()
    for _ in range(3):
        taken.add(names.pick(TEAM_BLUE, taken))
    assert taken == {"BotB1", "BotB2", "BotB3"}


def test_bot_names_without_a_catalogue_match_team_and_are_unique(make_server, run_ticks):
    server = make_server(bots=3)
    server.bot_names = BotNames(None)
    run_ticks(server, 0.1)
    pid = server.add_player("H")
    run_ticks(server, 0.1)
    server.remove_player(pid)
    run_ticks(server, 0.1)
    names = [(p.name, p.team) for p in server.gs.players.values()]
    assert len(set(names)) == 6
    assert all(n.startswith("BotR" if t == TEAM_RED else "BotB") for n, t in names)


def test_more_humans_than_target_is_allowed(make_server, run_ticks):
    server = make_server(bots=1)
    for i in range(4):
        server.add_player(f"H{i}")
    run_ticks(server, 0.1)
    assert _teams(server) == {TEAM_RED: [2, 0], TEAM_BLUE: [2, 0]}


def test_no_bot_reinforcements_during_a_live_round(make_server, run_ticks):
    server = make_server(bots=2, server={"rounds": {"ready_seconds": 0.2}}, map_file="configs/maps/crossroads.json")
    human = server.add_player("H")
    run_ticks(server, 0.5)
    assert server.game_mode.phase == "live"
    server.remove_player(human)
    run_ticks(server, 0.05)
    assert len(server.gs.players) == 3
