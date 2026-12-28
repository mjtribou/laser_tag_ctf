"""Replays of matches played in rounds."""
import sys

import pytest

sys.path.insert(0, "tools")
import bot_replay


@pytest.fixture(scope="module")
def replay():
    return bot_replay.record("crossroads", seconds=75, seed=2, red="Comet", blue="Warden")


def test_rounds_are_recorded(replay):
    phases = [phase for _, _, phase, *_ in replay["rounds"]]
    assert phases[:3] == ["ready", "live", "over"]
    over = [r for r in replay["rounds"] if r[2] == "over"]
    ends = [e for e in replay["events"] if e[1] == "round"]
    assert len(over) == len(ends) == replay["counts"]["rounds"] >= 1
    won = [sum(e[4] == team for e in ends) for team in (0, 1)]
    assert replay["rounds"][-1][3:5] == won
    assert bot_replay._summary(replay, "x", 0, "")["captures"] == won


def test_putting_the_flag_back_is_not_a_capture(replay):
    captures = sum(e[1] == "round" and e[5] == "capture" for e in replay["events"])
    assert replay["counts"].get("capture", 0) == captures


def test_the_capture_points_are_on_the_map(replay):
    assert replay["map"]["points"] == [(0, 48), (0, -48)] and len(replay["flags"]) == 2
    assert all("Place" not in plan["order"] and plan["order"] for p in replay["players"].values() for _, plan in p["plans"][5:])
