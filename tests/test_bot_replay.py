import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bot_replay

SCENARIOS = sorted(p.stem for p in (ROOT / "configs" / "scenarios").glob("*.json"))


def _jobs(replay, name, seconds):
    """Return the jobs a player held during the first ``seconds``."""
    player = next(p for p in replay["players"].values() if p["name"] == name)
    return {plan["job"] for frame, plan in player["plans"] if frame <= seconds * replay["fps"]}


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenarios_run_and_make_a_page(name, tmp_path):
    scenario = {**bot_replay.load_scenario(name), "seconds": 2}
    replay = bot_replay.record(scenario=scenario)
    assert replay["errors"] == [] and replay["about"]
    assert len(replay["players"]) == len(scenario["players"])
    for spec, player in zip(scenario["players"], replay["players"].values()):
        x, y = player["pos"][0][:2]
        assert abs(x - spec["x"]) < 0.5 and abs(y - spec["y"]) < 0.5
        assert len(player["pos"]) == replay["frames"] == len(replay["flags"][0])
    bot_replay.save(replay, tmp_path, name, code="abc")
    entry, = bot_replay.refresh(tmp_path)
    assert (entry["name"], entry["kind"], entry["code"]) == (name, "scenario", "abc")
    assert _read(tmp_path / f"{name}.js") == json.loads(json.dumps(replay))


def _read(path):
    """Return the data in a replay file, as the page sees it."""
    summary, call = path.read_text(encoding="utf-8").splitlines()
    assert summary.startswith("//") and call.startswith(f'loadReplay("{path.stem}",') and call.endswith(");")
    return json.loads(call[call.index(",") + 1 : -2])


def _replay(**changes):
    players = {"1": {"team": 0}, "2": {"team": 1}}
    events = [[1.0, "pickup", 1, None], [2.0, "capture", 1, None], [3.0, "capture", 2, None], [4.0, "capture", 1, None]]
    return {"title": "Test", "about": "", "fps": 15, "frames": 900, "players": players, "events": events, **changes}


def test_the_list_shows_every_replay_and_who_won(tmp_path):
    bot_replay.save(_replay(kind="match"), tmp_path, "b match/../x", code="abc")
    bot_replay.save(_replay(kind="scenario"), tmp_path, "a", code="abc")
    entries = bot_replay.refresh(tmp_path)
    assert [e["name"] for e in entries] == ["b_match_.._x", "a"]
    assert entries[0]["captures"] == [2, 1] and entries[0]["seconds"] == 60
    text = (tmp_path / "list.js").read_text()
    assert json.loads(text[len("listReplays("):-3]) == entries
    assert not list(tmp_path.glob("*.part"))
    # A replay that has been deleted leaves the list.
    (tmp_path / "a.js").unlink()
    assert len(bot_replay.refresh(tmp_path)) == 1


def test_old_single_pages_are_moved_into_the_list(tmp_path):
    old = _replay()
    (tmp_path / "old_one.html").write_text(f"<script>\nconst R = {json.dumps(old)};\nconst $ = 1;</script>")
    (tmp_path / "notes.html").write_text("<p>Not a replay</p>")
    entry, = bot_replay.refresh(tmp_path)
    assert entry["name"] == "old_one" and entry["code"] == "" and _read(tmp_path / "old_one.js") == old
    assert not (tmp_path / "old_one.html").exists() and (tmp_path / "notes.html").exists()
    assert len(bot_replay.refresh(tmp_path)) == 1  # the page itself is not taken for one


def test_the_page_understands_what_the_tool_writes():
    page = (ROOT / "tools" / "bot_replay.html").read_text(encoding="utf-8")
    assert f"const FORMAT = {bot_replay.FORMAT};" in page
    for name in ("listReplays", "loadReplay"):
        assert f"window.{name} = " in page


def test_shots_falls_and_launches_are_recorded(tmp_path):
    replay = bot_replay.record("skyline", seconds=12, seed=1)
    assert replay["shots"] and all(len(shot) == 7 and shot[6] in (0, 1) for shot in replay["shots"])
    assert {kind for _, kind, *_ in replay["effects"]} <= {"launch", "portal"} and replay["effects"]
    assert all((kind == "fall") == (who is None) for _, kind, who, *_ in replay["events"] if kind in ("tag", "fall"))


def test_same_seed_gives_the_same_match():
    first, second = (bot_replay.record(seconds=4, seed=5, per_team=2) for _ in range(2))
    assert json.dumps(first) == json.dumps(second)


@pytest.mark.slow
def test_bots_do_their_flag_jobs():
    fetch = bot_replay.record(scenario=bot_replay.load_scenario("loose_flag"))
    assert "get_flag" in _jobs(fetch, "R1", 1) and "get_flag" in _jobs(fetch, "R2", 1)
    assert "get_flag" not in _jobs(fetch, "R3", 1)
    assert fetch["counts"].get("pickup", 0) >= 1

    escort = bot_replay.record(scenario=bot_replay.load_scenario("escort_home"))
    assert "return_flag" in _jobs(escort, "R1", 1)
    assert "escort_carrier" in _jobs(escort, "R2", 1) and "chase_carrier" in _jobs(escort, "B1", 1)
