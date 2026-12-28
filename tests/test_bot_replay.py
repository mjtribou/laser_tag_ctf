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
        assert len(player["pos"]) == replay["frames"] == len(replay["flag"])
    page = tmp_path / "replay.html"
    bot_replay.write_page(replay, page)
    text = page.read_text(encoding="utf-8")
    assert "/*REPLAY*/null" not in text
    start = text.index("const R = ") + len("const R = ")
    assert json.JSONDecoder().raw_decode(text[start:])[0]["frames"] == replay["frames"]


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
