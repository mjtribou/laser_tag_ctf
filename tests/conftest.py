import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TICK_DT = 1.0 / 60.0


class Clock:
    """Controllable replacement for time.time()."""

    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch):
    clk = Clock()
    monkeypatch.setattr("time.time", clk)
    return clk


@pytest.fixture
def make_server(clock, monkeypatch):
    """Build a headless server without bots; override sections via kwargs."""
    monkeypatch.chdir(ROOT)
    from server import LaserTagServer

    base = json.loads((ROOT / "configs" / "defaults.json").read_text())

    def _make(server=None, gameplay=None, bots=0, map_file="tests/maps/ai_test.json"):
        cfg = copy.deepcopy(base)
        cfg["map"]["file"] = map_file
        cfg["server"]["bot"].update(fill=bots > 0, per_team_target=bots, skill={})  # all perfect, unless asked otherwise
        cfg["server"].update(server or {})
        cfg["gameplay"].update(hits_to_tag=1, rapid_fire_rate_hz=10.0)  # most tests are about where shots go; see test_hits.py for more
        cfg["gameplay"].update(gameplay or {})
        return LaserTagServer(cfg)

    return _make


@pytest.fixture
def run_ticks(clock):
    def _run(server, seconds, each_tick=None):
        for _ in range(int(round(seconds / TICK_DT))):
            if each_tick is not None:
                each_tick()
            server.tick(clock.t, TICK_DT)
            clock.t += TICK_DT

    return _run


@pytest.fixture
def place(run_ticks):
    """Put a player at (x, y) on the ai_test floor, facing ``yaw`` degrees, and let them settle."""

    def _place(server, pid, x, y, yaw=0.0, settle=0.1):
        player = server.gs.players[pid]
        server.move_player(pid, x, y, 1.9)
        player.vx = player.vy = player.vz = 0.0
        server.inputs[pid] = {"yaw": yaw}
        run_ticks(server, settle)
        return player

    return _place


@pytest.fixture(autouse=True)
def _bots_start_knowing_nothing():
    """What a team has seen is shared between its bots, but not between tests."""
    from game.bot_ai import forget_all_enemies

    forget_all_enemies()
