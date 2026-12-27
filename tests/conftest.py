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

    def _make(server=None, gameplay=None, bots=0):
        cfg = copy.deepcopy(base)
        cfg["map"]["file"] = "configs/maps/arena_demo.json"
        cfg["server"]["bot"].update(fill=bots > 0, per_team_target=bots)
        cfg["server"].update(server or {})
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
