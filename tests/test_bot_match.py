"""Bots playing full matches, simulated faster than real time."""
import math
import random
import statistics
import time
from pathlib import Path

import pytest

from conftest import TICK_DT

pytestmark = pytest.mark.slow
real_clock = time.perf_counter


ROOT = Path(__file__).resolve().parents[1]
MAPS = sorted((ROOT / "configs" / "maps").glob("*.json")) + [ROOT / "tests" / "maps" / "csg_showcase.json"]


@pytest.mark.parametrize("path", MAPS, ids=lambda p: p.stem)
def test_bots_play_without_errors(make_server, run_ticks, capsys, path):
    random.seed(7)
    server = make_server(bots=4, map_file=str(path), server={"captures_to_win": 100})
    bounds = [0.5 * b + 5.0 for b in server.mapdata.bounds]
    travelled, free = {}, {}  # metres, and seconds in which they could walk

    def check():
        for pid, p in server.gs.players.items():
            assert all(math.isfinite(v) for v in (p.x, p.y, p.z, p.vx, p.vy, p.vz))
            if p.alive:
                assert abs(p.x) < bounds[0] and abs(p.y) < bounds[1], f"{p.name} left the map"
                travelled[pid] = travelled.get(pid, 0.0) + math.hypot(p.vx, p.vy) * TICK_DT
                free[pid] = free.get(pid, 0.0) + (0.0 if server.game_mode.frozen(pid) else TICK_DT)

    run_ticks(server, 60.0, check)
    players = list(server.gs.players.values())
    assert "error" not in capsys.readouterr().out.lower()
    assert len(players) == 8
    if server.mapdata.capture_points:  # whoever is out stays out for the round, and some wait for the enemy
        assert all(travelled[pid] > 0.5 * free[pid] for pid in free), (travelled, free)
    else:
        assert min(travelled.values()) > 50.0
    # Nobody comes back within a round, and it takes them longer to meet where the flags are beside the bases.
    assert sum(p.tags for p in players) > (1 if server.mapdata.flags_at_home else 3 if server.mapdata.capture_points else 5)
    falls = sum(1 for event in server.killfeed if event["cause"] == "fall")
    assert falls <= 2, "bots keep falling off"


def test_bots_play_for_the_flag(make_server, run_ticks):
    random.seed(3)
    server = make_server(bots=5, server={"captures_to_win": 100})
    pickups, holder = 0, None

    def check():
        nonlocal pickups, holder
        now_held = next(iter(server.gs.flags.values())).carried_by
        pickups += now_held is not None and now_held != holder
        holder = now_held

    run_ticks(server, 90.0, check)
    assert pickups >= 2  # usually 4 to 7, as the flag is away for a while after a capture


def test_tick_time_leaves_headroom(make_server, run_ticks):
    random.seed(7)
    server = make_server(bots=5)
    run_ticks(server, 2.0)
    times = []
    tick = server.tick

    def timed(t0, dt):
        start = real_clock()
        tick(t0, dt)
        times.append(real_clock() - start)

    server.tick = timed
    run_ticks(server, 10.0)
    # Typical is about 2 ms. The bound is loose so a busy machine still passes.
    assert statistics.median(times) < 0.5 * TICK_DT
