"""The real client in a virtual display: connects, plays and draws the world."""
import json
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="needs xvfb-run (apt install xvfb)"),
]


def _wait_for_port(port, server, seconds=15.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end and server.poll() is None:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.1)
    raise AssertionError("server did not start")


def _run_client(tmp_path):
    with socket.socket() as a, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as b:
        a.bind(("127.0.0.1", 0))
        b.bind(("127.0.0.1", 0))
        port, udp = a.getsockname()[1], b.getsockname()[1]
    cfg = json.loads((ROOT / "configs" / "defaults.json").read_text())
    cfg["map"]["file"] = "tests/maps/ai_test.json"
    cfg["server"]["bot"]["fill"] = False
    # Zero captures to win ends the match at once, so the banner shows throughout.
    cfg["server"].update(port=port, lan_discovery_port=udp, captures_to_win=0, match_restart_seconds=600)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))

    with open(tmp_path / "server.log", "w") as log:
        server = subprocess.Popen(
            [sys.executable, "server.py", "--config", str(config)], cwd=ROOT, stdout=log, stderr=log
        )
        try:
            _wait_for_port(port, server)
            client = subprocess.run(
                ["xvfb-run", "-a", sys.executable, "tests/client_smoke_driver.py", str(port), str(config)],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=70,
            )
        finally:
            server.kill()
            server.wait()
    result = [line for line in client.stdout.splitlines() if line.startswith("RESULT ")]
    assert result, client.stdout[-3000:]
    return json.loads(result[0][len("RESULT "):])


def _mean(pixels):
    return [statistics.mean(p[i] for p in pixels) for i in range(3)]


def _spread(pixels):
    return statistics.pstdev(sum(p) / 3 for p in pixels)


def test_client_connects_plays_and_draws_the_world(tmp_path):
    seen = _run_client(tmp_path)

    assert seen["connected"]
    assert seen["moved_while_walking"]
    assert seen["predicting"] and seen["view_error"] < 0.05
    assert seen["fired"]
    assert seen["blaster_shown"] and seen["tracers_from_muzzle"] and seen["tracers_cleared"]
    # Each shot is drawn once, at once, and ends where the server decided that it did.
    assert seen["drawn_before_server_knew"]
    assert seen["shots_drawn"] == seen["shots_decided"] > 5  # fewer on a busy computer
    assert sorted(seen["tracer_errors"])[-3] < 0.6, seen["tracer_errors"]

    assert "TEAM WINS" in seen["banner"] and "Next match in" in seen["banner"]
    assert "Smoke" in seen["scoreboard"]
    assert ("MMR" in seen["scoreboard"]) != ("MMR" in seen["scoreboard_switched"])
    assert seen["scoreboard_hides"]
    assert seen["still_in_menu"] and seen["set_at_once"] and seen["menu_closed"]

    assert seen["chunks"] == 30
    red, blue = _mean(seen["red_floor"]), _mean(seen["blue_floor"])
    # Compare the sides with each other, since the theme's light colours both.
    assert red[0] / red[2] > 1.15 * blue[0] / blue[2], f"sides are not tinted: {red} {blue}"
    assert any(r > 0.5 and r > 3 * b for r, _, b in seen["block_wall"]), "no red trim on the red side"
    # Untextured or unlit surfaces draw as one flat colour.
    assert _spread(seen["red_floor"]) > 0.004, "floor has no texture"
    assert _spread(seen["block_wall"]) > 0.01, "blocks have no texture"


@pytest.mark.timeout(240)  # it takes over a minute, and longer on a busy computer
def test_the_client_goes_on_to_the_next_arena_with_the_server(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = json.loads((ROOT / "configs" / "defaults.json").read_text())
    cfg["server"].update(port=port, lan_discovery_port=0, match_restart_seconds=1)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    with open(tmp_path / "server.log", "w") as log:
        server = subprocess.Popen(
            [sys.executable, "tests/hasty_server.py", "--config", str(config), "--map", "crossroads", "bearpit", "wormhole"], cwd=ROOT, stdout=log, stderr=log
        )
        try:
            _wait_for_port(port, server)
            client = subprocess.run(
                ["xvfb-run", "-a", sys.executable, "tests/client_follow_driver.py", str(port), str(config), "3", str(tmp_path / "seen.jsonl")],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=220,
            )
        finally:
            server.kill()
            server.wait()
    assert client.returncode == 0 and "Traceback" not in client.stdout, client.stdout[-3000:]
    seen = [json.loads(line) for line in (tmp_path / "seen.jsonl").read_text().splitlines()]
    arenas = ["crossroads", "bearpit", "wormhole"]
    first = arenas.index(seen[0]["arena"])
    assert [s["arena"] for s in seen] == [arenas[(first + i) % 3] for i in range(3)], "one after the other, without missing any"
    assert len({s["theme"] for s in seen}) == 3
    assert all(s["pid"] is not None and s["players"] >= 9 for s in seen)
