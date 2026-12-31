"""The server as it is packed for Windows."""
import importlib.util
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from game.commander.policy import learned

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(ROOT / "tools"))
start = _load(ROOT / "tools" / "windows_server" / "start_server.py")
pack = _load(ROOT / "tools" / "make_windows_server.py")


def test_everything_it_needs_is_packed(tmp_path):
    for path, inside in pack.game_files():
        (tmp_path / inside).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / inside).write_bytes(path.read_bytes())
    for path in (*learned(True).values(), *(ROOT / "configs" / "maps").glob("*.json")):
        assert (tmp_path / path.relative_to(ROOT)).exists(), path
    assert "--map wormhole" in (pack.PARTS / "Start Server.bat").read_text()
    # It runs from there alone, and says where to connect.
    (tmp_path / "configs" / "defaults.json").write_text(re.sub(r'"port": \d+', '"port": 50493', (tmp_path / "configs" / "defaults.json").read_text()))
    proc = subprocess.Popen([sys.executable, "-B", "start_server.py", "--map", "wormhole", "crossroads", "--commanders", "learned", "--no-discovery"], cwd=tmp_path,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = tmp_path.parent / "server-log.txt"
    try:
        end = time.monotonic() + 60
        while time.monotonic() < end and proc.poll() is None and not (log.exists() and "listening on :50493" in log.read_text()):
            time.sleep(0.2)
        time.sleep(1.0)
        proc.send_signal(signal.SIGTERM)
        shown, _ = proc.communicate(timeout=20)
    finally:
        proc.kill()
    told = log.read_text()
    assert proc.returncode == 0 and "Traceback" not in told and "[pace]" not in shown, shown + told
    assert "Laser Tag is running" in shown and "Next arena: Wormhole" in shown and "BotR1" not in shown
    assert all(any(name in line for name in learned(True)) for line in told.splitlines() if "[commander]" in line) and "[commander]" in told


@pytest.mark.parametrize("line, shown", [
    ("[join] pid=11 name=Ann team=RED", "Ann joined the red team"), ("[join] bot pid=3 name=Sprocket team=RED", None), ("[leave] pid=11 name=Ann", "Ann left"), ("[leave] bot pid=3 name=BotB12", None),
    ("[match] on to bearpit", "Next arena: Bearpit"), ("[task:game_loop] crashed: ValueError('x')", "Something went wrong: ValueError('x')"), ("[net] 'Ann': 30 updates/s", None), ("", None),
])
def test_the_window_shows_what_people_want_to_know(line, shown):
    assert start.in_plain_words(line) == shown


def test_the_log_has_everything():
    file, window = io.StringIO(), io.StringIO()
    log = start.Log(file, window)
    print("[net] a\n[match] on", end="", file=log)
    print(" to reactor", file=log)
    assert [line[9:] for line in file.getvalue().splitlines()] == ["[net] a", "[match] on to reactor"] and window.getvalue().endswith("Next arena: Reactor\n")


def test_it_says_where_to_connect():
    said = start.where_to_connect(50007, ["100.92.1.2", "192.168.1.20", "10.0.0.5"])
    assert "Server address   192.168.1.20" in said and "try 10.0.0.5" in said and "Tailscale: 100.92.1.2" in said
    assert "Connect it to the Wi-Fi" in start.where_to_connect(50007, ["100.92.1.2"])


def test_it_says_whether_the_computer_keeps_up(monkeypatch):
    clock, window = [0.0], io.StringIO()
    monkeypatch.setattr(start.time, "perf_counter", lambda: clock[0])
    pace = start.Pace(start.Log(io.StringIO(), window), 60.0)
    for gap in (1 / 60, 1 / 60, 1 / 30, 1 / 60):
        for _ in range(int(20 / gap) + 1):
            clock[0] += gap
            pace.step()
    said = window.getvalue().splitlines()
    assert ["well" in x for x in said] == [True, False, True] and "30 steps a second instead of 60" in said[1]


def test_a_second_one_says_that_it_is_running_already(tmp_path):
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
        s.listen()
        config = json.loads((ROOT / "configs" / "defaults.json").read_text())
        config["server"]["port"] = s.getsockname()[1]
        (tmp_path / "config.json").write_text(json.dumps(config))
        (tmp_path / "game").mkdir()
        (tmp_path / "game" / "start_server.py").write_text((pack.PARTS / "start_server.py").read_text())
        done = subprocess.run([sys.executable, "-B", str(tmp_path / "game" / "start_server.py"), "--config", str(tmp_path / "config.json"), "--no-discovery"], cwd=ROOT,
                              env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "already running in another window" in done.stdout and "Laser Tag is running" not in done.stdout, done.stdout
