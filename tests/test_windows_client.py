"""The desktop game as it is packed for Windows."""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from tests.test_client_smoke import _wait_for_port

import make_windows_client as pack


def test_only_what_the_game_needs_of_panda3d():
    for name in pack.NEEDED | {"direct/showbase/ShowBase.py", "pandac/PandaModules.py", "panda3d/MSVCP140.dll", "panda3d/cgGL.dll", "panda3d/direct.cp313-win_amd64.pyd"}:
        assert pack.wanted(name), name
    for name in ("panda3d/avcodec-55.dll", "panda3d_tools/pview.exe", "deploy_libs/python313.dll", "pandac/input/libp3gobj.in"):
        assert not pack.wanted(name), name


def test_servers_for_the_list():
    assert pack.known_server("Game night=192.168.1.20:50007") == {"host": "192.168.1.20", "port": 50007, "label": "Game night"}
    assert pack.known_server("example.org:1") == {"host": "example.org", "port": 1}
    with pytest.raises(Exception, match="NAME=HOST:PORT"):
        pack.known_server("example.org")


def test_nothing_private_is_packed():
    names = {inside for _, inside in pack.game_files()}
    assert not {n for n in names if "client_state" in n or "known_servers" in n or n.startswith(("replays", "tests", "training", "android"))}
    assert {"client.py", "config/engine.json", "configs/themes.json", "configs/maps/wormhole.json", "models/grenade.glb", "sounds/sounds.json"} <= names
    bat = (pack.PARTS / "Play Laser Tag.bat").read_text()
    assert "--host" not in bat


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="needs xvfb-run (apt install xvfb)")
def test_it_plays_with_nothing_but_the_packed_files(tmp_path):
    for path, inside in pack.game_files():
        (tmp_path / inside).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / inside).write_bytes(path.read_bytes())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = json.loads((ROOT / "configs" / "defaults.json").read_text())
    config["server"].update(port=port, lan_discovery_port=0)
    (tmp_path / "server.json").write_text(json.dumps(config))
    settings = (tmp_path / "configs" / "client_settings.json").read_text()
    (tmp_path / "configs" / "client_settings.json").write_text(re.sub(r"1280,\s*720", "320, 180", settings))
    log = tmp_path / "log.txt"
    server = subprocess.Popen([sys.executable, "server.py", "--config", str(tmp_path / "server.json"), "--map", "crossroads"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    client = None
    try:
        _wait_for_port(port, server)
        with log.open("w") as out:
            client = subprocess.Popen(["xvfb-run", "-a", sys.executable, "-B", "-u", "client.py", "--host", "127.0.0.1", "--port", str(port)], cwd=tmp_path, stdout=out, stderr=out,
                                      start_new_session=True, env={**os.environ, "ALSOFT_DRIVERS": "null"})
            end = time.monotonic() + 40
            while time.monotonic() < end and client.poll() is None and "[net] connected" not in log.read_text():
                time.sleep(0.2)
            time.sleep(4.0)
            alive = client.poll() is None
    finally:
        server.kill()
        server.wait()
        if client is not None:
            os.killpg(client.pid, signal.SIGTERM)
            client.wait()
    told = log.read_text()
    assert alive and "[net] connected" in told, told[-3000:]
    assert not re.search(r"Traceback|Could not|failed|not find|No such file", told), told[-3000:]
