"""The desktop client's menu: what it remembers, and a walk through the real one in a virtual display."""
import json
import shutil
import subprocess
import sys

import pytest

from menu import memory
from menu.app import people_in, split_address
from tests.test_client_smoke import ROOT, _wait_for_port
from tests.test_ladder_lobby import free_ports


@pytest.fixture
def file(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "STATE_FILE", str(tmp_path / "state.json"))
    return tmp_path / "state.json"


def test_what_a_player_sets_goes_on_top_of_the_usual_settings(file):
    usual = {"controls": {"fov": 85, "invert_y": False}, "audio": {"music": 0.6}}
    memory.remember("name", "Ann")
    choices, heard = memory.Choices(usual), []
    choices.watchers.append(lambda *what: heard.append(what))
    choices.set("controls.fov", 100)
    choices.set("video.fullscreen", True)
    choices.set("audio.music", 0.3, keep=False)  # the slider still moves
    assert heard == [("controls.fov", 100), ("video.fullscreen", True), ("audio.music", 0.3)]
    assert choices.get("controls.fov") == 100 and choices.get("controls.invert_y") is False and choices.get("no.such", 5) == 5
    again = memory.Choices(usual).settings()
    assert again == {"controls": {"fov": 100, "invert_y": False}, "audio": {"music": 0.6}, "video": {"fullscreen": True}}
    assert usual["controls"]["fov"] == 85 and memory.recall("name") == "Ann"


def test_a_spoilt_file_is_the_same_as_none(file):
    file.write_text("{not json")
    assert memory.recall("name", "?") == "?"
    memory.remember("name", "Ann")
    memory.remember("ladder", ["a", 1])
    memory.remember("ladder", None)
    assert json.loads(file.read_text()) == {"name": "Ann"}


def test_addresses_may_have_a_port_in_them():
    assert split_address(" my.server:50009 ", 50007) == ("my.server", 50009)
    assert split_address("192.168.1.20", 50007) == ("192.168.1.20", 50007)
    assert split_address("[fd00::1]", 50007) == ("fd00::1", 50007) and split_address("", 5) == ("", 5)


def test_what_is_said_about_a_server():
    def said(people, robots, online=True):
        return people_in({"online": online, "info": {"players": {"humans": people, "bots": robots}}})

    assert said(0, 10) == "10 robots are playing" and said(1, 9) == "1 person is playing, with 9 robots" and said(3, 0) == "3 people are playing"
    assert said(0, 0) == "nobody is playing" and said(1, 1, False) == "does not answer" and people_in({"online": True, "info": {"players": 3}}) == "is there"


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="needs xvfb-run (apt install xvfb)")
def test_a_walk_through_the_menu_and_a_match_on_the_ladder(tmp_path):
    (server, ladder), programs = free_ports(2), []
    cfg = json.loads((ROOT / "configs" / "defaults.json").read_text())
    cfg["server"].update(port=server, lan_discovery_port=0)
    cfg["map"]["file"] = "tests/maps/ai_test.json"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with open(tmp_path / "log.txt", "w") as log:
        try:
            for command in (["tests/quick_lobby.py", str(ladder), str(tmp_path / "players.db")], ["server.py", "--config", str(tmp_path / "config.json")]):
                programs.append(subprocess.Popen([sys.executable, *command], cwd=ROOT, stdout=log, stderr=log))
            for port, program in zip((ladder, server), programs):
                _wait_for_port(port, program)
            walk = subprocess.run(["xvfb-run", "-a", sys.executable, "tests/client_menu_driver.py", str(server), str(ladder), str(tmp_path)],
                                  cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=170)
        finally:
            for program in programs:
                program.kill()
                program.wait()
    result = [line for line in walk.stdout.splitlines() if line.startswith("RESULT ")]
    assert result, walk.stdout[-3000:]
    seen = json.loads(result[0][len("RESULT "):])
    assert seen.pop("look_kept") == {"type": "crown", "skin": "circuit", "blaster_skin": "lightning", "blaster": "white", "wheels": "bee"}
    assert seen.pop("settings_kept") == {"controls.invert_y": True, "audio.muted": True}
    assert seen.pop("wanted") == {"host": "127.0.0.1", "port": server, "spectator": False}
    assert seen.pop("gone")
    assert len(seen.pop("code_kept")) == 19
    assert all(seen.values()), (seen, (tmp_path / "match.log").read_text()[-2000:] if (tmp_path / "match.log").exists() else "")
