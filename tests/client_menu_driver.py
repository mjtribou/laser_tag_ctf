"""Goes through the real menu as a player would, and prints what it saw as JSON.

Started by test_client_menu.py inside a virtual display; not a test itself.
Usage: client_menu_driver.py SERVER_PORT LADDER_PORT FOLDER [pictures]
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from panda3d.core import TextNode, getModelPath, loadPrcFileData

loadPrcFileData("", "audio-library-name null\nsync-video false")
getModelPath().prependDirectory(str(ROOT))
server, ladder, folder, pictures = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), len(sys.argv) > 4
import menu.memory as memory

memory.STATE_FILE = str(folder / "state.json")
import client
from menu import app as menu_app

menu_app.LADDER_PORT = ladder
(folder / "known.json").write_text(json.dumps({"servers": [{"host": "127.0.0.1", "port": server, "label": "Here"}, {"host": "127.0.0.1", "port": 9, "label": "Gone"}]}))
choices = memory.Choices(client.load_settings("configs/client_settings.json"))
client.apply_prc_from_settings(choices.settings())
loadPrcFileData("", "win-size 1280 720")
commands = []


def start_match(host, go):
    """Play the match in a process of its own, like the client, but without this file's tricks."""
    import subprocess

    command = [sys.executable, "client.py", "--host", host, "--port", str(go["port"]), "--ticket", go["ticket"]]
    commands.append(command)
    settings = json.loads(Path("configs/client_settings.json").read_text())
    settings["video"]["resolution"] = [320, 180]
    (folder / "settings.json").write_text(json.dumps(settings))
    with open(folder / "match.log", "w") as log:
        return subprocess.Popen([*command, "--settings", str(folder / "settings.json")], stdout=log, stderr=log, env={**os.environ, client.NEXT_SERVER: str(folder / "next.json")})


m = menu_app.MenuApp({"server": {"port": server, "lan_discovery_port": 1}}, choices, "Tester", start_match, known_path=str(folder / "known.json"))
out, shots = {}, 0


def texts():
    """Return everything that can be read."""
    found = []
    for path in m.aspect2d.findAllMatches("**/+TextNode"):
        found.append(path.node().getText())
    for button in m.sheet._widgets:
        try:
            found.append(str(button["text"]))
        except Exception:
            pass
    return [t for t in found if t]


def until(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        m.taskMgr.step()
        if condition():
            return True
    return False


def reads(*what):
    said = "\n".join(texts())
    return all(w in said for w in what)


def press(name):
    button = next((w for w in m.sheet._widgets if "Button" in type(w).__name__ and w["text"] == name), None)
    assert button is not None, (name, texts())
    button["command"]()
    m.taskMgr.step()
    m.taskMgr.step()


def switch(name):
    """Press what is beside some words."""
    widgets = m.sheet._widgets
    i = next(i for i, w in enumerate(widgets) if hasattr(w, "node") and isinstance(w.node(), TextNode) and w.node().getText() == name and "Button" in type(widgets[i + 1]).__name__)
    widgets[i + 1]["command"]()
    m.taskMgr.step()
    m.taskMgr.step()


def picture(name):
    if pictures:
        for _ in range(3):
            m.taskMgr.step()
        m.win.saveScreenshot(str(folder / f"{name}.png"))


out["home"] = until(lambda: reads("LASER TAG", "Here: ") and not reads("does not answer"))
picture("home")
press("Servers")
out["servers"] = reads("Here", "Gone", "does not answer", "Join code")
picture("servers")
press("Add a server")
picture("add")
press("Back")
press("Back")
press("Settings")
picture("settings")
switch("Mouse up looks down")
switch("Sound")
out["settings_kept"] = memory.Choices({}).made
press("Back")
press("Your robot")
press("Crown")
press("Lightning")
press("Wheels")
m.robot._colour("wheels", "bee")
out["turns"] = until(lambda: abs(m.robot.view._heading - 25.0) > 20.0)
picture("robot")
out["look_kept"] = memory.recall("look")
press("Back")
out["robot_gone"] = m.robot is None
press("Ladder")
out["asked_who"] = until(lambda: reads("Who are you?"))
picture("new")
names = [w["text"] for w in m.sheet._widgets if "Button" in type(w).__name__ and " " in str(w["text"])]
press(names[0])
out["known_as"] = until(lambda: reads(names[0], "Bronze", "Your first match"))
picture("ladder")
out["code_kept"] = memory.recall("ladder_code")
press("Play with friends")
out["group"] = until(lambda: reads("Friends can join", f"{names[0]} (you)"))
picture("group")
press("Leave the group")
until(lambda: reads("Play with friends"))
press("Account")
picture("account")
press("Show the code of this account")
out["code_shown"] = reads(memory.recall("ladder_code"))
press("Back")
press("Play")
out["waited"] = until(lambda: m.ladder.playing or reads("Getting the robots ready"), 5)
out["match_began"] = until(lambda: m.ladder.playing, 40)
picture("playing")
out["match_ended"] = until(lambda: not m.ladder.playing, 70)
out["told_how_it_went"] = until(lambda: reads("rounds won") or reads("star") or reads("Welcome to"), 10)
picture("after")
press("Back")
out["home_again"] = until(lambda: reads("LASER TAG"))
press("Play")
out["wanted"] = m.wanted
m.cleanup()
out["gone"] = not m.taskMgr.hasTaskNamed("menu")  # or it would go on during the match, and fall over its own music
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
