"""Plays with the real client through its main(), and prints what it did in every arena
in a file, as a line of JSON.

Started by test_client_smoke.py inside a virtual display; not a test itself.
Usage: client_follow_driver.py PORT CONFIG ARENAS RESULTS
"""
import builtins
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from panda3d.core import getModelPath, loadPrcFileData

loadPrcFileData("", "audio-library-name null\nsync-video false")
getModelPath().prependDirectory(str(ROOT))
import client
from render.arena_theme import load_theme

port, config, arenas, results = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
themes = {name: load_theme(name) for name in json.loads(Path("configs/themes.json").read_text())}
began, seen = time.monotonic(), {}
client._save_client_state = lambda *a: None
client.apply_prc_from_settings = lambda s: loadPrcFileData("", "win-size 320 180")


def note(task):
    app = builtins.base
    seen.update(pid=app.client.pid, updates=len(app.snapshots), players=len(app.player_nodes))
    if not seen["told"] and seen["players"] >= 9:
        seen["told"] = True
        with results.open("a") as out:
            out.write(json.dumps(seen) + "\n")
        if len(results.read_text().splitlines()) == arenas:
            sys.exit(0)
    if time.monotonic() - began > 90:  # most of it is the server getting the next arena ready, on a computer that runs other tests too
        sys.exit("it took too long")
    return task.cont


make = client.GameApp.__init__


def noted(self, cfg, *a, **k):
    make(self, cfg, *a, **k)
    seen.update(told=False, arena=Path(cfg["map"]["file"]).stem, theme=next(n for n, t in themes.items() if t == self.theme))
    self.taskMgr.add(note, "note")


client.GameApp.__init__ = noted
# main() starts this file again for every match, with the server's address added.
sys.argv = ["client.py", "--host", "127.0.0.1", "--port", port, "--config", config, "--name", "Follow", *sys.argv[5:]]
client.main()
