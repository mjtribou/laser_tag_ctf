"""Runs the real client against a server and prints what it observed as JSON.

Started by test_client_smoke.py inside a virtual display; not a test itself.
Usage: client_smoke_driver.py PORT CONFIG
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from panda3d.core import KeyboardButton, MouseButton, PNMImage, Point3, getModelPath, loadPrcFileData

loadPrcFileData("", "win-size 640 360\naudio-library-name null\nsync-video false")
getModelPath().prependDirectory(str(ROOT))
import menu.memory

menu.memory.STATE_FILE = os.path.join(os.path.dirname(sys.argv[2]), "state.json")  # what whoever runs this has chosen stays
import client

port, config = int(sys.argv[1]), sys.argv[2]
app = client.GameApp(
    client.load_config(config), host="127.0.0.1", port=port, name="Smoke",
    interp_delay=0.0, settings=client.load_settings("configs/client_settings.json"), manual_host=True,
)
out = {}


def run_until(condition, seconds=15.0):
    clock = client.ClockObject.getGlobalClock()
    end = clock.getRealTime() + seconds
    while clock.getRealTime() < end:
        app.taskMgr.step()
        if condition():
            return True
    return False


def me():
    players = (app.client.state or {}).get("players", [])
    return next((p for p in players if p["pid"] == app.client.pid), None)


def render_view(pos, hpr):
    """Return sampled pixels from a fixed viewpoint, without the HUD."""
    app.camera.setPos(*pos)
    app.camera.setHpr(*hpr)
    app.chunk_manager.update(pos, force=True)
    app.aspect2d.hide()
    app.graphicsEngine.renderFrame()
    app.graphicsEngine.renderFrame()
    image = PNMImage()
    app.win.getScreenshot(image)
    app.aspect2d.show()
    w, h = image.getXSize(), image.getYSize()
    pixels = [[image.getXel(x, y)[i] for i in range(3)] for x in range(0, w, 8) for y in range(0, h, 8)]
    return pixels


out["connected"] = run_until(lambda: me() is not None)
out["banner"] = app.match_banner.getText() if run_until(lambda: app.match_banner.getText()) else ""

keyboard = app.win.getInputDevice(0)
w_key = KeyboardButton.asciiKey("w")
start = me()
keyboard.buttonDown(KeyboardButton.shift())
run_until(lambda: "shift" in app.keys, 3)
keyboard.buttonDown(w_key)
out["moved_while_walking"] = run_until(
    lambda: abs(me()["x"] - start["x"]) + abs(me()["y"] - start["y"]) > 1.0
)
keyboard.buttonUp(w_key)
keyboard.buttonUp(KeyboardButton.shift())

# Standing still again, the view must be exactly where the server has the player.
run_until(lambda: False, 1.0)
eye = app.camera.getPos()
out["predicting"] = app.predictor is not None and app.predictor.active
out["view_error"] = ((eye.x - me()["x"]) ** 2 + (eye.y - me()["y"]) ** 2) ** 0.5

drawn, decided = [], {}
draw = app.tracers.fire


def note(team, start, end, hit, age=0.0, blaster=None):
    muzzle = app.blaster_view.muzzle(app.render)
    out.setdefault("drawn_before_server_knew", me()["shots"] == shots)
    drawn.append((tuple(end), (muzzle - Point3(*start)).length()))
    draw(team, start, end, hit, age)


def note_decided(snapshot):
    """Look at every update, as several can arrive between two slow frames."""
    for beam in snapshot.get("beams", []):
        if beam["owner"] == app.client.pid:
            decided.setdefault(beam["t"], (beam["ex"], beam["ey"], beam["ez"]))
    insert_snapshot(snapshot)


insert_snapshot = app._insert_snapshot
app._insert_snapshot = note_decided
app.tracers.fire = note
shots = me()["shots"]
out["blaster_shown"] = app.blaster_view is not None and app.blaster_view.visible
keyboard.buttonDown(MouseButton.one())
keyboard.buttonDown(w_key)  # moving, so that shots stray more
out["fired"] = run_until(lambda: me()["shots"] < shots)
run_until(lambda: False, 0.7)
keyboard.buttonUp(w_key)  # before running off the edge
# Through the end of a magazine and into the next.
run_until(lambda: len(decided) >= shots + 3, 12)
keyboard.buttonUp(MouseButton.one())
run_until(lambda: False, 0.7)
out["shots_drawn"], out["shots_decided"] = len(drawn), len(decided)
out["tracer_errors"] = [
    sum((a - b) ** 2 for a, b in zip(mine[0], real)) ** 0.5 for mine, real in zip(drawn, decided.values())
]
out["tracers_from_muzzle"] = all(gap < 0.01 for _, gap in drawn)
out["tracers_cleared"] = run_until(lambda: not app.tracers.shots, 3)

keyboard.buttonDown(KeyboardButton.tab())
run_until(lambda: app.scoreboard.nodes, 3)
out["scoreboard"] = [n.getText() for n in app.scoreboard.nodes]
app.on_key("r", True)
run_until(lambda: False, 0.2)
out["scoreboard_switched"] = [n.getText() for n in app.scoreboard.nodes]
keyboard.buttonUp(KeyboardButton.tab())
run_until(lambda: not app.scoreboard.nodes, 3)
out["scoreboard_hides"] = not app.scoreboard.nodes

# The menu during a match: it takes the mouse and the keys, and what is set there counts at once.
app.let_change(menu.memory.Choices(app.settings))
app.pause()
run_until(lambda: False, 0.5)
app.on_key("w", True)
keyboard.buttonDown(MouseButton.one())
before = me()
run_until(lambda: False, 1.0)
out["still_in_menu"] = not app.keys and (before["x"], before["y"]) == (me()["x"], me()["y"]) and me()["shots"] == before["shots"]
keyboard.buttonUp(MouseButton.one())
app.choices.set("controls.fov", 100)
app.choices.set("controls.invert_y", True)
around = app.mini_map.around
app.choices.watchers[-1]("mini_map.around", not around)
out["set_at_once"] = abs(app.camLens.getFov()[0] - 100) < 0.1 and app._invert_y and app.mini_map.around != around
if len(sys.argv) > 3:
    app.win.saveScreenshot(sys.argv[3])
app.pause()
out["menu_closed"] = app.paused is None and app.mouse_locked and menu.memory.recall("settings") == {"controls.fov": 100, "controls.invert_y": True}

app.taskMgr.remove("update")
out["chunks"] = app.chunk_manager.total_chunks
out["red_floor"] = render_view((-60, 0, 6), (0, -89, 0))
out["blue_floor"] = render_view((60, 0, 6), (0, -89, 0))
out["block_wall"] = render_view((-32, -20, 2.5), (0, 0, 0))

print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
