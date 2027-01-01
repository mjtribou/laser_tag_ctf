"""Records what the game's Python code does, for the Android client's tests to compare with.

Usage: what_python_does.py GAME_FOLDER OUTPUT_FOLDER
Everything but the textures and the robot works without Panda3D.
"""
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from game.arena_features import ArenaFeatures
from game.blasters import BLASTERS, rules_for
from game.floor_plan import floor_plan, starts_of
from game.hats import PALETTES, choose_hat
from game.map_gen import load_from_file
from game.noise import heard, kinds, landing, rolling, wall_between
from game.noise_finder import NoiseFinder, OwnNoises
from game.player_movement import PlayerMover
from game.prediction import Move, MoverState, carry_out
from game.shooting import shot_chance, shot_direction, spread_degrees, trace
from render.flag import Wave

GAMEPLAY = json.loads(Path("configs/defaults.json").read_text())["gameplay"]
EVERY = 5  # moves between the places written down


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data))


def cells_of(arena):
    cube = arena.cube_size
    return {tuple(math.floor((p - 0.5 * cube) / cube + 1e-6) for p in b.pos): b.box_type for b in arena.blocks}


def run(rng, mover, features, start, moves):
    """Move about at random for a while: long runs, turns, jumps, and half-pressed sticks."""
    state = MoverState(start[0], start[1], start[2] + 0.5 * mover.height + 0.05)
    first = [state.x, state.y, state.z]
    yaw, strafe, forward, keys = rng.uniform(0, 360), 0.0, 1.0, 0
    steps, places = [], []
    for i in range(moves):
        if rng.random() < 0.03:
            strafe, forward = round(rng.uniform(-1, 1), 3), round(rng.uniform(-1, 1), 3)
        if rng.random() < 0.03:
            strafe, forward = float(rng.choice((-1, 0, 1))), 1.0
        if rng.random() < 0.05:
            keys = rng.choice((0, 0, 1, 1, 2, 4, 5))
        yaw = round((yaw + (rng.uniform(-40, 40) if rng.random() < 0.05 else 0.0)) % 360.0, 3)
        carry_out(Move(i, strafe, forward, yaw, keys), mover, features, state, state)
        steps.append([strafe, forward, yaw, keys])
        if state.z < -60.0:
            break
        if (i + 1) % EVERY == 0:
            places.append([state.x, state.y, state.z, state.vx, state.vy, state.vz, state.on_ground, state.warped])
    return {"start": first, "moves": steps, "places": places}


rng = random.Random(7)
arenas, runs, shots = {}, [], []
for path in sorted(Path("configs/maps").glob("*.json")):
    arena = load_from_file(str(path))
    cells = cells_of(arena)
    text = "\n".join(f"{x},{y},{z},{t}" for (x, y, z), t in sorted(cells.items()))
    solid = set(cells)
    plan = floor_plan(solid, arena.cube_size, starts_of(arena))
    floors = "\n".join(",".join(map(str, row)) for row in plan.floors)
    arenas[path.stem] = {
        "count": len(cells), "hash": hashlib.sha256(text.encode()).hexdigest(),
        "plan": [plan.low_x, plan.low_y, plan.width, plan.height], "floors": hashlib.sha256(floors.encode()).hexdigest(),
    }
    for settings in (GAMEPLAY, {**GAMEPLAY, "step_height": 1.0, "player_radius": 0.55}):
        mover = PlayerMover(solid, arena.cube_size, settings)
        features = ArenaFeatures(arena, mover.height)
        starts = [arena.red_base, arena.blue_base, *(getattr(arena, "flag_stands", None) or [arena.neutral_flag_stand])]
        starts += [p.pos for p in arena.pads[:3]] + [p.a for p in arena.portals[:3]]
        for start in starts:
            for _ in range(3):
                runs.append({"arena": path.stem, "step_height": settings.get("step_height"), "radius": settings["player_radius"],
                             **run(rng, mover, features, start, 1200)})
    for n in range(60):
        x, y, z = arena.red_base if n % 2 else arena.blue_base
        eye = (x + rng.uniform(-3, 3), y + rng.uniform(-3, 3), z + rng.uniform(1.2, 9))
        yaw, pitch, spread = rng.uniform(-math.pi, math.pi), rng.uniform(-1.2, 0.8), rng.uniform(0, 5)
        chance = shot_chance(n, n * 37, n % 9)
        direction = shot_direction(yaw, pitch, spread, chance)
        places = {}
        for k in range(4):
            far = rng.uniform(1, 12)
            places[k] = tuple(e + far * d + rng.uniform(-0.6, 0.6) for e, d in zip(eye, direction))
        end, who, hit = trace(solid, arena.cube_size, eye, direction, 200.0, places.items(), 0.4, 1.8)
        shots.append({"arena": path.stem, "pid": n, "number": n * 37, "pellet": n % 9, "eye": eye, "yaw": yaw, "pitch": pitch, "spread": spread,
                      "chance": chance, "direction": direction, "places": places, "end": end, "who": who, "hit": hit})


def listen(rng, solid, points):
    """Make up the updates of half a minute in which everything happens that makes a noise, and note what is heard."""
    finder = NoiseFinder(solid, 1.0, points, GAMEPLAY["run_speed"], me=0, team=0)
    updates, noises = [], []
    robots = [{"pid": pid, "name": f"n{pid}", "team": pid % 2, "x": 4.0 * pid, "y": 0.0, "z": 0.9, "yaw": 0.0, "pitch": 0.0, "alive": True} for pid in range(5)]
    going = [[0.0, 0.0, 0.0] for _ in robots]
    grenades, explosions, beams, tags, news, now, held = [], [], [], [], [], 1000.0, None
    clouds, sensors = [], []
    for i in range(900):
        dt = rng.choice((0.033, 0.034, 0.05))
        now += dt
        for p, v in zip(robots, going):
            if rng.random() < 0.05:
                speed, way = rng.choice((0.0, 2.5, 4.5, 7.0)), rng.uniform(0, 6.28)
                v[0], v[1] = speed * math.cos(way), speed * math.sin(way)
                p["crouching"] = speed == 2.5 and rng.random() < 0.7
            if rng.random() < 0.03 and p["z"] <= 0.9:
                v[2] = rng.choice((5.0, 10.0))
            v[2] -= 9.81 * dt
            p["x"], p["y"], p["z"] = p["x"] + v[0] * dt, p["y"] + v[1] * dt, p["z"] + v[2] * dt
            if p["z"] < 0.9:
                p["z"], v[2] = 0.9, 0.0
            if rng.random() < 0.01:
                p["x"] += 20.0  # through a portal
            p["reload"] = 1.0 if rng.random() < 0.02 else max(0.0, p.get("reload", 0.0) - dt)
            if rng.random() < 0.1:
                start = [p["x"], p["y"], p["z"] + 0.54]
                end, _, hit = trace(solid, 1.0, start, shot_direction(rng.uniform(-3, 3), rng.uniform(-0.3, 0.3), 0.0, (0.0, 0.0)), 200.0, (), 0.4, 1.8)
                if rng.random() < 0.3:
                    end, hit = (robots[0]["x"], robots[0]["y"] - 0.4, robots[0]["z"]), True
                beams.append(dict(zip(("sx", "sy", "sz", "ex", "ey", "ez"), (*start, *end)), t=now - 0.01 * rng.random(), owner=p["pid"], team=p["team"], hit=hit, kind=rng.choice(BLASTERS), pellet=rng.choice((0, 0, 1))))
        beams = [b for b in beams if now - b["t"] < 0.12]
        effects = [{"kind": rng.choice(("launch", "portal", "unknown")), "x": rng.uniform(-9, 9), "y": 1.0, "z": 0.0}] if rng.random() < 0.05 else []
        if effects and rng.random() < 0.5:
            finder.already(effects[0]["kind"], (effects[0]["x"], 2.0, 1.0))
            effects[0]["own"] = True
        if rng.random() < 0.02:
            grenades.append({"id": i, "team": 0, "x": 0.0, "y": 0.0, "z": 2.0, "v": [rng.uniform(-9, 9), rng.uniform(-9, 9), 4.0], "until": now + 2.0})
        for g in grenades:
            g["v"][2] -= 9.81 * dt
            for axis, k in zip("xyz", range(3)):
                g[axis] += g["v"][k] * dt
            if g["z"] < 0.2:
                g["z"], g["v"] = 0.2, [0.7 * g["v"][0], 0.7 * g["v"][1], 0.6 * abs(g["v"][2])]
        explosions += [{**{k: g[k] for k in ("id", "x", "y", "z")}, "until": now + 0.5} for g in grenades if g["until"] <= now]
        grenades, explosions = [g for g in grenades if g["until"] > now], [e for e in explosions if e["until"] > now]
        # What a grenade leaves behind stays for a while.
        clouds, sensors = ([t for t in things if t["until"] > now] for things in (clouds, sensors))
        for things, chance in ((clouds, 0.01), (sensors, 0.01)):
            if rng.random() < chance:
                things.append({"id": i, "team": 1, "x": rng.uniform(-9, 9), "y": rng.uniform(-9, 9), "z": 1.0, "until": now + 3.0})
        if rng.random() < 0.03:
            victim, attacker = rng.randrange(5), rng.randrange(5)
            tags.append({"t": now, "attacker": attacker, "victim": victim, "cause": "beam", "attacker_name": "a", "victim_name": "b"})
        if rng.random() < 0.05:
            event = rng.choice(("pickup", "drop", "capture", "round_start", "round_win", "round_draw", "match_start", "capturing", "flag_back"))
            news.append({"t": now, "event": event, "actor": rng.randrange(5), "team": rng.randrange(2)})
        tags, news = [e for e in tags if now - e["t"] < 4.0], [e for e in news if now - e["t"] < 4.0]
        clock = 20.0 - (now - 1000.0) % 20.0
        held = None if rng.random() < 0.01 else (held + dt if held is not None and held < 5.0 else 0.0 if rng.random() < 0.02 else None)
        rounds = {"phase": "live" if clock < 17.0 else "ready", "seconds": clock if clock < 17.0 else clock - 17.0, "round": 1, "wins": {"0": 0, "1": 0}, "alive": {"0": 1, "1": 1}, "to_win": 5,
                  "capture": None if held is None else {"team": 1, "seconds": 5.0 - held, "of": 5.0, "point": 1}, "result": None}
        update = json.loads(json.dumps({
            "time": now, "players": robots, "beams": beams, "effects": effects, "grenades": grenades, "explosions": explosions, "smoke": clouds, "sensors": sensors,
            "killfeed": tags, "messages": news, "rounds": rounds if i > 100 else None}))
        updates.append(update)
        noises.append({"noises": finder.hear(update), "motors": {pid: m[1] for pid, m in finder.motors.items()}})
    return {"points": points, "updates": updates, "heard": noises}


def do_it_yourself(rng):
    """Move about, and note what you hear of it yourself."""
    own, steps, noises = OwnNoises(7.0, 5.0), [], []
    at, speed = [0.0, 0.0, 0.9], [0.0, 0.0, 0.0]
    for _ in range(600):
        speed[2] -= 9.81 / 60
        if at[2] <= 0.9:
            speed[2] = rng.choice((0.0, 0.0, 0.0, 5.0, 10.0))
        speed[0] = rng.uniform(0, 7)
        at = [a + v / 60 for a, v in zip(at, speed)]
        at[2] = max(0.9, at[2])
        if rng.random() < 0.02:
            at[1] += 15.0
        steps.append([*at, *speed, rng.random() < 0.5])
        noises.append({"noises": own.move(tuple(at), tuple(speed), steps[-1][6]), "motor": own.motor})
    return {"steps": steps, "heard": noises}


here = load_from_file("configs/maps/crossroads.json")
solid = set(cells_of(here))
left = []
for _ in range(400):
    a, b = ([rng.uniform(-30, 30), rng.uniform(-20, 20), rng.uniform(1.0, 6.0)] for _ in range(2))
    kind, much = rng.choice(sorted(kinds())), round(rng.uniform(0.01, 1.0), 3)
    wall = wall_between(solid, 1.0, tuple(a), tuple(b))
    left.append({"from": a, "to": b, "kind": kind, "much": much, "wall": wall, "heard": heard(kind, math.dist(a, b), wall, much)})
save("noise", {
    "left": left, "rolling": [[v, c, rolling(v, 7.0, c)] for v in (0.0, 0.2, 1.0, 2.5, 4.5, 7.0, 9.0) for c in (False, True)],
    "landing": [[v, landing(v)] for v in (1.0, 2.5, 5.0, 11.0, 30.0)],
    "match": listen(rng, solid, here.capture_points), "own": do_it_yourself(rng),
})

save("arenas", arenas)
save("runs", {"every": EVERY, "gameplay": GAMEPLAY, "runs": runs})
save("shots", shots)
names = ["Player", "BotR1", "BotB5", "Zoë", "某人", "🤖", ""] + [f"n{i}" for i in range(40)]
save("colours", PALETTES)
save("hats", {name: "-".join(choose_hat(name, {})) for name in names})
moving = ((0.0, True, 0.0), (3.5, True, 1.0), (7.0, True, 0.4), (1.0, False, 0.0), (12.0, True, 0.0))
save("spread", [[blaster, *how, spread_degrees(rules_for(GAMEPLAY, blaster), *how)] for how in moving for blaster in BLASTERS])

waves = []
for turned in (25.0, 155.0):
    wave = Wave(turned)
    for i in range(300):
        dt, going = rng.choice((0.008, 0.016, 0.033)), 0.0 if i < 60 else 7.0
        vx, vy = going * math.cos(i / 30), going * math.sin(i / 30)
        wave.update(dt, vx, vy)
        waves.append([turned, dt, vx, vy, wave.heading, *wave.bends()])
save("banner", waves)

try:
    from gltf import load_model
    from panda3d.core import Filename, NodePath
except ImportError:
    print("no Panda3D here, so textures and the robot are not compared")
    sys.exit()

# A show as the server directs it, before and after a match.
import contextlib
import io

from game.constants import TEAM_BLUE
from game.show import APPLAUSE, Show
from server import LaserTagServer

settings = json.loads(Path("configs/defaults.json").read_text())
settings["map"]["file"] = "configs/maps/saltmarket.json"
settings["server"]["bot"]["commanders"] = {"red": "Comet", "blue": "Warden"}
with contextlib.redirect_stdout(io.StringIO()):
    match = LaserTagServer(settings)
    match.spectator_clients.append("someone")
    match.show = Show(match, seed=1)
    now = match.start_time + 1.0
    match.tick(now, 1 / 60)
    intro = match.show.snapshot(now)
    match.match_over, match.winner = True, TEAM_BLUE
    match.show.update(now)
    match.show._end()
    now += APPLAUSE + 0.1
    match.show.update(now)
    outro = match.show.snapshot(now)
save("show", {"intro": intro, "outro": outro})

from render.block_textures import FACE_NAMES, load_block_textures

settings = json.loads(Path("configs/defaults.json").read_text())
sides = list(FACE_NAMES)  # +x, -x, +y, -y, +z, -z
looks = {}
for look in ("", *settings["looks"]):
    paint, tiles = load_block_textures(settings, look), []
    for _ in range(3000):
        cell = tuple(rng.randint(-120, 120) for _ in range(3))
        kind, side = rng.randint(0, 12), rng.randint(0, 5)
        tiles.append([kind, side, *cell, paint.tile_for(kind, sides[side], cell)])
    looks[look] = {"tiles": tiles, "tints": [[x, *paint.tint_at(x)[:3]] for x in (-50.0, -2.5, 0.0, 1.5, 3.9, 80.0)]}
save("tiles", looks)

top = NodePath("top")
robot = NodePath(load_model(Filename.fromOsSpecific(str(ROOT / "models/robot_textured.glb"))))
robot.reparentTo(top)
poses = []
for base, tilt in ((None, None), (30.0, 0.0), (-75.0, 40.0), (160.0, -60.0)):
    if base is not None:
        robot.find("**/Base").setHpr(base, 0, 0)
        robot.find("**/Head").setHpr(0, 0, tilt)
        robot.find("**/Shoulder.R").setHpr(0, 0, tilt)
    parts = {}
    for name in ("Base", "Wheel.R", "Body", "Head", "Hat", "Visor", "Shoulder.L", "Shoulder.R", "Arm.R", "Blaster"):
        m = robot.find(f"**/{name}").getMat(top)
        parts[name] = [m.getCell(row, col) for row in range(4) for col in range(4)]  # Panda3D's rows are OpenGL's columns
    poses.append({"base": base, "tilt": tilt, "parts": parts})
save("robot", {"poses": poses})
