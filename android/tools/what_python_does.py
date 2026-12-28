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
from game.hats import choose_hat
from game.map_gen import load_from_file
from game.player_movement import PlayerMover
from game.prediction import Move, MoverState, carry_out
from game.shooting import shot_chance, shot_direction, spread_degrees, trace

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
    arenas[path.stem] = {"count": len(cells), "hash": hashlib.sha256(text.encode()).hexdigest()}
    solid = set(cells)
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
        chance = shot_chance(n, n * 37)
        direction = shot_direction(yaw, pitch, spread, chance)
        places = {}
        for k in range(4):
            far = rng.uniform(1, 12)
            places[k] = tuple(e + far * d + rng.uniform(-0.6, 0.6) for e, d in zip(eye, direction))
        end, who, hit = trace(solid, arena.cube_size, eye, direction, 200.0, places.items(), 0.4, 1.8)
        shots.append({"arena": path.stem, "pid": n, "number": n * 37, "eye": eye, "yaw": yaw, "pitch": pitch, "spread": spread,
                      "chance": chance, "direction": direction, "places": places, "end": end, "who": who, "hit": hit})

save("arenas", arenas)
save("runs", {"every": EVERY, "gameplay": GAMEPLAY, "runs": runs})
save("shots", shots)
names = ["Player", "BotR1", "BotB5", "Zoë", "某人", "🤖", ""] + [f"n{i}" for i in range(40)]
save("hats", {name: "-".join(choose_hat(name, {})) for name in names})
moving = ((0.0, 0.0, False, 0.0), (0.5, 0.25, False, 1.0), (1.0, 1.0, True, 0.4))
save("spread", [[*how, spread_degrees(GAMEPLAY, *how)] for how in moving])

try:
    from gltf import load_model
    from panda3d.core import Filename, NodePath
except ImportError:
    print("no Panda3D here, so textures and the robot are not compared")
    sys.exit()

from render.block_textures import FACE_NAMES, load_block_textures

paint = load_block_textures(json.loads(Path("configs/defaults.json").read_text()))
sides = list(FACE_NAMES)  # +x, -x, +y, -y, +z, -z
tiles = []
for _ in range(3000):
    cell = tuple(rng.randint(-120, 120) for _ in range(3))
    kind, side = rng.randint(0, 4), rng.randint(0, 5)
    tiles.append([kind, side, *cell, paint.tile_for(kind, sides[side], cell)])
save("tiles", {"tiles": tiles, "tints": [[x, *paint.tint_at(x)[:3]] for x in (-50.0, -2.5, 0.0, 1.5, 3.9, 80.0)]})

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
