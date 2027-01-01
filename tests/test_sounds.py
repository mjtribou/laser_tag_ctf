"""What makes a noise, what is left of it further away, and what the desktop client makes of it."""
import json
import subprocess
import sys
import wave

import numpy as np
import pytest

from conftest import ROOT
from game.noise import FAINTEST, Noise, heard, kinds, landing, rolling, wall_between
from game.noise_finder import NoiseFinder, OwnNoises

RUN = 7.0


def reach(kind, wall=0.0, much=1.0):
    """How many metres away a noise can still be heard."""
    return max((d for d in range(400) if heard(kind, d, wall, much).strength > 0.0), default=0)


# ---------- The rules ----------
def test_running_gives_you_away_and_crouching_does_not():
    run, walk, crouch = reach("motor", much=rolling(7.0, RUN)), reach("motor", much=rolling(4.5, RUN)), reach("motor", much=rolling(2.5, RUN, True))
    assert 25 <= run <= 32 and 10 <= walk <= 0.6 * run and crouch <= 3
    assert rolling(0.0, RUN) == 0.0
    assert rolling(2.5, RUN, crouching=True) < rolling(2.5, RUN)
    assert landing(5.0) > 0.0 and landing(1.0) == 0.0 and landing(11.0) > landing(5.0)


def test_further_away_is_quieter_and_duller_and_so_is_behind_a_wall():
    for name, kind in kinds().items():
        if kind.reach is None:
            assert heard(name, 0.0).strength == kind.loud  # it has no place
            continue
        left = [heard(name, d) for d in range(0, 300, 5)]
        assert left[0].strength == pytest.approx(kind.loud)
        assert all(a.strength >= b.strength and a.dull <= b.dull for a, b in zip(left, left[1:]))
        assert kind.everywhere or heard(name, kind.reach + 1.0).strength == 0.0
        thin, thick = heard(name, 5.0, wall=1.0), heard(name, 5.0, wall=10.0)
        assert heard(name, 5.0).strength > thin.strength > thick.strength
        assert heard(name, 5.0).dull + 0.4 < thin.dull < thick.dull <= 1.0
    assert reach("blast") > reach("shot") > reach("robot_hit") > reach("motor")
    assert reach("shot", wall=3.0) < reach("shot")
    assert heard("flag_taken", 250.0, 20.0).strength > FAINTEST  # everyone hears of the flag


def test_metres_of_wall():
    solid = {(x, y, z) for x in (5, 6, 12) for y in range(-9, 10) for z in range(0, 4)}
    a, b = (0.5, 0.5, 1.5), (20.5, 0.5, 1.5)
    assert wall_between(solid, 1.0, a, b) == pytest.approx(8.0)  # from the first to the last
    assert wall_between(solid, 1.0, b, a) == pytest.approx(8.0)
    assert wall_between(solid, 1.0, a, (4.5, 0.5, 1.5)) == 0.0
    assert wall_between(solid, 1.0, (0.5, 0.5, 5.5), (20.5, 0.5, 5.5)) == 0.0  # over it
    assert wall_between(solid, 1.0, a, (5.0, 0.5, 1.5)) == 0.0  # a shot that hits the near side
    assert wall_between(solid, 1.0, a, a) == 0.0


# ---------- Finding noises ----------
def robot(pid, x=0.0, z=0.9, **more):
    return {"pid": pid, "team": pid % 2, "x": x, "y": 0.0, "z": z, "alive": True, **more}


def test_the_first_update_is_silent():
    finder = NoiseFinder(set(), 1.0, (), RUN)
    kill = {"t": 9.0, "attacker": 1, "victim": 2}
    assert finder.hear({"time": 10.0, "players": [robot(1), robot(2)], "killfeed": [kill], "explosions": [{"id": 1}]}) == []
    assert finder.hear({"time": 10.03, "players": [robot(1), robot(2)], "killfeed": [kill], "explosions": [{"id": 1}]}) == []


def test_everything_is_heard_once_however_many_updates_tell_of_it():
    finder = NoiseFinder({(9, 0, 1)}, 1.0, (), RUN, me=1, team=1)
    beam = {"t": 10.01, "sx": 0.0, "sy": 0.5, "sz": 1.5, "ex": 9.0, "ey": 0.5, "ez": 1.5, "owner": 2, "team": 0, "hit": True}
    mine = {**beam, "t": 10.02, "owner": 1}
    kill = {"t": 10.02, "attacker": 1, "victim": 2}
    update = {"players": [robot(1), robot(2, 4.0)], "beams": [mine, beam], "killfeed": [kill], "explosions": [{"id": 7, "x": 3.0}],
              "messages": [{"t": 10.0, "event": "pickup", "actor": 2}, {"t": 10.02, "event": "round_win", "team": 0}]}
    finder.hear({"time": 10.0, "players": [robot(1), robot(2, 4.0)]})
    found = finder.hear({"time": 10.03, **update})
    assert [n.kind for n in found] == ["shot", "wall_hit", "blast", "out", "tagged", "flag_taken", "round_lost"]
    assert found[0].at == (0.0, 0.5, 1.5) and found[1].at == (9.0, 0.5, 1.5) and found[3].at[0] == 4.0
    assert finder.hear({"time": 10.06, **update}) == []


def test_you_hear_which_side_a_hit_comes_from():
    finder = NoiseFinder(set(), 1.0, (), RUN, me=1, team=1)
    noise = finder.struck((30.0, 0.0, 1.4), (0.4, 0.0, 1.4), None, [robot(1), robot(2, 30.0)])
    assert noise.kind == "robot_hit" and noise.pid == 1 and noise.at[0] == pytest.approx(2.4)


def test_motors_tell_how_fast_a_robot_goes():
    finder = NoiseFinder(set(), 1.0, (), RUN, me=1)
    for i in range(30):
        finder.hear({"time": i / 30, "players": [robot(1, 7.0 * i / 30), robot(2, 7.0 * i / 30), robot(3, 2.5 * i / 30, crouching=True), robot(4), robot(5, alive=False)]})
    assert set(finder.motors) == {2, 3, 4}  # not your own, which you hear without waiting for the server
    assert finder.motors[2][1] == pytest.approx(1.0, abs=0.01) and finder.motors[3][1] < 0.05 and finder.motors[4][1] == 0.0


def test_landing_and_pads():
    finder, z, speed, found = NoiseFinder(set(), 1.0, (), RUN), 0.9, 5.0, []
    for i in range(60):
        found += finder.hear({"time": i / 30, "players": [robot(2, z=z)]})
        z, speed = max(0.9, z + speed / 30), speed - 9.81 / 30
    assert [n.kind for n in found] == ["landing"] and found[0].much == pytest.approx(landing(5.0), abs=0.05)
    assert [n.kind for n in finder.hear({"time": 3.0, "players": [], "effects": [{"kind": "portal", "x": 1.0}, {"kind": "launch"}, {"kind": "new"}]})] == ["portal", "launch"]


def test_counting_down_and_capturing():
    finder = NoiseFinder(set(), 1.0, ((0.0, 0.0, 0.0), (9.0, 0.0, 0.0)), RUN)
    found, time = [], 0.0
    for phase, seconds in [("ready", 3.0 - i / 30) for i in range(90)] + [("live", 6.0 - i / 30) for i in range(180)]:
        time += 1 / 30
        found += finder.hear({"time": time, "rounds": {"phase": phase, "seconds": seconds, "capture": None}})
    assert [n.kind for n in found] == ["countdown"] * (2 + 5)  # the first second had begun before you came
    for i in range(150):
        time += 1 / 30
        found += finder.hear({"time": time, "rounds": {"phase": "live", "seconds": 60.0, "capture": {"team": 0, "seconds": 5.0 - i / 30, "of": 5.0, "point": 1}}})
    beats = found[7:]
    assert len(beats) == 10 and all(n.kind == "capturing" and n.at == (9.0, 0.0, 1.0) for n in beats)
    assert beats[-1].much > beats[0].much


def test_your_own_noises_come_at_once_and_only_once():
    own, finder = OwnNoises(RUN, 5.0), NoiseFinder(set(), 1.0, (), RUN, me=1)
    assert own.move((0.0, 0.0, 0.9), (7.0, 0.0, 0.0), False) == [] and own.motor == 1.0
    assert own.move((0.1, 0.0, 0.9), (2.5, 0.0, 0.0), True) == [] and own.motor < 0.05
    assert own.move((0.2, 0.0, 1.0), (0.0, 0.0, 10.0), False) == [Noise("launch", (0.2, 0.0, 1.0))]
    assert own.move((0.2, 0.0, 1.0), (0.0, 0.0, -6.0), False) == []
    assert [n.kind for n in own.move((0.2, 0.0, 0.9), (0.0, 0.0, 0.0), False)] == ["landing"]
    assert [n.at[0] for n in own.move((50.0, 0.0, 0.9), (0.0, 0.0, 0.0), False)] == [0.2, 50.0]  # both ends of a portal
    finder.hear({"time": 1.0})
    finder.already("launch", (0.2, 0.0, 1.0))
    pads = [{"kind": "launch", "x": 0.0}, {"kind": "launch", "x": 0.5}]
    assert len(finder.hear({"time": 1.1, "effects": pads})) == 1  # the other one was somebody else


def test_a_real_match_can_be_heard(make_server):
    server = make_server(map_file="configs/maps/crossroads.json")
    pid = server.add_player("Ann", team=0)
    entity = server.pid_to_entity[pid]
    from game.ecs import MovementState

    assert "crouching" not in server.build_snapshot()["players"][0]
    server.ecs.get_component(entity, MovementState).crouching = True
    update = json.loads(json.dumps(server.build_snapshot()))
    assert update["players"][0]["crouching"] is True
    finder = NoiseFinder(server.nav.solid, server.nav.cube, server.mapdata.capture_points, RUN)
    finder.hear(update)
    server.messagefeed.append({"t": update["time"], "event": "drop", "actor": pid, "actor_name": "Ann"})
    later = json.loads(json.dumps(server.build_snapshot()))
    later["time"] = update["time"] + 0.03
    assert "flag_dropped" in [n.kind for n in finder.hear(later)]


# ---------- The files ----------
def test_the_files():
    listed = json.loads((ROOT / "sounds" / "sounds.json").read_text())
    assert set(listed["effects"]) - set(listed["plain"]) == set(kinds()) and all(name.startswith("show_") for name in listed["plain"])
    files = {f"{name}_{i + 1}.wav" for name, takes in listed["effects"].items() for i in range(takes)} | {f"music_{name}.ogg" for name in listed["music"]}
    assert files == {f.name for f in (ROOT / "sounds").iterdir()} - {"sounds.json"}
    for name in sorted(f for f in files if f.endswith(".wav")):
        with wave.open(str(ROOT / "sounds" / name)) as f:
            assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, listed["rate"])
            x = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768.0
        assert 0.15 < np.abs(x).max() < 0.95, name
        assert abs(x.mean()) < 0.01, name
        if name.startswith("motor"):  # it runs on into its own beginning
            steps = np.abs(np.diff(np.concatenate([x[-3:], x[:3]]), 2))
            assert steps.max() < np.abs(np.diff(x, 2)).max()
        else:
            assert abs(x[0]) < 0.02 and abs(x[-1]) < 0.002, name


# ---------- The desktop client ----------
@pytest.mark.slow
@pytest.mark.parametrize("worn", ["headphones", "speakers"])
def test_where_sounds_come_from_can_be_told(tmp_path, worn):
    run = subprocess.run([sys.executable, str(ROOT / "tests" / "sound_driver.py"), str(tmp_path), worn], capture_output=True, text=True, timeout=80)
    line = next((ln for ln in run.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert line, run.stdout + run.stderr
    m = json.loads(line[len("RESULT "):])
    print(json.dumps(m, indent=1))
    assert m["parts"] == 9
    louder = {k: v["right"] - v["left"] for k, v in m.items() if k != "parts"}
    treble = {k: v["high"] - v["low"] for k, v in m.items() if k != "parts"}
    assert abs(louder["front"]) < 0.5 and abs(louder["behind"]) < 0.5
    assert louder["right"] > 6 and louder["left"] < -6 and louder["some"] > 3
    if worn == "headphones":
        assert m["right"]["left_later_ms"] > 0.5 and m["left"]["left_later_ms"] < -0.5
    assert treble["front"] - treble["behind"] > 8
    assert m["near"]["left"] > m["front"]["left"] + 3 > m["far"]["left"] + 6
    assert treble["open"] - treble["wall"] > 15 and m["open"]["low"] - m["wall"]["low"] > 3


def test_what_music_there_is():
    from render.sounds import music_for

    assert music_for(None) == "menu"
    assert music_for({"rounds": {"phase": "ready", "seconds": 2.0}}) == "break"
    assert music_for({"rounds": {"phase": "live", "seconds": 60.0}}) is None
    assert music_for({"rounds": {"phase": "live", "seconds": 9.0}}) == "hurry"
    assert music_for({}) is None and music_for({"match_over": True}) == "break"
