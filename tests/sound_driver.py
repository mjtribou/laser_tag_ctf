"""Plays sounds from known places with the desktop client's code into a file, and prints what reaches each ear as JSON.

Started by test_sounds.py; not a test itself, as OpenAL can only be set up once.
Usage: sound_driver.py FOLDER headphones|speakers
"""
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
folder, headphones = Path(sys.argv[1]), sys.argv[2] == "headphones"
conf = folder / "alsoft.conf"
conf.write_text(
    f"[general]\ndrivers = wave\nhrtf = {str(headphones).lower()}\nstereo-mode = {'headphones' if headphones else 'speakers'}\n"
    f"frequency = 44100\nsample-type = int16\n[wave]\nfile = {folder}/mix.wav\n")
os.environ["ALSOFT_CONF"] = str(conf)

import numpy as np
from panda3d.core import loadPrcFileData

loadPrcFileData("", "audio-library-name p3openal_audio")
from game.noise import Noise
from render.sounds import Ear, MatchSounds, SoundBoard

board = SoundBoard({"effects": 0.8, "music": 0.6})
board._takes["shot"] = [np.random.default_rng(3).normal(0, 0.18, 12800).astype(np.float32)] * 3  # even noise is easier to measure
wall = {(x, 25, z) for x in range(-20, 20) for z in range(0, 10)}
sounds = MatchSounds(board, wall, 1.0, [], {}, me=0, team=0)
ear = Ear((0.5, 0.5, 1.5), math.radians(30.0), 0.0)


def pass_time(seconds):
    """Let the file writer, which keeps to real time, get on."""
    end, last = time.perf_counter() + seconds, time.perf_counter()
    while time.perf_counter() < end:
        time.sleep(0.004)
        now = time.perf_counter()
        sounds.frame(now - last, 0.0, ear, {}, None)
        board.update(now - last)
        last = now


places = []
for name, degrees, metres in (
    ("front", 0, 10), ("right", 90, 10), ("behind", 180, 10), ("left", -90, 10), ("some", 20, 10), ("near", 0, 3), ("far", 0, 23), ("wall", 30, 32), ("open", -30, 32),
):
    pass_time(0.15)
    way = ear.yaw - math.radians(degrees)
    at = (ear.at[0] - math.sin(way) * metres, ear.at[1] + math.cos(way) * metres, ear.at[2])
    places.append(name)
    sounds._now.append(Noise("shot", at))
    pass_time(0.45)
pass_time(1.5)
board.close()

mix, rate = (folder / "mix.wav").read_bytes(), 44100  # in a newer kind of WAV than Python reads
data = mix[mix.index(b"data") + 8 :]
x = np.frombuffer(data[: len(data) // 4 * 4], "<i2").reshape(-1, 2) / 32768.0
loud = np.convolve((x**2).sum(axis=1), np.ones(200) / 200, "same") > 1e-9
edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(int), [0]])))
parts = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > 0.2 * rate]


def band(y, low, high):
    f = np.fft.rfftfreq(len(y), 1 / rate)
    return float(10 * np.log10((np.abs(np.fft.rfft(y))[(f >= low) & (f < high)] ** 2).sum() / len(y) ** 2 + 1e-15))


out = {"parts": len(parts)}
for name, (a, b) in zip(places, parts):
    left, right = x[a:b].T
    n = 2 * len(left)
    across = np.fft.irfft(np.fft.rfft(left, n) * np.conj(np.fft.rfft(right, n)))
    lag = int(np.argmax(np.concatenate([across[-60:], across[:61]]))) - 60
    out[name] = {
        "left": 10 * float(np.log10((left**2).mean() + 1e-15)), "right": 10 * float(np.log10((right**2).mean() + 1e-15)), "left_later_ms": 1000 * lag / rate,
        "low": band(left + right, 200, 800), "high": band(left + right, 5000, 9000),
    }
print("RESULT " + json.dumps(out), flush=True)
os._exit(0)
