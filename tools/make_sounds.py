#!/usr/bin/env python3
"""Make every sound and all the music in sounds/. Nothing is recorded or taken from elsewhere.

Run from the project root after changing one:
    python tools/make_sounds.py

Needs ffmpeg for the music. The effects are WAV files with one channel, all
about equally loud: how loud each is in the game is up to configs/noises.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sounds"
RATE = 32000
LEAD = 6400  # samples of the loop before its start and after its end, so that no decoder can spoil the seam
LOUDNESS = -15.0  # dB of the loudest 50 ms, as an ear hears them


# ---------- Building blocks ----------
def times(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def fall(t, seconds):
    """Fade away, to about a third in so many seconds."""
    return np.exp(-t / seconds)


def rise(t, seconds):
    return np.clip(t / seconds, 0.0, 1.0)


def tone(frequency, shape=np.sin):
    """A tone whose frequency may change from sample to sample."""
    return shape(2 * np.pi * np.cumsum(np.asarray(frequency, float)) / RATE)


def saw(phase, softness=12):
    """A saw wave without the harsh top, as a sum of sines."""
    return sum(np.sin(k * phase) / k * (1 - k / (softness + 1)) for k in range(1, softness + 1)) * 0.7


def hiss(n, low, high, seed, slope=0.0):
    """Noise between two frequencies. Its end runs on into its beginning. ``slope`` is in dB for each octave."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, 1 / RATE)
    size = 1 / np.sqrt(1 + (low / np.maximum(f, 1e-3)) ** 8) / np.sqrt(1 + (f / high) ** 8)
    size *= (np.maximum(f, 20.0) / np.sqrt(low * high)) ** (slope / 6.02)
    x = np.fft.irfft(size * np.exp(2j * np.pi * rng.random(len(f))) * rng.rayleigh(size=len(f)), n)
    return x / np.std(x)


def ring(t, frequencies, seconds, seed=0):
    """Something hard that was struck. The higher it rings, the sooner that is over."""
    rng = np.random.default_rng(seed)
    base = frequencies[0]
    return sum(
        np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * fall(t, seconds * (base / f) ** 0.7) / (1 + 0.35 * i)
        for i, f in enumerate(frequencies)
    )


def together(*parts):
    """Add sounds up. Each is a sound, or a pair of seconds to wait and a sound."""
    placed = [(int(p[0] * RATE), p[1]) if isinstance(p, tuple) else (0, p) for p in parts]
    out = np.zeros(max(at + len(x) for at, x in placed))
    for at, x in placed:
        out[at : at + len(x)] += x
    return out


def ear_weight(f):
    """How well an ear hears each frequency (the A curve)."""
    f2 = np.maximum(f, 1.0) ** 2
    return 1.2589 * 12194**2 * f2**2 / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194**2))


def loudness(x):
    """The loudest 50 ms, in dB, as an ear hears them."""
    heard = np.fft.irfft(np.fft.rfft(x, 2 * len(x)) * ear_weight(np.fft.rfftfreq(2 * len(x), 1 / RATE)), 2 * len(x))[: len(x)]
    window = min(len(x), RATE // 20)
    power = np.convolve(heard**2, np.ones(window) / window, "valid").max()
    return 10 * np.log10(power + 1e-12)


def even(x, loops=False):
    """Bring a sound to the loudness that all have, with soft peaks and clean ends."""
    if not loops:
        x = x - np.mean(x)
        edge = min(len(x) // 4, 320)
        x[-edge:] *= np.linspace(1, 0, edge)
        x[:16] *= np.linspace(0, 1, 16)
    for _ in range(4):
        x = x * 10 ** ((LOUDNESS - loudness(x)) / 20)
        x = 0.92 * np.tanh(x / 0.92)
    return x


# ---------- Effects ----------
def shot(v):
    t = times(0.24)
    fly = tone(380 + 2500 * v * fall(t, 0.032), lambda p: saw(p, 6)) * fall(t, 0.05)
    return 0.9 * fly + 0.7 * tone(70 + 170 * fall(t, 0.02)) * fall(t, 0.035) + 0.28 * hiss(len(t), 2500, 12000, int(100 * v)) * fall(t, 0.014)


def shot_scatter(v):
    """Short and heavy, like a door that slams."""
    t = times(0.42)
    fly = tone(170 + 900 * v * fall(t, 0.03), lambda p: saw(p, 8)) * fall(t, 0.07)
    return 0.6 * fly + 1.1 * tone(48 + 150 * v * fall(t, 0.03)) * fall(t, 0.09) + 0.7 * hiss(len(t), 400, 6000, int(110 * v), slope=-1.5) * fall(t, 0.05)


def shot_longshot(v):
    """A sharp crack that rings on for a while."""
    t = times(0.8)
    fly = tone(900 + 4200 * v * fall(t, 0.045), lambda p: saw(p, 4)) * fall(t, 0.08)
    wire = ring(t, [1180 * v, 1770 * v, 2960 * v], 0.3, seed=6)
    return 0.8 * fly + 0.35 * wire + 0.7 * hiss(len(t), 3000, 13000, int(120 * v)) * fall(t, 0.012) + 0.6 * tone(80 + 260 * fall(t, 0.02)) * fall(t, 0.05)


def wall_hit(v):
    t = times(0.2)
    crackle = np.random.default_rng(int(10 * v)).random(len(t)) > 0.985
    sparks = np.convolve(crackle.astype(float), np.exp(-np.arange(90) / 18), "same") * hiss(len(t), 3000, 13000, int(20 * v))
    return 0.35 * hiss(len(t), 1200, 9000, int(30 * v)) * fall(t, 0.022) + 0.4 * sparks * fall(t, 0.06) + 0.35 * tone(900 * v + 900 * fall(t, 0.02)) * fall(t, 0.03)


def robot_hit(v):
    t = times(0.34)
    plate = ring(t, [430 * v, 1010 * v, 1690 * v, 2470 * v, 3580 * v, 5230 * v], 0.1, seed=3)
    return 0.7 * plate + 0.5 * hiss(len(t), 1500, 11000, int(50 * v)) * fall(t, 0.012) + 0.4 * np.sign(tone(np.full(len(t), 95.0))) * fall(t, 0.05)


def out():
    t = times(0.95)
    winding_down = tone(45 + 850 * fall(t, 0.24), lambda p: saw(p, 9)) * (0.75 + 0.25 * np.sign(tone(28 - 18 * t / 0.95))) * fall(t, 0.42)
    return together(0.8 * winding_down, 0.9 * robot_hit(0.8), 0.35 * hiss(len(t), 500, 7000, 5) * fall(t, 0.12))


def motor():
    """Two seconds that run on into themselves: everything in it turns a whole number of times."""
    t = times(2.0)
    turn = 2 * np.pi * t
    hum = sum(np.sin(96 * k * turn + k) / k**1.1 for k in range(1, 9))
    gears = np.sin(1152 * turn + 0.8 * np.sin(12 * turn)) + 0.6 * np.sin(1728 * turn + 0.6 * np.sin(24 * turn)) + 0.35 * np.sin(2880 * turn)
    tyres = hiss(len(t), 350, 9000, 7, slope=-1.5) * (1 + 0.35 * np.sin(12 * turn) + 0.15 * np.sin(24 * turn + 1))
    return 0.35 * hum + 0.22 * gears + 0.5 * tyres


def thump():
    t = times(0.36)
    springs = tone(520 + 260 * np.sin(2 * np.pi * 9 * t)) * rise(t - 0.04, 0.01) * fall(t, 0.09)
    return tone(48 + 95 * fall(t, 0.035)) * fall(t, 0.075) * 1.3 + 0.45 * hiss(len(t), 250, 5000, 9, slope=-2.0) * fall(t, 0.03) + 0.22 * springs


def launch():
    t = times(0.75)
    up = 160 + 1500 * (t / 0.75) ** 1.6
    return tone(up, lambda p: saw(p, 5)) * rise(t, 0.02) * fall(t, 0.3) + 0.4 * tone(1.5 * up) * rise(t, 0.1) * fall(t, 0.25) + 0.4 * hiss(len(t), 900, 9000, 11) * rise(t, 0.06) * fall(t, 0.16)


def portal():
    t = times(0.9)
    sway = 1 + 0.35 * np.sin(2 * np.pi * 7 * t)
    body = tone(620 * sway * (1 + 0.6 * t)) + tone(627 * sway * (1 + 0.55 * t)) + 0.6 * tone(1240 * (2 - sway))
    shimmer = hiss(len(t), 4000, 12000, 13) * (0.5 + 0.5 * np.sin(2 * np.pi * 22 * t))
    return (0.6 * body + 0.5 * shimmer) * rise(t, 0.05) * fall(t, 0.28) + 0.8 * tone(200 * fall(t, 0.3) + 50) * fall(t, 0.15)


def throw():
    t = times(0.3)
    low, high = hiss(len(t), 500, 1800, 15), hiss(len(t), 1500, 6500, 16)
    share = t / 0.3
    return (low * (1 - share) + high * share) * np.sin(np.pi * share) ** 2 + 0.3 * ring(t, [1450, 2900], 0.02)


def bounce(v):
    t = times(0.22)
    return ring(t, [830 * v, 1490 * v, 2310 * v, 3870 * v, 6100 * v], 0.055, seed=4) + 0.9 * tone(110 + 120 * fall(t, 0.01)) * fall(t, 0.03) + 0.4 * hiss(len(t), 2000, 11000, 17) * fall(t, 0.006)


def blast():
    t = times(1.7)
    boom = tone(30 + 65 * fall(t, 0.16), lambda p: np.sin(p) + 0.35 * np.sin(2 * p)) * fall(t, 0.38)
    roar = sum(hiss(len(t), low, high, seed) * fall(t, gone) * size for low, high, seed, gone, size in (
        (60, 400, 21, 0.45, 0.6), (300, 1500, 22, 0.26, 0.55), (1200, 5000, 23, 0.12, 0.5), (4000, 13000, 24, 0.05, 0.5)))
    falling = np.convolve(np.random.default_rng(25).random(len(t)) > 0.9985, np.exp(-np.arange(200) / 40), "same") * hiss(len(t), 1500, 9000, 26)
    return 1.5 * boom + roar + 0.12 * falling * rise(t, 0.2) * fall(t, 0.6)


def smoke():
    """A pop, and then gas that escapes."""
    t = times(1.6)
    gas = hiss(len(t), 900, 7000, 28) * rise(t, 0.05) * fall(t, 0.5) + 0.5 * hiss(len(t), 200, 900, 29) * rise(t, 0.1) * fall(t, 0.6)
    return gas + 0.9 * tone(90 + 90 * fall(t, 0.03)) * fall(t, 0.06)


def sensor():
    """Two short notes that go up."""
    return together(bell(1318.5, 0.35, 0.05), (0.11, bell(1975.5, 0.4, 0.09)))


def reload():
    t = times(0.95)
    click = ring(times(0.09), [1700, 2600, 4300, 7100], 0.014, seed=5) + 0.6 * hiss(int(0.09 * RATE), 2500, 12000, 27) * fall(times(0.09), 0.006)
    charge = tone(260 + 700 * (t / 0.95) ** 1.5, lambda p: saw(p, 6)) * (0.6 + 0.4 * np.sin(2 * np.pi * (14 + 10 * t) * t)) * rise(t, 0.2) * rise(0.9 - t, 0.08)
    return together(1.1 * click, (0.12, 0.9 * click), 0.35 * charge, (0.86, 1.3 * click[: int(0.09 * RATE)]))


def bell(frequency, seconds, gone=0.2):
    t = times(seconds)
    return (np.sin(2 * np.pi * frequency * t + 1.6 * fall(t, 0.05) * np.sin(4 * np.pi * frequency * t)) + 0.3 * np.sin(6 * np.pi * frequency * t) * fall(t, 0.04)) * fall(t, gone) * rise(t, 0.002)


def note(name):
    """The frequency of a note such as A4 or F#3."""
    return 440.0 * 2 ** (("C C#D D#E F F#G G#A A#B ".index(name[:-1].ljust(2)) // 2 - 9) / 12 + int(name[-1]) - 4)


def tune(steps, voice):
    return together(*((at, voice(note(name), length)) for at, name, length in steps))


def flag_taken():
    return tune([(0.0, "A4", 0.5), (0.09, "E5", 0.5), (0.18, "A5", 0.7), (0.18, "C#6", 0.7)], bell)


def flag_dropped():
    return tune([(0.0, "A5", 0.4), (0.12, "E5", 0.4), (0.24, "A4", 0.7), (0.24, "C5", 0.7)], bell)


def brass(frequency, seconds):
    t = times(seconds)
    swell = 3 + 7 * rise(t, 0.05) * fall(t, 0.5)
    phase = 2 * np.pi * frequency * t
    voices = sum(np.sin(k * phase * d + k) / k * np.clip(swell - k + 1, 0, 1) for k in range(1, 11) for d in (0.997, 1.003))
    return voices * rise(t, 0.012) * rise(seconds - t, 0.12) * fall(t, 1.2)


def round_start():
    return together(tune([(0.0, "A5", 0.6), (0.0, "E6", 0.6)], bell), 0.35 * tune([(0.0, "A3", 0.5), (0.0, "E4", 0.5), (0.0, "A4", 0.5)], brass))


def round_won():
    return tune([(0.0, "A3", 0.25), (0.0, "E4", 0.25), (0.17, "C#4", 0.25), (0.17, "A4", 0.25), (0.34, "E4", 0.25), (0.34, "C#5", 0.25),
                 (0.51, "A3", 1.3), (0.51, "A4", 1.3), (0.51, "C#5", 1.3), (0.51, "E5", 1.3)], brass)


def round_lost():
    return tune([(0.0, "E4", 0.35), (0.0, "C4", 0.35), (0.28, "D4", 0.35), (0.28, "B3", 0.35),
                 (0.56, "A3", 1.3), (0.56, "C4", 1.3), (0.56, "E3", 1.3)], brass)


def round_drawn():
    return tune([(0.0, "E4", 0.3), (0.0, "B3", 0.3), (0.25, "E4", 1.0), (0.25, "A3", 1.0), (0.25, "D4", 1.0)], brass)


EFFECTS = {
    "motor": [motor()],
    "landing": [thump()],
    "shot": [shot(1.0), shot(0.95), shot(1.05)],
    "shot_scatter": [shot_scatter(1.0), shot_scatter(0.93), shot_scatter(1.07)],
    "shot_longshot": [shot_longshot(1.0), shot_longshot(1.05)],
    "wall_hit": [wall_hit(1.0), wall_hit(0.85), wall_hit(1.2)],
    "robot_hit": [robot_hit(1.0), robot_hit(1.12)],
    "out": [out()],
    "launch": [launch()],
    "portal": [portal()],
    "throw": [throw()],
    "bounce": [bounce(1.0), bounce(1.1)],
    "blast": [blast()],
    "smoke": [smoke()],
    "sensor": [sensor()],
    "reload": [reload()],
    "flag_taken": [flag_taken()],
    "flag_dropped": [flag_dropped()],
    "capturing": [bell(880.0, 0.3, 0.07)],
    "countdown": [bell(660.0, 0.22, 0.05)],
    "round_start": [round_start()],
    "round_won": [round_won()],
    "round_lost": [round_lost()],
    "round_drawn": [round_drawn()],
    "tagged": [together(bell(1760.0, 0.2, 0.04), (0.06, bell(2637.0, 0.25, 0.05)))],
}
LOOPS = ("motor",)


# ---------- Music ----------
class Song:
    """A loop with two channels. Whatever rings on past its end goes on at its beginning."""

    def __init__(self, beats_a_minute, bars):
        self.beat = 60.0 / beats_a_minute
        self.n = int(round(bars * 4 * self.beat * RATE))
        self.x = np.zeros((self.n, 2))

    def add(self, beat, sound, size=1.0, side=0.0):
        """Put a sound at some beat. ``side`` goes from -1 for left to 1 for right."""
        at = np.arange(len(sound)) + int(round(beat * self.beat * RATE))
        for channel, share in enumerate((np.cos((side + 1) * np.pi / 4), np.sin((side + 1) * np.pi / 4))):
            np.add.at(self.x[:, channel], at % self.n, sound * size * share)


def pad(frequency, seconds, bright, seed):
    """A slow, soft chord note, from saws that are slightly out of tune."""
    t = times(seconds + 1.2)
    phases = np.random.default_rng(seed).uniform(0, 6.28, 3)
    x = sum(np.sin(2 * np.pi * frequency * d * k * t + p * k) / k * np.exp(-frequency * k / bright)
            for d, p in zip((0.996, 1.0, 1.0045), phases) for k in range(1, 13))
    return x * np.sin(0.5 * np.pi * rise(t, 0.7)) ** 2 * np.cos(0.5 * np.pi * rise(t - seconds, 1.2)) ** 2


def pluck(frequency, bright=2600.0, gone=0.22):
    t = times(4 * gone)
    return sum(np.sin(2 * np.pi * frequency * k * t) / k * np.exp(-frequency * k / bright) * fall(t, gone / k**0.6) for k in range(1, 12)) * rise(t, 0.003)


def bass(frequency, seconds, bright=420.0):
    t = times(seconds)
    return sum(np.sin(2 * np.pi * frequency * k * t) / k * np.exp(-frequency * k / (bright * (0.6 + fall(t, 0.12)))) for k in range(1, 9)) * rise(t, 0.006) * rise(seconds - t, 0.03)


def kick():
    t = times(0.32)
    return tone(44 + 110 * fall(t, 0.022)) * fall(t, 0.1)


def hat(gone, seed):
    t = times(5 * gone)
    return hiss(len(t), 6500, 14000, seed) * fall(t, gone)


def clap():
    t = times(0.25)
    return hiss(len(t), 900, 6000, 31) * (fall(t, 0.06) + sum(fall(np.where(t < d, 9, t - d), 0.006) for d in (0.0, 0.011, 0.022)))


CHORDS = {"Am": ("A2", ("A3", "C4", "E4", "B4")), "F": ("F2", ("A3", "C4", "F4", "G4")), "C": ("C2", ("G3", "C4", "E4", "D4")),
          "G": ("G2", ("G3", "B3", "D4", "A4")), "Dm": ("D2", ("A3", "D4", "F4", "E4")), "E": ("E2", ("G#3", "B3", "E4", "D4"))}


def menu_music():
    """A slow night drive."""
    s = Song(96, 16)
    for bar, name in enumerate(["Am", "F", "C", "G", "Am", "F", "Dm", "E"] * 2):
        low, notes = CHORDS[name]
        for i, n in enumerate(notes):
            s.add(4 * bar, pad(note(n), 4 * s.beat, 1500.0, 10 * bar + i), 0.1, side=(-0.7, 0.6, -0.3, 0.8)[i])
        for step, length in ((0, 1.4), (1.5, 0.45), (2.5, 1.2)):
            s.add(4 * bar + step, bass(note(low), length * s.beat), 0.42)
        for step in range(16):
            if bar % 8 < 2 or (3 * step + bar) % 7 > 4:
                continue
            n = notes[(step * 5 + bar) % 4]
            for echo in range(3):
                s.add(4 * bar + step / 4 + 0.75 * echo, pluck(2 * note(n)), 0.085 * 0.45**echo, side=0.6 * (-1) ** (step + echo))
        for beat in range(4):
            s.add(4 * bar + beat, kick(), 0.5 if beat % 2 == 0 else 0.0)
            if bar >= 4:
                s.add(4 * bar + beat + 0.5, hat(0.025, 40 + beat), 0.03, side=0.3)
        if bar >= 8:
            s.add(4 * bar + 1, clap(), 0.045)
            s.add(4 * bar + 3, clap(), 0.045)
    return s.x


def break_music():
    """Between rounds, when there is nothing to listen for: the same night, but running."""
    s = Song(120, 8)
    for bar, name in enumerate(["Am", "F", "C", "G", "Am", "F", "Dm", "E"]):
        low, notes = CHORDS[name]
        for i, n in enumerate(notes):
            s.add(4 * bar, pad(note(n), 4 * s.beat, 1900.0, 100 + 10 * bar + i), 0.08, side=(-0.7, 0.6, -0.3, 0.8)[i])
        for eighth in range(8):
            s.add(4 * bar + eighth / 2, bass(note(low) * (2 if eighth % 4 == 3 else 1), 0.42 * s.beat, 650.0), 0.4)
            s.add(4 * bar + eighth / 2, hat(0.02 if eighth % 2 == 0 else 0.05, 60 + eighth), 0.035, side=0.25)
        for step in range(16):
            s.add(4 * bar + step / 4, pluck(2 * note(notes[(step * 3) % 4]) * (2 if step % 8 > 5 else 1), 3200.0, 0.12), 0.075, side=0.7 * (-1) ** step)
        for beat in range(4):
            s.add(4 * bar + beat, kick(), 0.6)
        for beat in (1, 3):
            s.add(4 * bar + beat, clap(), 0.07)
    return s.x


def hurry_music():
    """The last seconds: a pulse, high enough for a phone and lower than what tells you where a sound comes from."""
    s = Song(120, 4)
    for eighth in range(32):
        root = "A2" if eighth < 16 else "F2" if eighth < 24 else "E2"
        s.add(eighth / 2, bass(note(root) * (2 if eighth % 2 else 1), 0.4 * s.beat, 330.0), 0.5)
        if eighth % 2 == 0:
            s.add(eighth / 2, kick(), 0.55)
            s.add(eighth / 2 + 0.25, kick(), 0.22)
    for bar, name in enumerate(["Am", "Am", "F", "E"]):
        for i, n in enumerate(CHORDS[name][1][:3]):
            s.add(4 * bar, pad(note(n) / 2, 4 * s.beat, 260.0, 200 + 10 * bar + i), 0.16, side=(-0.5, 0.5, 0.0)[i])
    return s.x


MUSIC = {"menu": menu_music, "break": break_music, "hurry": hurry_music}


# ---------- The show at the start and the end of a match, see game/show.py ----------
def drum(size=1.0):
    return size * together(kick(), 0.25 * clap()[: int(0.12 * RATE)])


def deep(frequency, seconds):
    """Low brass that a phone can play, too."""
    return brass(frequency, seconds) + 0.5 * brass(2 * frequency, seconds)


def sneaky(frequency, seconds):
    return pluck(frequency, 3400.0, 0.16)


def beat_of(steps, voice, *drums):
    """A tune with drums. Steps are (seconds, notes, how long)."""
    return together(tune([(at, n, length) for at, names, length in steps for n in names.split()], voice), *((at, drum(0.8)) for at in drums))


def run_of(names, gap, voice, seconds, last):
    """Notes one after the other, of which the last goes on."""
    names = names.split()
    return [(i * gap, n, last if i == len(names) - 1 else seconds) for i, n in enumerate(names)]


TUNES = {  # of the commanders, in the key of the music between rounds, so that they fit on top of it
    "raider": lambda: beat_of(run_of("A4 C5 E5 A5 E5 A5 C6", 0.09, bell, 0.25, 0.8), bell, 0.0, 0.18, 0.36, 0.54),
    "legion": lambda: beat_of([(0.0, "A3 E4", 0.2), (0.22, "A3 E4", 0.2), (0.44, "C4 G4", 0.25), (0.72, "A3 E4 A4 C5", 1.0)], brass, 0.0, 0.22, 0.44, 0.72),
    "phantom": lambda: together(tune([(0.0, "E5", 0.7), (0.3, "D#5", 0.7), (0.6, "C5", 0.9), (0.95, "B5", 1.0)], bell), 0.5 * tune([(0.0, "A3", 1.7)], brass)),
    "bastion": lambda: beat_of([(0.0, "A2 E3", 0.35), (0.42, "A2 E3", 0.35), (0.84, "F2 C3 A3", 1.0)], deep, 0.0, 0.42, 0.84),
    "spider": lambda: beat_of([(i * 0.11, n, 0.3) for i, n in enumerate("A4 B4 C5 B4 D#5 E5 D#5 E5 A5".split())] + [(1.05, "A4 C5 E5", 0.5)], sneaky),
    "hawk": lambda: together(tune([(0.0, "E6", 0.4), (0.12, "D6", 0.4), (0.24, "A5", 0.6), (0.6, "E6", 0.9)], bell), (0.6, 0.6 * tune([(0.0, "A3", 0.9), (0.0, "E4", 0.9), (0.0, "B4", 0.9)], brass))),
    "comet": lambda: beat_of(run_of("A4 B4 C5 D5 E5 F5 G5 A5 B5 C6 E6", 0.05, bell, 0.15, 0.7), bell, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
    "warden": lambda: beat_of([(0.0, "E5", 0.5), (0.3, "C5", 0.5), (0.6, "D5", 0.5), (0.9, "G4 C5", 0.9)], bell, 0.0, 0.6),
    "shade": lambda: 0.8 * tune([(0.0, "A4", 0.9), (0.55, "G#4", 1.1), (0.55, "B4", 1.1)], bell),
    "convoy": lambda: beat_of([(0.0, "F4 A4", 0.16), (0.24, "F4 A4", 0.16), (0.5, "F4 A4 C5", 0.9)], brass, 0.0, 0.24, 0.5),
    "vulture": lambda: beat_of([(0.0, "E4", 0.3), (0.28, "D#4", 0.3), (0.56, "D4", 0.3), (0.84, "A3 C4", 0.9)], brass, 0.84),
    "gambit": lambda: beat_of([(0.0, "A4", 0.3), (0.16, "C5", 0.3), (0.24, "D5", 0.3), (0.4, "D#5", 0.3), (0.48, "E5", 0.3), (0.72, "G5", 0.3), (0.8, "A5 C5", 0.7)], sneaky, 0.0, 0.4, 0.8),
    "jester": lambda: beat_of([(0.0, "E5", 0.2), (0.12, "D#5", 0.2), (0.24, "D5", 0.2), (0.36, "C#5", 0.2), (0.48, "C5", 0.2), (0.72, "G5 C6", 0.15), (0.9, "C5 E5", 0.6)], bell, 0.0, 0.24, 0.48, 0.72, 0.9),
    "drifter": lambda: tune([(0.0, "A4", 0.6), (0.3, "E5", 0.6), (0.45, "D5", 0.6), (0.75, "C5", 0.6), (1.05, "A4", 0.9), (1.05, "E4", 0.9)], bell),
    "team": lambda: beat_of([(0.0, "A3 E4 A4", 0.25), (0.25, "C4 G4 C5", 0.25), (0.5, "E4 B4 E5", 0.9)], brass, 0.0, 0.25, 0.5),
}


def show_intro():
    """A roll of drums, and the curtain goes up."""
    t = times(1.0)
    roll = hiss(len(t), 180, 2400, 77) * (0.35 + 0.65 * rise(t, 1.0)) * (0.55 + 0.45 * np.sign(np.sin(2 * np.pi * 17 * t))) * rise(1.0 - t, 0.02)
    return together(0.5 * roll, (1.0, drum(1.2)), (1.0, tune([(0.0, n, 0.28) for n in ("A3", "E4", "A4")] + [(0.3, n, 1.2) for n in ("F3", "C4", "A4", "C5", "F5")], brass)), (1.3, drum(1.2)))


def show_outro():
    """What a winner gets to hear."""
    song = [(0.0, "A3 E4 A4", 0.2), (0.25, "A3 E4 A4", 0.2), (0.5, "C4 G4 C5", 0.35), (0.9, "D4 A4 D5", 0.35), (1.3, "E4 B4 E5", 0.35), (1.7, "A3 E4 C#5 A5", 1.8)]
    shine = tune(run_of("A5 C#6 E6 A6", 0.08, bell, 0.5, 1.2), bell)
    return together(beat_of(song, brass, 0.0, 0.25, 0.5, 0.9, 1.3, 1.7), (1.75, 0.5 * shine))


EFFECTS.update({"show_intro": [show_intro()], "show_outro": [show_outro()], **{f"show_{name}": [make()] for name, make in TUNES.items()}})
PLAIN = tuple(name for name in EFFECTS if name.startswith("show_"))  # never heard through a wall or from behind


# ---------- Files ----------
def samples(x):
    return np.round(np.clip(x, -1, 1) * 32767).astype("<i2")


def save_wav(path, x):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(samples(x).tobytes())


def save_music(path, x):
    """Save a loop with a little of its end before it and of its beginning after it."""
    level = 10 * np.log10(np.mean([np.mean(np.fft.irfft(np.fft.rfft(c) * ear_weight(np.fft.rfftfreq(len(c), 1 / RATE)), len(c)) ** 2) for c in x.T]))
    x = 0.92 * np.tanh(x * 10 ** ((-23.0 - level) / 20) / 0.92)
    around = np.concatenate([x[-LEAD:], x, x[:LEAD]])
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "2", "-i", "-",
         "-c:a", "libvorbis", "-q:a", "2", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-map_metadata", "-1", str(path)],
        input=samples(around).tobytes(), check=True,
    )


def main():
    OUT.mkdir(exist_ok=True)
    for old in [*OUT.glob("*.wav"), *OUT.glob("*.ogg")]:
        old.unlink()
    for name, takes in EFFECTS.items():
        for i, x in enumerate(takes):
            save_wav(OUT / f"{name}_{i + 1}.wav", even(x, loops=name in LOOPS))
    songs = {}
    for name, make in MUSIC.items():
        x = make()
        songs[name] = len(x)
        save_music(OUT / f"music_{name}.ogg", x)
    about = "Written by tools/make_sounds.py. effects: how many takes there are of each. plain: those that do not come from any place. music: how many samples a loop has, after the lead."
    (OUT / "sounds.json").write_text(json.dumps(
        {"about": about, "rate": RATE, "effects": {k: len(v) for k, v in EFFECTS.items()}, "loops": list(LOOPS), "plain": list(PLAIN), "lead": LEAD, "music": songs}, indent=2) + "\n")
    print(f"{sum(f.stat().st_size for f in OUT.iterdir()) / 1024:.0f} KB in {OUT}")


if __name__ == "__main__":
    sys.exit(main())
