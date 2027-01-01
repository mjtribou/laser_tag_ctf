"""Plays a match on a computer: puts every noise where it was, as heard from where you look.

game/noise.py says how loud things are, and game/noise_finder.py what there is to
hear. The Android app mixes its own sound (Mixer.kt). Here OpenAL does that, which
comes with Panda3D and knows how a head changes a sound if you wear headphones. It
cannot take the treble out of a sound though, so a duller copy is made of each
when it is first needed: for what is behind a wall, far away or behind you.
"""
from __future__ import annotations

import io
import itertools
import json
import math
import os
import random
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
from panda3d.core import (
    AudioManager, AudioSound, Datagram, Filename, MovieAudio, VirtualFileMountRamdisk, VirtualFileSystem,
)

from game.blasters import NOISES, USUAL
from game.noise import Cell, Noise, Point, heard, wall_between
from game.noise_finder import NoiseFinder, OwnNoises

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "sounds"
MADE = "/laser-tag-sounds"  # where the duller copies are, in memory
DULL_STEPS, BEHIND_STEPS = 4, 2  # how many shades there are between clear and dull, and between in front and behind
MOST_VOICES = 48
HURRY = 10.0  # seconds of a round that have music again
MOTOR_REACH = 32.0
# How loud your own noises are to yourself, next to those of someone right beside you.
OWN = {**{kind: 0.5 for kind in NOISES.values()}, "motor": 0.15, "landing": 0.6, "launch": 0.8, "portal": 0.8, "throw": 0.8, "reload": 0.7, "out": 0.8}
OWN_HIT = 10.0  # metres; however far away a robot is, you hear that you hit it
_folders = itertools.count()


def set_up_openal(audio: Mapping[str, Any]) -> None:
    """Choose between sound for headphones and for speakers. Call before Panda3D starts.

    With "auto", OpenAL finds out by itself, which it can do on Windows.
    """
    headphones = audio.get("headphones", "auto")
    if not isinstance(headphones, bool) or "ALSOFT_CONF" in os.environ:
        return
    with tempfile.NamedTemporaryFile("w", prefix="laser-tag-", suffix=".conf", delete=False) as f:
        f.write(f"[general]\nhrtf = {str(headphones).lower()}\nstereo-mode = {'headphones' if headphones else 'speakers'}\n")
    os.environ["ALSOFT_CONF"] = f.name


def music_for(update: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Return which music fits what is going on, if any. There is none while there is something to listen for."""
    if update is None:
        return "menu"
    rounds = update.get("rounds")
    if update.get("match_over") or (rounds and rounds["phase"] != "live"):
        return "break"
    return "hurry" if rounds and rounds["seconds"] <= HURRY else None


class Shade(NamedTuple):
    dull: int = 0
    behind: int = 0
    placed: bool = True  # False for what is right where you are, or nowhere


INSIDE = Shade(placed=False)
OWN_MOTOR = Shade(dull=2, placed=False)  # felt more than heard, so that it does not cover the treble of others


def shade_for(dull: float, ahead: float) -> Shade:
    """Return which copy of a sound to play. ``ahead`` is 1 for straight ahead and -1 for straight behind."""
    return Shade(round(dull * DULL_STEPS), round((0.5 * (1.0 - ahead)) ** 1.3 * BEHIND_STEPS))


def treble_left(f: np.ndarray, shade: Shade) -> np.ndarray:
    """How much of each frequency is left. The same filters as in the Android app's Mixer.kt and Ears.kt."""
    wall = 1.0 / (1.0 + 1j * f / (15000.0 * (420.0 / 15000.0) ** (shade.dull / DULL_STEPS)))
    low = 1.0 / (1.0 + 1j * f / 2500.0)
    treble = 1.12 * (0.3 / 1.12) ** (shade.behind / BEHIND_STEPS)
    return wall**2 * (low + treble * (1.0 - low)) ** 2


class SoundBoard:
    """All sounds and music, and what is playing. Works without a sound card too, silently."""

    def __init__(self, audio: Mapping[str, Any]) -> None:
        self.muted = bool(audio.get("muted", False))
        self.effects, self.music = (max(0.0, min(1.0, float(audio.get(name, audio.get("master", usual))))) for name, usual in (("effects", 0.8), ("music", 0.6)))
        self.manager = AudioManager.createAudioManager()
        self.manager.setConcurrentSoundLimit(0)
        self.manager.audio3dSetDropOffFactor(0.0)  # game/noise.py knows how loud things are
        # The listener stays where it is, and sounds are placed around it: right, ahead and up.
        self.manager.audio3dSetListenerAttributes(0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1)
        self.list = json.loads((FOLDER / "sounds.json").read_text())
        self.rate = int(self.list["rate"])
        self._folder = f"{MADE}/{next(_folders)}"
        self._files = VirtualFileSystem.getGlobalPtr()
        self._files.mount(VirtualFileMountRamdisk(), Filename(self._folder), 0)
        self._takes: Dict[str, List[np.ndarray]] = {}
        self._made: Dict[Tuple[str, int, Shade], Filename] = {}
        self._free: Dict[Tuple[Any, ...], List[AudioSound]] = {}
        self._playing: List[Tuple[AudioSound, Tuple[Any, ...]]] = []
        self._songs: Dict[str, AudioSound] = {}
        self._songs_made: Dict[str, Filename] = {}
        self._lock = threading.Lock()  # for making one file
        self._preparing: Optional[threading.Thread] = None
        self._closed = False
        self._loud: Dict[str, float] = {}  # of the songs that play
        self._song: Optional[str] = None
        self._crowd = 0.0  # how loud the effects are, to make room for them

    # ---------- Files ----------
    def _take(self, name: str, take: int) -> np.ndarray:
        if name not in self._takes:
            self._takes[name] = []
            for i in range(self.list["effects"][name]):
                with wave.open(str(FOLDER / f"{name}_{i + 1}.wav")) as f:
                    self._takes[name].append(np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768.0)
        return self._takes[name][take]

    def _write(self, name: str, x: np.ndarray, channels: int) -> Filename:
        data = io.BytesIO()
        with wave.open(data, "wb") as f:
            f.setnchannels(channels)
            f.setsampwidth(2)
            f.setframerate(self.rate)
            f.writeframes((np.clip(x, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        path = Filename(f"{self._folder}/{name}.wav")
        self._files.writeFile(path, data.getvalue(), False)
        return path

    def _file(self, name: str, take: int, shade: Shade) -> Filename:
        key = (name, take, shade._replace(placed=True))
        with self._lock:
            if key not in self._made:
                x = self._take(name, take)
                n = len(x) if name in self.list["loops"] else len(x) + 512  # a loop has to run on into itself
                x = np.fft.irfft(np.fft.rfft(x, n) * treble_left(np.fft.rfftfreq(n, 1.0 / self.rate), shade), n)
                self._made[key] = self._write(f"{name}_{take}_{shade.dull}_{shade.behind}", x, 1)
            return self._made[key]

    def prepare(self) -> None:
        """Make all copies and open the music beside the game, or it would stand still for a moment later."""
        self._preparing = threading.Thread(target=self._prepare, daemon=True)
        self._preparing.start()

    def _prepare(self) -> None:
        for name in self.list["music"]:
            self._make_song(name)
        shades = [Shade(dull, behind) for dull in range(DULL_STEPS + 1) for behind in range(BEHIND_STEPS + 1)]
        for shade in shades:
            for name, takes in self.list["effects"].items():
                if name in self.list["plain"] and shade != shades[0]:
                    continue
                for take in range(takes):
                    if self._closed:
                        return
                    self._file(name, take, shade)
                    time.sleep(0.001)  # let the game go first

    def _song_file(self, name: str) -> Optional[Filename]:
        """Return the file with a loop, or None while it is still being made."""
        if name not in self._songs_made and (self._preparing is None or not self._preparing.is_alive()):
            self._make_song(name)
        return self._songs_made.get(name)

    def _make_song(self, name: str) -> None:
        """Cut one round of a loop out of its file, which goes on for a while on both sides of it."""
        length, lead = self.list["music"][name], self.list["lead"]
        cursor = MovieAudio.get(Filename.fromOsSpecific(str(FOLDER / f"music_{name}.ogg"))).open()
        parts, channels, left = [], cursor.audioChannels(), length + lead
        while left > 0:
            data = Datagram()
            cursor.readSamples(min(left, 4096), data)
            part = np.frombuffer(data.getMessage(), "<i2")
            if not len(part):
                break
            parts.append(part)
            left -= len(part) // channels
            time.sleep(0)
        x = np.concatenate(parts).reshape(-1, channels)[-length:]
        self._songs_made[name] = self._write(f"music_{name}", x.ravel() / 32768.0, channels)

    # ---------- Effects ----------
    def start(self, name: str, take: int, shade: Shade, volume: float, pitch: float = 1.0, loop: bool = False) -> Optional[AudioSound]:
        """Get a sound ready to play, or return None if it is not worth it."""
        if volume <= 0.0 or (len(self._playing) >= MOST_VOICES and not loop):
            return None
        key = (name, take, shade)
        free = self._free.setdefault(key, [])
        sound = free.pop() if free else self.manager.getSound(self._file(name, take, shade), shade.placed)
        sound.setLoop(loop)
        sound.setPlayRate(pitch)
        self.set_volume(sound, volume)
        if not loop:
            self._playing.append((sound, key))
        return sound

    def give_back(self, sound: AudioSound, name: str, take: int, shade: Shade) -> None:
        """Stop a loop, and keep it for the next time."""
        sound.stop()
        self._free.setdefault((name, take, shade), []).append(sound)

    def set_volume(self, sound: AudioSound, volume: float) -> None:
        self._crowd = max(self._crowd, volume)
        sound.setVolume(0.0 if self.muted else min(1.0, volume * self.effects**2 * 1.3))

    # ---------- Music ----------
    def play_music(self, name: Optional[str]) -> None:
        self._song = name

    def update(self, dt: float) -> None:
        """Move on. Call once a frame."""
        if self._closed:
            return
        for sound, key in [p for p in self._playing if p[0].status() != AudioSound.PLAYING]:
            self._free[key].append(sound)
        self._playing = [p for p in self._playing if p[0].status() == AudioSound.PLAYING]
        self._crowd *= math.exp(-dt / 0.35)
        if self._song is not None and self._song not in self._loud:
            if self._song not in self._songs and self._song_file(self._song) is not None:
                self._songs[self._song] = self.manager.getSound(self._song_file(self._song), False)
                self._songs[self._song].setLoop(True)
            if self._song in self._songs:
                self._loud[self._song] = 0.0
                self._songs[self._song].setVolume(0.0)
                self._songs[self._song].play()
        size = 0.0 if self.muted else self.music**2 * (1.0 - 0.65 * min(1.0, self._crowd / 0.35))
        for name, loud in list(self._loud.items()):
            loud += max(-2.0 * dt, min(2.0 * dt, (name == self._song) - loud))
            self._loud[name] = loud
            self._songs[name].setVolume(loud * size)
            if loud <= 0.0 and name != self._song:
                self._songs[name].stop()
                del self._loud[name]
        self.manager.update()

    def close(self) -> None:
        self._closed = True
        if self._preparing is not None:
            self._preparing.join(2.0)
        self.manager.stopAllSounds()
        self._songs.clear()
        self._loud.clear()
        self._free.clear()
        self._playing.clear()
        self.manager.shutdown()
        self._files.unmountPoint(Filename(self._folder))


class Ear(NamedTuple):
    """Where you listen from, and which way you face, in radians."""

    at: Point
    yaw: float
    pitch: float

    def towards(self, spot: Point) -> Tuple[Point, float]:
        """Return the direction of a place, as parts to the right, ahead and up, and how far it is."""
        dx, dy, dz = (b - a for a, b in zip(self.at, spot))
        far = math.hypot(dx, dy, dz)
        if far < 0.05:
            return (0.0, 1.0, 0.0), far
        sin, cos, up, level = math.sin(self.yaw), math.cos(self.yaw), math.sin(self.pitch), math.cos(self.pitch)
        right, forward = dx * cos + dy * sin, -dx * sin + dy * cos
        return (right / far, (forward * level + dz * up) / far, (dz * level - forward * up) / far), far


class _Motor:
    def __init__(self) -> None:
        self.wall, self.checked = 0.0, 0.0
        self.strength = 0.0
        self.sounds: Dict[Shade, AudioSound] = {}
        self.share: Dict[Shade, float] = {}  # how far each has faded in


class MatchSounds:
    """Everything there is to hear in one match."""

    def __init__(self, board: SoundBoard, solid: Set[Cell], cube: float, capture_points: Sequence[Point], gameplay: Mapping[str, Any],
                 me: Optional[int] = None, team: Optional[int] = None) -> None:
        self.board, self._solid, self._cube, self._me = board, solid, cube, me
        run = float(gameplay.get("run_speed", 7.0))
        self.finder = NoiseFinder(solid, cube, capture_points, run, me, team)
        self._own = OwnNoises(run, float(gameplay.get("jump_speed", 3.0)))
        self._waiting: Deque[Mapping[str, Any]] = deque()
        self._now: List[Noise] = []
        self._time = 0.0
        self._motors: Dict[Optional[int], _Motor] = {}
        self._placed: List[Tuple[AudioSound, Point]] = []  # sounds that go on while you turn
        self._turn: Dict[str, int] = {}

    # ---------- What there is to hear ----------
    def take(self, update: Mapping[str, Any]) -> None:
        """Take an update from the server, to be heard once its time has come. May be called from another thread."""
        self._waiting.append(update)

    def own(self, kind: str, at: Point) -> None:
        """Hear something that you do at once."""
        self._now.append(Noise(kind, at, 1.0, self._me))
        if kind == "throw":
            self.finder.already(kind, at)

    def own_shot(self, eye: Point, end: Point, victim: Optional[int], hit: bool, blaster: str = USUAL) -> None:
        self.own(NOISES[blaster], eye)
        if hit:
            if victim is not None:
                share = min(1.0, OWN_HIT / max(1e-6, math.dist(eye, end)))
                end = tuple(a + (b - a) * share for a, b in zip(eye, end))
            self._now.append(self.finder.struck(eye, end, victim))

    # ---------- Every frame ----------
    def frame(self, dt: float, shown: float, ear: Ear, places: Mapping[int, Point], me: Optional[Tuple[Point, Point, bool]]) -> None:
        """Play what is new. ``shown`` is the moment on the screen, ``places`` are the other robots, and ``me``
        is where you are, how fast you go and whether you crouch, or None while you are not playing."""
        self._time += dt
        while self._waiting and self._waiting[0]["time"] <= shown:
            self._now += self.finder.hear(self._waiting.popleft())
        if me is None:
            self._own.stop()
        else:
            for noise in self._own.move(*me):
                near = math.dist(noise.at, me[0]) < 1.0
                self._now.append(noise._replace(pid=self._me) if near else noise)
                if noise.kind != "landing":
                    self.finder.already(noise.kind, noise.at)
        for noise in self._now:
            self._play(noise, ear)
        self._now.clear()
        self._placed = [p for p in self._placed if p[0].status() == AudioSound.PLAYING]
        for sound, at in self._placed:
            self._put(sound, ear.towards(at)[0])
        self._roll(dt, ear, places)

    @staticmethod
    def _put(sound: AudioSound, way: Point) -> None:
        sound.set3dAttributes(*way, 0.0, 0.0, 0.0)

    def _play(self, noise: Noise, ear: Ear) -> None:
        takes = self.board.list["effects"].get(noise.kind)
        if not takes:
            return
        own = noise.pid is not None and noise.pid == self._me and noise.kind in OWN
        take = self._turn[noise.kind] = (self._turn.get(noise.kind, -1) + 1) % takes
        pitch = 1.0
        if noise.kind == "capturing":
            pitch = 2.0 ** (2.0 * noise.much - 1.5)  # goes up as time runs out
        elif noise.kind in (*NOISES.values(), "wall_hit", "robot_hit", "bounce", "landing"):
            pitch = random.uniform(0.96, 1.04)
        if noise.at is None or own:
            sound = self.board.start(noise.kind, take, INSIDE, heard(noise.kind, 0.0, 0.0, noise.much).strength * (OWN[noise.kind] if own else 1.0), pitch)
            if sound is not None:
                sound.play()
            return
        way, far = ear.towards(noise.at)
        left = heard(noise.kind, far, 0.0, noise.much)
        if left.strength > 0.0:  # only then is it worth looking for walls
            left = heard(noise.kind, far, wall_between(self._solid, self._cube, ear.at, noise.at), noise.much)
        sound = self.board.start(noise.kind, take, shade_for(left.dull, way[1]), left.strength, pitch)
        if sound is not None:
            self._put(sound, way)
            sound.play()
            self._placed.append((sound, noise.at))

    # ---------- Motors ----------
    def _roll(self, dt: float, ear: Ear, places: Mapping[int, Point]) -> None:
        for pid, (at, much) in self.finder.motors.items():
            x, y, z = places.get(pid, at)
            way, far = ear.towards((x, y, z + 0.5))  # its head is the last to go behind a wall
            motor = self._motors.setdefault(pid, _Motor())
            left = heard("motor", far, 0.0, much)
            if left.strength > 0.0:
                # Look a few times a second, and not for all of them in the same frame.
                if self._time - motor.checked > 0.08:
                    motor.wall, motor.checked = wall_between(self._solid, self._cube, ear.at, (x, y, z + 0.5)), self._time
                left = heard("motor", far, motor.wall, much)
            self._keep_rolling(motor, dt, way, left.strength, shade_for(left.dull, way[1]), 0.72 + 0.38 * much**0.37 + 0.013 * (pid * 7 % 9 - 4))
        for pid in [p for p in self._motors if p is not None and p not in self.finder.motors]:
            self._keep_rolling(self._motors[pid], dt, None, 0.0, None, 1.0)
            if not self._motors[pid].sounds:
                del self._motors[pid]
        mine = self._own.motor
        self._keep_rolling(
            self._motors.setdefault(None, _Motor()), dt, None, heard("motor", 0.0, 0.0, mine).strength * OWN["motor"], OWN_MOTOR, 0.72 + 0.38 * mine**0.37)

    def _keep_rolling(self, motor: _Motor, dt: float, way: Optional[Point], strength: float, shade: Optional[Shade], pitch: float) -> None:
        """Move one motor on. When it goes behind a wall, one copy of its sound fades into another."""
        if strength > 0.0:
            motor.strength = strength
            if shade not in motor.sounds:
                sound = self.board.start("motor", 0, shade, strength, pitch, loop=True)
                if sound is not None:
                    motor.sounds[shade], motor.share[shade] = sound, 0.0
                    sound.setTime(random.uniform(0.0, 1.9))
                    sound.play()
        for key, sound in list(motor.sounds.items()):
            wanted = 1.0 if key == shade and strength > 0.0 else 0.0
            share = motor.share[key]
            share = motor.share[key] = share + max(-dt / 0.08, min(dt / 0.08, wanted - share))
            if share <= 0.0 and wanted == 0.0:
                self.board.give_back(sound, "motor", 0, key)
                del motor.sounds[key], motor.share[key]
                continue
            self.board.set_volume(sound, math.sqrt(share) * motor.strength)
            sound.setPlayRate(pitch)
            if way is not None:
                self._put(sound, way)

    def stop(self) -> None:
        for motor in self._motors.values():
            for shade, sound in motor.sounds.items():
                self.board.give_back(sound, "motor", 0, shade)
        self._motors.clear()
