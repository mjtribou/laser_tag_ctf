"""Shares matches out among worker processes, on this computer and on any others that come to help.

A league started with ``--helpers`` opens a door for them: a socket in the folder
of its run, which only its owner may use. On another computer with the same code:

    python -m training.crew HOST:/path/to/training/runs/NAME/helpers.sock --workers 13

Helpers may come and go at any time. What one had not finished is played elsewhere.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import queue
import socket
import subprocess
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import replace
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from .plan import KINDS
from .rollout import Game, Played, play

ROOT = Path(__file__).resolve().parents[1]
BEAT = 10.0  # seconds between signs of life from a helper
GONE = 60.0  # without any, it is gone


def fingerprint() -> str:
    """Return a mark of the code and arenas here. Helpers with others would play a different game."""
    files = [ROOT / "server.py", *(f for d in ("common", "engine", "game", "training", "world") for f in (ROOT / d).rglob("*.py"))]
    files += [ROOT / "configs" / "defaults.json", *(ROOT / "configs" / "maps").rglob("*.json")]
    marks = [f"{f.relative_to(ROOT)} {hashlib.md5(f.read_bytes()).hexdigest()}" for f in files if f.exists()]
    return hashlib.md5("\n".join(sorted(marks)).encode()).hexdigest()


def one_thread() -> None:
    """Workers are many, so each keeps to one thread, and gives way to anything else."""
    os.nice(10)


class Pool:
    """Worker processes on this computer.

    They start out sharing the arenas in memory, and slowly end up with a copy
    each, so they are replaced after a few matches.
    """

    name = "this computer"

    def __init__(self, workers: int, each: int, kind: Optional[str], tell: Callable[..., None]) -> None:
        import multiprocessing

        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"  # read by the workers when they start
        # The arenas of this kind of game are loaded beforehand
        os.environ["LASER_TAG_WARM"] = ",".join((*KINDS[kind].arenas, *KINDS[kind].held_back)) if kind else ""
        os.environ["LASER_TAG_SPOTS"] = "1" if kind and KINDS[kind].spots else ""
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(["training.warm"])
        self.size, self.busy, self.heard, self._tell = workers, set(), float("inf"), tell
        self._pool = context.Pool(workers, one_thread, maxtasksperchild=each)

    def give(self, key: Any, task: Callable, game: Any) -> None:
        self._pool.apply_async(task, (game,), callback=lambda played: self._tell("played", self, key, played),
                               error_callback=lambda error: self._tell("failed", self, key, error))

    def close(self) -> None:
        self._pool.terminate()
        self._pool.join()


class Helper:
    """Another computer that has come to the door."""

    def __init__(self, line, name: str, size: int, tell: Callable[..., None]) -> None:
        self.name, self.size, self.busy, self.heard, self._tell, self._line = name, size, set(), time.monotonic(), tell, line
        self._has: Set[str] = set()  # network files
        self._post: queue.Queue = queue.Queue()  # nobody waits here for a slow line
        for work in (self._send, self._listen):
            threading.Thread(target=work, daemon=True).start()

    def give(self, key: Any, task: Callable, game: Any) -> None:
        for file in _files(game):
            if file not in self._has:
                self._has.add(file)
                self._post.put(("file", file, Path(file).read_bytes()))
        self._post.put(("play", key, task, game))

    def dismiss(self) -> None:
        self._post.put(("leave",))

    def _send(self) -> None:
        try:
            while True:
                self._line.send(self._post.get())
        except (OSError, EOFError, ValueError):
            pass  # whoever listens will notice

    def _listen(self) -> None:
        try:
            while True:
                what, *more = self._line.recv()
                self.heard = time.monotonic()
                if what != "alive":
                    self._tell(what, self, *more)
        except Exception:
            self._tell("left", self)

    def close(self) -> None:
        self._line.close()


def _files(game: Any) -> List[str]:
    return [f for f in (game.red.file, game.blue.file, *game.fighters, *game.duels) if f] if isinstance(game, Game) else []


class Crew:
    """Everyone who plays matches.

    If a worker is lost, because the machine ran out of memory for example, its
    match is given up and the rest go on.
    """

    def __init__(self, workers: int, matches_each: int = 10, patience: float = 240.0, kind: Optional[str] = "classic",
                 door: Optional[Path] = None) -> None:
        if not workers and door is None:
            raise ValueError("a crew needs workers, or a door for helpers")
        self._workers, self._each, self._kind, self._patience = workers, matches_each, kind, patience
        self._events: queue.Queue = queue.Queue()  # only ``play`` changes who is here and what they do
        self._teams: List[Any] = []
        self._batch, self._door = 0, None
        self._start()
        if door is not None:
            Path(door).unlink(missing_ok=True)
            before = os.umask(0o177)  # for the owner alone: whoever gets in can run code here
            try:
                self._door = Listener(str(door), "AF_UNIX")
            finally:
                os.umask(before)
            threading.Thread(target=self._welcome, args=(fingerprint(),), daemon=True).start()

    def _start(self) -> None:
        if self._workers:
            self._teams.insert(0, Pool(self._workers, self._each, self._kind, self._tell))

    def _tell(self, what: str, team: Any, *more: Any) -> None:
        self._events.put((what, team, *more))

    def _welcome(self, code: str) -> None:
        while True:
            try:
                line = self._door.accept()
            except OSError:
                return  # the door is closed
            try:
                hello = line.recv()
                same = hello["code"] == code
                line.send({"kind": self._kind, "each": self._each} if same else {"no": "its code or arenas are not the same as here"})
                if same:
                    self._tell("joined", Helper(line, hello["name"], hello["workers"], self._tell))
                else:
                    print(f"{hello['name']} cannot help: its code or arenas are not the same as here", flush=True)
            except Exception as error:
                print(f"Somebody at the door did not get in: {error!r}", flush=True)

    def look_again(self) -> None:
        """Something that matches were waiting for is ready. May be called from another thread."""
        self._tell("look again", None)

    def play(self, games: Iterable[Any], task: Callable = play, ready: Optional[Callable[[Any], Any]] = None):
        """Yield matches as they finish.

        ``ready`` is asked before a match starts, and returns it as it is to be
        played, or None if it has to wait. Others go first then.
        """
        games = list(games)
        waiting, left, failures = deque(range(len(games))), set(range(len(games))), Counter()
        self._batch += 1
        for team in self._teams:
            team.busy.clear()  # of matches that nobody waits for any more
        moved, alone = time.monotonic(), False
        while left:
            for team in self._teams:
                while waiting and len(team.busy) < team.size:
                    n = self._next(waiting, games, ready)
                    if n is None:
                        break
                    team.busy.add(n)
                    team.give((self._batch, n), task, games[n])
            try:
                what, team, *more = self._events.get(timeout=min(1.0, self._patience))
            except queue.Empty:
                what = ""
            now = time.monotonic()
            if what == "joined":
                self._teams.append(team)
                print(f"{team.name} is here to help, with {team.size} workers", flush=True)
            elif what and team in self._teams:
                if what == "left":
                    waiting.extendleft(self._lose(team, left, "has left"))
                elif what == "enough":
                    team.size = 0
                elif more[0][0] == self._batch and more[0][1] in left:
                    n = more[0][1]
                    team.busy.discard(n)
                    if what == "played":
                        left.discard(n)
                        moved = now
                        if isinstance(more[1], Played):
                            more[1].game = games[n]  # as it is known here
                        yield more[1]
                        moved += time.monotonic() - now
                    else:
                        failures[n] += 1
                        if isinstance(team, Pool) or failures[n] == 3:
                            raise more[1]
                        waiting.appendleft(n)
                        waiting.extendleft(self._lose(team, left, f"failed: {more[1]!r}"))
            for team in list(self._teams):
                if time.monotonic() - team.heard > GONE:
                    waiting.extendleft(self._lose(team, left, "does not answer"))
                elif not team.size and not team.busy:
                    team.dismiss()
                    self._teams.remove(team)
                    print(f"{team.name} is done helping", flush=True)
            if not self._teams:
                if not alone:
                    print("Nobody is here to play. Waiting for helpers.", flush=True)
                alone, moved = True, time.monotonic()
            else:
                alone = False
            if time.monotonic() - moved > self._patience:
                print(f"No match has finished for {self._patience:.0f} s, after {len(games) - len(left)}. Going on with new workers.", flush=True)
                for team in self._teams:
                    team.close()
                self._teams = []
                self._start()
                return

    @staticmethod
    def _next(waiting: deque, games: List[Any], ready: Optional[Callable[[Any], Any]]) -> Optional[int]:
        """Take the first match that can start."""
        if ready is None:
            return waiting.popleft()
        for n in waiting:
            game = ready(games[n])
            if game is not None:
                games[n] = game
                waiting.remove(n)
                return n
        return None

    def _lose(self, team: Any, left: Set[int], why: str) -> List[int]:
        """Go on without a helper. Returns the matches that it leaves behind."""
        print(f"{team.name} {why}", flush=True)
        self._teams.remove(team)
        team.close()
        return sorted(team.busy & left, reverse=True)

    def __enter__(self) -> "Crew":
        return self

    def __exit__(self, *_: Any) -> None:
        if self._door:
            self._door.close()
        for team in self._teams:
            team.close()


# ---------- On the other computer ----------
def help_out(door: str, workers: int, minutes: float = 0.0, name: str = "") -> None:
    """Play matches for a crew until it closes, or for so many minutes and what is under way by then."""
    with tempfile.TemporaryDirectory(prefix="helper-") as folder:
        tunnel, host = None, ""
        if ":" in door:
            (host, there), door = door.split(":", 1), str(Path(folder) / "door")
            tunnel = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                                       "-L", f"{door}:{there}", host], stdin=subprocess.DEVNULL)
            until = time.monotonic() + 30.0
            while not Path(door).exists():
                if tunnel.poll() is not None or time.monotonic() > until:
                    tunnel.kill()
                    raise ConnectionError(f"cannot reach {host}")
                time.sleep(0.1)
        try:
            _help(Client(door, "AF_UNIX"), Path(folder), workers, minutes, name or socket.gethostname())
        finally:
            if tunnel:
                tunnel.terminate()
                tunnel.wait()


def _help(line, folder: Path, workers: int, minutes: float, name: str) -> None:
    line.send({"code": fingerprint(), "workers": workers, "name": name})
    answer = line.recv()
    if "no" in answer:
        raise SystemExit(f"Not wanted: {answer['no']}")
    print(f"Helping with {workers} workers", flush=True)
    sending, files, over = threading.Lock(), {}, threading.Event()

    def send(*message: Any) -> None:
        with sending:
            line.send(message)

    def tell(what: str, _: Any, key: Any, value: Any) -> None:
        try:
            send(what, key, value)
        except OSError:
            pass  # the crew is gone, which is noticed below
        except Exception as error:  # it cannot be sent
            send("failed", key, RuntimeError(repr(error)))

    def beat() -> None:
        until = time.monotonic() + minutes * 60 if minutes else float("inf")
        try:
            while not over.wait(BEAT):
                send("alive")
                if time.monotonic() > until:
                    until = float("inf")
                    send("enough")
        except OSError:
            pass

    pool = Pool(workers, answer["each"], answer["kind"], tell)
    threading.Thread(target=beat, daemon=True).start()
    try:
        while True:
            what, *more = line.recv()
            if what == "leave":
                break
            if what == "file":
                files[more[0]] = str(folder / f"{len(files)}.npz")
                Path(files[more[0]]).write_bytes(more[1])
            else:
                key, task, game = more
                if _files(game):
                    game = replace(game, **{side: replace(p, file=files.get(p.file, "")) for side, p in (("red", game.red), ("blue", game.blue))},
                                   fighters=tuple(files.get(f, "") for f in game.fighters), duels=tuple(files.get(f, "") for f in game.duels))
                pool.give(key, task, game)
    except (EOFError, OSError):
        print("The crew has stopped", flush=True)
    finally:
        over.set()
        pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("door", help="socket of the crew to help, after HOST: if it is on another computer")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--minutes", type=float, default=0.0, help="stop after this long, and what is under way by then")
    parser.add_argument("--name", default="", help="to be known by")
    args = parser.parse_args()
    help_out(args.door, args.workers, args.minutes, args.name)


if __name__ == "__main__":
    # Under its own name, so that both sides mean the same classes
    from training.crew import main as run

    run()
