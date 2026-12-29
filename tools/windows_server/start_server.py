"""Runs the server on a Windows computer that someone is sitting at.

It says in plain words where to connect and who comes and goes, and keeps the
rest in server-log.txt. It also asks Windows not to slow the game down or fall
asleep. Takes the same options as server.py.
"""
from __future__ import annotations

import ctypes
import ipaddress
import re
import socket
import sys
import time
from pathlib import Path
from typing import List, Optional, TextIO

HOME = ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("172.16.0.0/12"), ipaddress.ip_network("192.168.0.0/16")
TAILSCALE = ipaddress.ip_network("100.64.0.0/10")


def addresses() -> List[str]:
    """Return this computer's addresses that others at home may reach, the likeliest first."""
    found = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))  # sends nothing, but tells which address we would use
            found.append(s.getsockname()[0])
        except OSError:
            pass
    try:
        found += socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        pass
    return [a for a in dict.fromkeys(found) if any(ipaddress.ip_address(a) in net for net in (*HOME, TAILSCALE))]


def where_to_connect(port: int, found: List[str]) -> str:
    at_home = [a for a in found if ipaddress.ip_address(a) not in TAILSCALE]
    lines = ["", "  Laser Tag is running. Choose this computer from the list in the game, or fill in:", ""]
    if at_home:
        lines.append(f"      Server address   {at_home[0]}")
        lines.append(f"      Port             {port}")
        lines += [f"      (if that does not work, try {a})" for a in at_home[1:]]
        lines += ["", "  Everyone has to be on the same Wi-Fi as this computer."]
    else:
        lines.append("  This computer does not seem to be on a home network. Connect it to the Wi-Fi and start again.")
    lines += [f"  Over Tailscale: {a}" for a in found if a not in at_home]
    lines += ["  Keep this window open. Close it to stop the server.", ""]
    return "\n".join(lines)


def in_plain_words(line: str) -> Optional[str]:
    """Return what to show of a line that the server prints, or None for what only the log needs."""
    if m := re.match(r"\[join\] pid=(\d+) name=(.*) team=(RED|BLUE)$", line):
        return None if re.fullmatch(r"Bot[RB]\d+", m[2]) else f"{m[2]} joined the {m[3].lower()} team"
    if m := re.match(r"\[leave\] pid=(\d+) name=(.*)$", line):
        return None if re.fullmatch(r"Bot[RB]\d+", m[2]) else f"{m[2]} left"
    if m := re.match(r"\[match\] on to (.*)$", line):
        return f"Next arena: {m[1].capitalize()}"
    if m := re.match(r"\[task:.*crashed: (.*)$", line):
        return f"Something went wrong: {m[1]}"
    return None


class Log:
    """Takes everything that is printed, and passes on to the window what people want to know."""

    def __init__(self, file: TextIO, window: TextIO) -> None:
        self._file, self._window, self._rest = file, window, ""

    def write(self, text: str) -> int:
        *lines, self._rest = (self._rest + text).split("\n")
        for line in lines:
            self._file.write(f"{time.strftime('%H:%M:%S')} {line}\n")
            said = in_plain_words(line)
            if said:
                self.say(f"{time.strftime('%H:%M')}  {said}")
        return len(text)

    def say(self, text: str) -> None:
        print(text, file=self._window, flush=True)

    def flush(self) -> None:
        self._file.flush()


class Pace:
    """Tells whether the computer keeps up with the game."""

    EVERY = 20.0  # seconds

    def __init__(self, log: Log, hz: float) -> None:
        self._log, self._hz, self._good = log, hz, None
        self._begin()

    def _begin(self) -> None:
        self._steps, self._worst, self._since, self._last, self._worked = 0, 0.0, time.perf_counter(), time.perf_counter(), time.thread_time()

    def step(self) -> None:
        now = time.perf_counter()
        self._steps, self._worst, self._last = self._steps + 1, max(self._worst, now - self._last), now
        span = now - self._since
        if span < self.EVERY:
            return
        rate, busy = self._steps / span, (time.thread_time() - self._worked) / span
        print(f"[pace] {rate:.1f} steps a second of {self._hz:.0f}, {100 * busy:.0f}% busy, longest gap {1000 * self._worst:.0f} ms")
        good = rate > 0.95 * self._hz
        if good != self._good:
            self._log.say(f"{time.strftime('%H:%M')}  " + (
                f"This computer keeps up well ({100 * busy:.0f}% busy)" if good else
                f"This computer is too slow just now: {rate:.0f} steps a second instead of {self._hz:.0f}. Plug it in and close other programs"))
        self._good = good
        self._begin()

    def pause(self) -> None:
        """Between two matches nothing happens, which says nothing about the computer."""
        self._begin()


def ask_windows() -> None:
    """Ask for exact timing and full speed, not to sleep, and not to stop when someone clicks in the window."""
    class Throttling(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    kernel, winmm = ctypes.WinDLL("kernel32"), ctypes.WinDLL("winmm")
    kernel.GetCurrentProcess.restype = kernel.GetStdHandle.restype = ctypes.c_void_p
    me, keyboard = ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_void_p(kernel.GetStdHandle(ctypes.c_ulong(-10 & 0xFFFFFFFF)))
    mode, never = ctypes.c_ulong(), Throttling(1, 1 | 4, 0)  # neither saving power nor a rough clock
    for ask in (
        lambda: winmm.timeBeginPeriod(1),
        lambda: kernel.SetThreadExecutionState(ctypes.c_ulong(0x80000001)),  # stay awake until we stop
        lambda: kernel.SetPriorityClass(me, ctypes.c_ulong(0x8000)),  # a little above normal
        lambda: kernel.SetProcessInformation(me, 4, ctypes.byref(never), ctypes.sizeof(never)),
        lambda: kernel.GetConsoleMode(keyboard, ctypes.byref(mode)) and kernel.SetConsoleMode(keyboard, ctypes.c_ulong(mode.value & ~0x40 | 0x80)),
    ):
        try:
            ask()
        except (AttributeError, OSError) as e:  # an older Windows, and it works without
            print(f"[windows] {e!r}")


def main() -> int:
    file = open(Path(__file__).resolve().parents[1] / "server-log.txt", "w", encoding="utf-8", errors="replace", buffering=1)
    window = sys.stdout
    log = Log(file, window)
    sys.stdout = sys.stderr = log
    print(f"[windows] Python {sys.version}, {sys.platform}, asked for {sys.argv[1:]}")
    log.say("Getting ready. This can take a minute the first time...")
    if sys.platform == "win32":
        ask_windows()
    import server

    pace: List[Pace] = []
    told: List[bool] = []
    tick, make = server.LaserTagServer.tick, server.LaserTagServer.__init__

    def new_match(self, cfg, *more, **options) -> None:
        make(self, cfg, *more, **options)
        if pace:
            pace[0].pause()
            return
        pace.append(Pace(log, float(cfg["server"]["tick_hz"])))

    def step(self, *args) -> None:
        if not told:  # the game only begins once players can connect
            told.append(True)
            log.say(where_to_connect(self.cfg["server"]["port"], addresses()))
        tick(self, *args)
        pace[0].step()

    server.LaserTagServer.__init__, server.LaserTagServer.tick = new_match, step
    try:
        server.main()
        return 0
    except SystemExit as e:
        if isinstance(e.code, str):
            log.say(e.code)
        return 0 if e.code in (None, 0) else 1
    except OSError as e:
        print(f"[windows] {e!r}")
        busy = getattr(e, "winerror", None) == 10048 or "address already in use" in str(e).lower() or "10048" in str(e)
        log.say("The server is already running in another window" if busy else f"Something went wrong: {e}")
        return 1
    except Exception as e:
        import traceback

        traceback.print_exc()
        log.say(f"Something went wrong: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
