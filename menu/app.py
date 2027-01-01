"""The menu's window: where to play and under which name, the ladder, servers and settings."""
from __future__ import annotations

import asyncio
import queue
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from direct.showbase.ShowBase import ShowBase
from panda3d.core import CardMaker, ClockObject, WindowProperties
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from game.ladder.visit import PORT as LADDER_PORT
from render.icons import LONG
from render.sounds import SoundBoard
from server_browser_utils import KNOWN_SERVERS_FILE, gather_servers, load_known_servers, save_known_servers

from .ladder_page import LadderPage
from .look import BLUE, DARK, DIM, GRAY, GREEN, ORANGE, PINK, WHITE, Sheet, sharp_letters, texture
from .memory import Choices, recall, remember
from .robot_page import RobotPage
from .settings_page import draw_settings

KEYS = (  # keys, or pictures of the mouse; pictures of what they are for; and words
    ("W A S D", "", "move"), ("Space", "", "jump"), ("Shift", "", "walk, which nobody hears"), (":mouse", "", "look around"), (":mouse left", "", "shoot"),
    (":mouse right", "blast", "throw: hold for farther"), ("1 2 3", "pulse,scatter,longshot", ""), ("4 5 6", "blast,smoke,sensor", ""), ("Tab", "bars", "scores"), ("H", "people", "commander's hints"),
    ("N - +", "map", "mini map, and its zoom"), ("R", "star", "MMR in the scores"), ("M", "speaker", "sound"), ("Esc", "gear", "menu"),
)
AGAIN = 6.0  # seconds until it looks for servers again
ROWS = 7  # servers in the list


def people_in(entry: Mapping[str, Any]) -> str:
    """Say in a few words what goes on at a server."""
    if not entry.get("online"):
        return "does not answer"
    info = entry.get("info") or {}
    players = info.get("players") if isinstance(info.get("players"), dict) else {}
    people, robots = players.get("humans"), players.get("bots")
    if people is None:
        return "is there"
    if not people:
        return f"{robots} robots are playing" if robots else "nobody is playing"
    return ("1 person is playing" if people == 1 else f"{people} people are playing") + (f", with {robots} robots" if robots else "")


def backdrop() -> Image.Image:
    """Draw what is behind the menu: two beams that cross in the night."""
    w, h = 960, 540
    image = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(image)
    for y in range(h):
        t = y / h
        draw.line((0, y, w, y), (int(13 + 10 * t), int(13 + 8 * t), int(28 + 26 * t)))
    light = Image.new("RGB", (w, h))
    beams = ImageDraw.Draw(light)
    for wide, strong in ((26, 0.35), (7, 1.0)):
        beams.line((-20, h + 60, w * 0.80, -40), tuple(int(c * strong) for c in (150, 34, 24)), wide)
        beams.line((w + 20, h + 20, w * 0.34, -40), tuple(int(c * strong) for c in (26, 64, 160)), wide)
    return ImageChops.add(image, light.filter(ImageFilter.GaussianBlur(9)).point(lambda v: int(v * 0.55)))


class MenuApp(ShowBase):
    """Run it, and then look at ``wanted``: the server to go to, or None if the player would rather not play."""

    def __init__(self, cfg: Mapping[str, Any], choices: Choices, name: str, start_match: Callable[[str, Mapping[str, Any]], subprocess.Popen],
                 known_path: str = KNOWN_SERVERS_FILE, page: str = "home", ladder: Optional[Tuple[str, int]] = None) -> None:
        ShowBase.__init__(self)
        self.disableMouse()
        self.set_background_color(0.05, 0.05, 0.1, 1)
        self.wanted: Optional[Dict[str, Any]] = None
        self.choices, self.name = choices, name
        self._start_match, self._only_ladder = start_match, ladder
        server = cfg.get("server", {})
        self._default_port, self._discovery_port = int(server.get("port", 50007)), int(server.get("lan_discovery_port", 50000))
        self._known_path, self._known = known_path, load_known_servers(known_path)
        self._servers: Optional[List[Dict[str, Any]]] = None  # None while nobody has had time to answer
        self._ladders: List[Tuple[str, int]] = []  # found on the local network
        self._answers: "queue.Queue[List[Dict[str, Any]]]" = queue.Queue()
        self._asking, self._ask_at = False, 0.0
        last = recall("last_server") or {}
        self._chosen: Optional[str] = f"{last['host']}:{last['port']}" if last.get("host") and last.get("port") else None
        self._notice, self._code_for = "", ""  # the server whose join code is shown

        sharp_letters()
        behind = CardMaker("behind")
        behind.setFrameFullscreenQuad()
        card = self.render2d.attachNewNode(behind.generate())
        card.setTexture(texture(backdrop()))
        card.setBin("background", -100)
        card.setDepthTest(False)
        card.setDepthWrite(False)

        self.sound_board = SoundBoard(choices.settings().get("audio", {}))
        self.sound_board.play_music("menu")
        choices.watchers.append(self._changed)
        self.sheet = Sheet(self)
        self.ladder: Optional[LadderPage] = None
        self.robot: Optional[RobotPage] = None
        self._colors = cfg.get("colors", {})
        self._page, self._drawn = page, False
        self._fields: Dict[str, Any] = {}
        self.accept("escape", self._back)
        self.accept("aspectRatioChanged", self.sheet.fit)
        self.taskMgr.add(self._update, "menu")

    def finalizeExit(self) -> None:
        self.taskMgr.stop()  # ends run(), rather than the whole program

    def cleanup(self) -> None:
        self.taskMgr.remove("menu")  # all apps share one task manager, and this would go on during the match
        self.choices.watchers.remove(self._changed)
        if self.ladder is not None:
            self.ladder.close()
        self.sound_board.close()

    # ---------- Going round ----------
    def go_to(self, page: str) -> None:
        """Show another page, with the next frame."""
        self._keep_fields()
        if self.robot is not None:
            self.robot.close()
            self.robot = None
        self._page, self._drawn, self._notice = page, False, ""

    def _redraw(self) -> None:
        self._keep_fields()
        self._drawn = False

    def _back(self) -> None:
        if self.ladder is not None:
            self.ladder.back()
        elif self._page == "home":
            self.userExit()
        else:
            self.go_to("home")

    def _leave_ladder(self) -> None:
        self.ladder.close()
        self.ladder = None
        self.userExit() if self._only_ladder else self.go_to("home")

    def _update(self, task: Any) -> Any:
        clock = ClockObject.getGlobalClock()
        busy = self.ladder is not None and self.ladder.playing
        self.sound_board.play_music(None if busy else "menu")
        self.sound_board.update(clock.getDt())
        clock.setMode(ClockObject.MLimited)
        clock.setFrameRate(8 if busy else 60)  # the match needs the computer more
        self._look_for_servers()
        if not self._drawn:
            self._drawn = True
            self.sheet.clear()
            self._fields = {}
            {"home": self._home, "servers": self._servers_page, "add": self._add_page, "settings": self._settings_page, "ladder": self._ladder_page, "robot": self._robot_page}[self._page]()
        if self.ladder is not None:
            self.ladder.update()
        if self.robot is not None:
            self.robot.update(clock.getDt())
        return task.cont

    def _to_front(self) -> None:
        wanted = WindowProperties()
        wanted.setForeground(True)
        self.win.requestProperties(wanted)

    def _changed(self, name: str, value: Any) -> None:
        """Do at once what the player has set."""
        if name == "audio.muted":
            self.sound_board.muted = bool(value)
        elif name in ("audio.effects", "audio.music"):
            setattr(self.sound_board, name.split(".")[1], float(value))
        elif name == "video.fullscreen":
            fill_screen(self, bool(value), self.choices)

    # ---------- Servers ----------
    def _look_for_servers(self) -> None:
        try:
            found = self._answers.get_nowait()
        except queue.Empty:
            pass
        else:
            self._asking, self._ask_at = False, time.monotonic() + AGAIN
            ladder = [e for e in found if (e.get("info") or {}).get("ladder")]
            self._ladders = [(e["host"], e["port"]) for e in ladder]
            found = [e for e in found if e not in ladder]
            new = [(e["key"], e["name"], people_in(e)) for e in found]
            if self._servers is None or new != [(e["key"], e["name"], people_in(e)) for e in self._servers]:
                self._servers = found
                if self._page in ("home", "servers") and self.ladder is None:
                    self._redraw()
        if not self._asking and time.monotonic() >= self._ask_at and not (self.ladder is not None and self.ladder.playing):
            self._asking = True
            known = [dict(k) for k in self._known]

            def ask() -> None:
                try:
                    found = asyncio.run(gather_servers(known, self._default_port, self._discovery_port, 1.5))
                except Exception as e:
                    print(f"[menu] could not look for servers: {e!r}")
                    found = self._servers or []
                self._answers.put(found)

            threading.Thread(target=ask, daemon=True).start()

    def _target(self) -> Optional[Dict[str, Any]]:
        """Return the server that Play goes to: the one chosen last if it is known, or else the first that answers."""
        servers = self._servers or []
        return next((e for e in servers if e["key"] == self._chosen), None) or next((e for e in servers if e["online"]), None) or next(iter(servers), None)

    def _choose(self, entry: Mapping[str, Any]) -> None:
        self._chosen = entry["key"]
        remember("last_server", {"host": entry["host"], "port": entry["port"]})
        self._redraw()

    def _play(self, watch: bool = False) -> None:
        self._keep_fields()
        entry = self._target()
        if entry is None:
            self.go_to("servers")
            return
        self.wanted = {"host": entry["host"], "port": entry["port"], "spectator": watch}
        self.userExit()

    def _keep_fields(self) -> None:
        """Remember what was typed on this page."""
        if "name" in self._fields:
            name = self._fields["name"].get().strip()[:24]
            if name and name != self.name:
                self.name = name
                remember("name", name)
        if "code" in self._fields:
            entry, codes, code = self._target(), dict(recall("join_codes") or {}), self._fields["code"].get().strip()
            if entry is not None and entry["key"] == self._code_for and code != codes.get(entry["key"], ""):
                codes.pop(entry["key"], None)
                remember("join_codes", {**codes, **({entry["key"]: code} if code else {})})

    # ---------- Pages ----------
    def _home(self) -> None:
        s, entry = self.sheet, self._target()
        s.text("LASER TAG", -1.5, 0.79, 0.17, WHITE)
        s.text("Attack and defend, five against five", -1.49, 0.64, 0.05, DIM)
        s.text("Your name", -1.49, 0.485, 0.045)
        self._fields["name"] = s.entry(-1.1, 0.535, 1.1, self.name, 0.05, 24)
        where = "Looking for a server…" if self._servers is None else "Choose a server first" if entry is None else f"{entry['name']}: {people_in(entry)}"
        s.button("Play", -1.5, 0.38, 1.5, 0.25, BLUE, self._play, 0.1, where)
        s.button("Ladder", -1.5, 0.09, 1.5, 0.2, ORANGE, lambda: self.go_to("ladder"), 0.075, "Matches against robots that are as good as you, alone or with friends")
        for i, (name, then) in enumerate((("Watch", lambda: self._play(True)), ("Servers", lambda: self.go_to("servers")), ("Settings", lambda: self.go_to("settings")))):
            s.button(name, -1.5 + 0.51 * i, -0.16, 0.48, 0.15, GRAY, then)
        s.button("Your robot", -1.5, -0.34, 0.99, 0.15, GRAY, lambda: self.go_to("robot"))
        s.button("Quit", -0.48, -0.34, 0.48, 0.15, DARK, self.userExit, 0.045)
        s.plate(0.14, 0.84, 1.36, 1.56)
        for i, (keys, pictures, what) in enumerate(KEYS):
            x, y = 0.2, 0.755 - 0.1075 * i
            for key in [keys] if keys[0] == ":" else keys.split():
                x += (s.icon(key[1:], x, y, 0.078, WHITE) if key[0] == ":" else s.key(key, x, y, 0.075)) + 0.012
            x = 0.58
            for picture in filter(None, pictures.split(",")):
                x += s.icon(picture, x, y, 0.1 if picture in LONG else 0.065, WHITE) + 0.03
            s.text(what, x, y, 0.045)

    def _servers_page(self) -> None:
        s, chosen = self.sheet, self._target()
        s.text("Servers", -1.5, 0.8, 0.1, WHITE)
        servers = self._servers or []
        if not servers:
            s.text("Looking for servers…" if self._servers is None else "None found on this network. Add one that you know the address of.", -1.49, 0.62, 0.05)
        for i, e in enumerate(servers[:ROWS]):
            s.button(e["name"], -1.5, 0.68 - 0.165 * i, 2.1, 0.15, BLUE if e is chosen else GRAY, lambda e=e: self._choose(e), 0.055, f"{e['host']}:{e['port']}   {people_in(e)}", align="left", picture="signal" if e["online"] else "cross")
        if len(servers) > ROWS:
            s.text(f"and {len(servers) - ROWS} more", -1.49, 0.68 - 0.165 * ROWS - 0.05, 0.045, DIM)
        x, w = 0.72, 0.78
        s.button("Play here", x, 0.68, w, 0.15, GREEN, self._play, on=chosen is not None)
        s.button("Add a server", x, 0.5, w, 0.13, GRAY, lambda: self.go_to("add"))
        saved = chosen is not None and bool(chosen.get("manual"))
        s.button("Remove it from the list", x, 0.34, w, 0.13, GRAY, lambda: self._remove(chosen), 0.048, on=saved)
        if chosen is not None:
            self._code_for = chosen["key"]
            s.text("Join code, if it asks for one", x, 0.1, 0.045)
            self._fields["code"] = s.entry(x, 0.05, w, str((recall("join_codes") or {}).get(chosen["key"], "")), 0.05)
        s.button("Back", x, -0.5, w, 0.13, GRAY, self._back)

    def _add_page(self) -> None:
        s = self.sheet
        s.text("Add a server", -0.6, 0.55, 0.09, WHITE)
        if self._notice:
            s.text(self._notice, -0.6, 0.43, 0.045, PINK)
        s.text("Address, such as 192.168.1.20 or my.server:50007", -0.6, 0.33, 0.045)
        address = s.entry(-0.6, 0.28, 1.2, "", 0.05, 120, lambda _: add(), focus=True)
        s.text("Name, if you like", -0.6, 0.08, 0.045)
        name = s.entry(-0.6, 0.03, 1.2, "", 0.05, 40, lambda _: add())

        def add() -> None:
            host, port = split_address(address.get(), self._default_port)
            if not host:
                self._notice, self._drawn = "Type the address of the computer that runs the game", False
                return
            label = name.get().strip()
            self._known = [k for k in self._known if (k.get("host"), int(k.get("port") or self._default_port)) != (host, port)]
            self._known.append({"host": host, "port": port, **({"label": label} if label else {})})
            save_known_servers(self._known_path, self._known)
            self._chosen, self._servers, self._ask_at = f"{host}:{port}", None, 0.0
            remember("last_server", {"host": host, "port": port})
            self.go_to("servers")

        s.button("Add", -0.6, -0.16, 0.58, 0.14, GREEN, add)
        s.button("Back", 0.02, -0.16, 0.58, 0.14, GRAY, lambda: self.go_to("servers"))

    def _remove(self, entry: Mapping[str, Any]) -> None:
        host, port = entry.get("saved_host") or entry["host"], int(entry.get("saved_port") or entry["port"])
        self._known = [k for k in self._known if (k.get("host"), int(k.get("port") or self._default_port)) != (host, port)]
        save_known_servers(self._known_path, self._known)
        self._servers, self._chosen, self._ask_at = [e for e in self._servers or [] if e is not entry], None, 0.0
        self._redraw()

    def _settings_page(self) -> None:
        self.sheet.text("Settings", -1.5, 0.8, 0.1, WHITE)
        self.sheet.plate(-1.56, 0.68, 3.12, 1.16)
        draw_settings(self.sheet, self.choices, -1.5, 0.59, 3.0, self._redraw)
        self.sheet.button("Back", -1.5, -0.54, 0.78, 0.13, GRAY, self._back)

    def _robot_page(self) -> None:
        if self.robot is None:
            self.robot = RobotPage(self, self.sheet, self.name, self._colors, self._redraw, self._back, self.choices.settings().get("profile", {}).get("headgear"))
        self.robot.draw()

    def _ladder_page(self) -> None:
        entry, usual = self._target(), recall("ladder")
        places = [self._only_ladder] if self._only_ladder else [
            *([(entry["host"], LADDER_PORT)] if entry else []), *([(str(usual[0]), int(usual[1]))] if isinstance(usual, list) and len(usual) == 2 else []), *self._ladders,
            *((str(k["host"]), LADDER_PORT) for k in self._known)]
        self.ladder = LadderPage(self.sheet, places, self._start_match, self._leave_ladder, self._to_front)


def fill_screen(app: Any, on: bool, choices: Choices) -> None:
    """Go to the full screen or back to a window, and remember the size for the next match."""
    size = (app.pipe.getDisplayWidth(), app.pipe.getDisplayHeight()) if on else tuple(choices.get("video.window") or (1280, 720))
    if on and "video.window" not in choices.made:
        choices.set("video.window", list(choices.get("video.resolution") or (1280, 720)))
    choices.set("video.resolution", list(size))
    wanted = WindowProperties()
    wanted.setFullscreen(on)
    wanted.setSize(*size)
    app.win.requestProperties(wanted)


def split_address(text: str, port: int) -> Tuple[str, int]:
    """Split an address that may have a port in it, such as "10.0.0.5:50007"."""
    text = text.strip()
    host, colon, given = text.rpartition(":")
    if colon and ":" not in host and given.isdigit() and 0 < int(given) < 65536:
        return host.strip(), int(given)
    return text.strip("[]"), port
