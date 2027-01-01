"""The ladder in the menu: how you stand, and the way into a match against robots that are about as good as you are.

The Android app has the same in LadderActivity.kt.
"""
from __future__ import annotations

import math
import subprocess
import threading
from functools import lru_cache
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

from panda3d.core import Texture
from PIL import Image, ImageDraw

from game.ladder import secret as sec
from game.ladder.visit import State, Visit, find

from .look import BLUE, DIM, GOLD, GRAY, GREEN, PALE, PINK, RED, WHITE, Sheet, texture
from .memory import recall, remember

LEAGUE_COLORS = ((214, 140, 84), (196, 206, 220), (255, 200, 70), (110, 226, 214), (120, 176, 255), (206, 140, 255), (255, 120, 110))


def stars_of(you: Mapping[str, Any]) -> int:
    """Return all stars so far, to compare with."""
    return int(you["number"]) * (int(you["of"]) + 1) + int(you["stars"])


@lru_cache(maxsize=40)
def badge(number: int, stars: int, of: int, progress: float) -> Texture:
    """Draw a league's badge with the stars in it, and how far the next star is. It is 2.4 wide and 1.64 high, for 100 dots each."""
    s = 4
    image = Image.new("RGBA", (240 * s, 164 * s), (255, 255, 255, 0))
    draw, color = ImageDraw.Draw(image), LEAGUE_COLORS[max(0, min(number, len(LEAGUE_COLORS) - 1))]

    def curve(a, b, c):  # from a to c, pulled towards b
        return [tuple((1 - t) ** 2 * p + 2 * t * (1 - t) * q + t * t * r for p, q, r in zip(a, b, c)) for t in (i / 20 for i in range(21))]

    shield = [(62, 10), (120, 3), (178, 10), *curve((178, 78), (170, 116), (120, 136)), *curve((120, 136), (70, 116), (62, 78))]
    shield = [(x * s, y * s) for x, y in shield]
    draw.polygon(shield, tuple(c // 4 for c in color) + (255,))
    draw.line([*shield, shield[0], shield[1]], color + (255,), 5 * s, "curve")
    for i in range(of):
        cx, cy = 120 + (i - (of - 1) / 2) * 34, 80
        star = [((cx + r * math.cos(a)) * s, (cy + r * math.sin(a)) * s) for k in range(10) for a, r in ((-math.pi / 2 + k * math.pi / 5, 15 if k % 2 == 0 else 6.75),)]
        draw.polygon(star, (255, 205, 80, 255) if i < stars else (255, 255, 255, 60))
    draw.rounded_rectangle((10 * s, 150 * s, 230 * s, 160 * s), 5 * s, (255, 255, 255, 60))
    draw.rounded_rectangle((10 * s, 150 * s, (10 + max(10, 220 * progress)) * s, 160 * s), 5 * s, color + (255,))
    return texture(image.resize((480, 328), Image.Resampling.LANCZOS))


class LadderPage:
    """Draws on a sheet whenever something has changed. ``leave`` goes back to the menu, and ``start_match`` plays one in a window of its own."""

    def __init__(self, sheet: Sheet, places: Sequence[Tuple[str, int]], start_match: Callable[[str, Mapping[str, Any]], subprocess.Popen], leave: Callable[[], Any], ask_for_attention: Callable[[], Any]) -> None:
        self.sheet, self._places, self._start_match, self._leave, self._ask_for_attention = sheet, list(places), start_match, leave, ask_for_attention
        self.visit: Optional[Visit] = None
        self.match: Optional[subprocess.Popen] = None
        self.young = False  # as someone new has ticked it
        self._looking: Optional[threading.Thread] = None
        self._place: Optional[Tuple[str, int]] = None
        self._shown: Any = None
        self._gone_to: Any = None  # the last match that was started
        self._page: Callable[[], None] = self._draw_state
        self._asked_when = ""
        self._names: List[str] = []
        self._kept = recall("ladder_code")
        self.enter()

    # ---------- Coming and going ----------
    def enter(self, code: Optional[str] = None) -> None:
        """Go to the lobby with the account of this computer, or one that is made now."""
        if self.visit is not None:
            self.visit.close()
        self._code = code or (recall("ladder_code") if sec.read_code(recall("ladder_code") or "") else None) or sec.new_code()
        self.visit, self._page, self._names = None, self._draw_state, []
        if self._place is not None:
            self._visit()
            return

        def look() -> None:
            self._place = find(self._places)

        self._looking = threading.Thread(target=look, daemon=True)
        self._looking.start()

    def _visit(self) -> None:
        self.visit = Visit(*self._place, self._code).start()

    def close(self) -> None:
        if self.visit is not None:
            self.visit.close()

    @property
    def playing(self) -> bool:
        return self.match is not None

    def back(self) -> None:
        """Go one step back: from a question to the page, and from there to the menu."""
        if self.playing:
            return
        if self._page != self._draw_state:
            self._show(self._draw_state)
        else:
            self._leave()

    def update(self) -> None:
        """Call it every frame."""
        if self._looking is not None and not self._looking.is_alive():
            self._looking = None
            if self._place is not None:
                remember("ladder", list(self._place))
                self._visit()
        state = self._state()
        if self.match is not None and self.match.poll() is not None:
            self.match = None
            self._ask_for_attention()
        if state.kind == "home" and self._kept != self._code:
            self._kept = self._code
            remember("ladder_code", self._code)  # there is an account that it belongs to
        if state.kind == "forgotten":
            remember("ladder_code", None)
            self._leave()
            return
        if state.kind == "go" and state.go is not self._gone_to and self.match is None:
            self._gone_to = state.go
            self._page = self._draw_state
            self.match = self._start_match(self._place[0], state.go)
        if self._page != self._draw_state and state.kind != self._asked_when:
            self._show(self._draw_state)  # there is something more important than the question now
        now = (state, self.playing) if self._page == self._draw_state else ()  # a question stays as it is until it is answered
        if self._shown is None or now != self._shown:
            self._shown = now
            self.sheet.clear()
            self._page()

    def _state(self) -> State:
        if self.visit is not None:
            return self.visit.state
        return State("connecting") if self._looking is not None else State("lost", notice="There is no ladder here. It runs on the same computer as the game: choose that one under Servers")

    def _show(self, page: Callable[[], None]) -> None:
        self._page, self._shown, self._asked_when = page, None, self._state().kind

    def _then(self, do: Callable[..., Any], *what: Any) -> Callable[..., None]:
        """Return something for a button: do this, and go back to the page."""
        def press(*_: Any) -> None:
            self._show(self._draw_state)
            do(*what)
        return press

    # ---------- What it shows ----------
    def _draw_state(self) -> None:
        state = self._state()
        if self.playing:
            self._say("Your match is going on in its own window")
        elif state.kind == "connecting":
            self._say("Looking for the ladder…", ("Back", GRAY, self._leave))
        elif state.kind == "new":
            self._welcome()
        elif state.kind == "home":
            self._home(state)
        elif state.kind == "go":
            self._say("Your match is going on", ("Back to the match", GREEN, self.visit.play), ("Back to the menu", GRAY, self._leave))
        else:
            self._say(state.notice, ("Try again", BLUE, self.enter), ("Back", GRAY, self._leave))

    def _say(self, what: str, *buttons: Tuple[str, Any, Callable[[], Any]], more: str = "") -> None:
        self.sheet.text(what, 0, 0.3, 0.07, WHITE, "middle", 2.4)
        if more:
            self.sheet.text(more, 0, 0.12, 0.045, PALE, "middle", 1.8)
        for i, (name, color, then) in enumerate(buttons):
            self.sheet.button(name, -0.45, -0.1 - 0.17 * i, 0.9, 0.14, color, then)

    def _welcome(self) -> None:
        s = self.sheet
        s.text("Who are you?", -1.5, 0.7, 0.09, WHITE)
        s.text("Choose a name. You can change it later.", -1.5, 0.57, 0.05)
        self._offer_names(-1.5, 0.45, lambda name: self.visit.begin(name, self.young), self._draw_state)
        s.switch("I am new to games like this, or under 9:", 0.3, 0.42, 1.2, self.young, self._tick)
        s.text("start with easy robots", 0.3, 0.35, 0.045)
        s.button("I have a code", 0.3, 0.2, 1.2, 0.13, GRAY, lambda: self._show(self._ask_for_code))
        s.button("Back", 0.3, 0.04, 1.2, 0.13, GRAY, self._leave)

    def _tick(self, on: bool) -> None:
        self.young = on
        self._show(self._draw_state)

    def _offer_names(self, x: float, y: float, then: Callable[[str], Any], page: Callable[[], None]) -> None:
        self._names = self._names or self.visit.some_names(8)
        for i, name in enumerate(self._names):
            self.sheet.button(name, x + 0.82 * (i % 2), y - 0.16 * (i // 2), 0.78, 0.13, BLUE, self._then(then, name), 0.048)

        def others() -> None:
            self._names = []
            self._show(page)

        self.sheet.button("Other names", x, y - 0.16 * ((len(self._names) + 1) // 2), 0.78, 0.13, GRAY, others, 0.048)

    def _home(self, state: State) -> None:
        s, you, last, group = self.sheet, state.you, state.last, state.group
        gained = stars_of(last["after"]) - stars_of(last["before"]) if last else 0
        if not last:
            about = f"{you['rounds']} rounds played, {you['won']} won" if you["rounds"] else "Your first match finds out how good you are"
        elif gained > 0:
            about = f"Welcome to {you['league']}!" if last["after"]["number"] > last["before"]["number"] else "You got a star!" if gained == 1 else f"You got {gained} stars!"
        else:
            about = f"Last match: {last['won']} rounds won, {last['lost']} lost"
        middle = -0.8
        s.plate(-1.5, 0.82, 1.4, 1.64)
        s.picture(badge(you["number"], you["stars"], you["of"], you["progress"]), middle, 0.35, 1.08, 0.74)
        s.text(you["league"], middle, 0.545, 0.08, tuple(c / 255 for c in LEAGUE_COLORS[min(you["number"], 6)]) + (1.0,), "middle")
        s.text(you["name"], middle, -0.16, 0.085, WHITE, "middle")
        s.text(about, middle, -0.3, 0.05, GOLD if gained > 0 else PALE, "middle", 1.3)
        if recall("show_ratings", False) and you.get("rating") is not None:
            change = round(last["after"]["rating"]) - round(last["before"]["rating"]) if last and last["before"].get("rating") is not None and last["after"].get("rating") is not None else 0
            s.text(f"MMR {round(you['rating'])}" + (f"  ({change:+d})" if last else ""), middle, -0.42, 0.05, PALE, "middle")
        x, w, y = 0.1, 1.4, 0.82
        if state.notice:
            s.text(state.notice, x, 0.9, 0.045, PINK, wrap=w)
        together, busy = bool(group) and len(group["members"]) > 1, state.waiting or bool(group and group["busy"])
        s.button("Getting the robots ready…" if state.waiting else "Play together" if together else "Play", x, y, w, 0.26, GREEN, self.visit.play, 0.09, "" if busy else "Attack and defend, five against five", on=not busy)
        y -= 0.33
        if not group:
            s.button("Play with friends", x, y, 0.68, 0.14, BLUE, self.visit.make_group)
            s.button("Join friends", x + 0.72, y, 0.68, 0.14, BLUE, lambda: self._show(self._ask_for_group))
            s.text("Friends are always on your side.", x, y - 0.21, 0.042, DIM)
        else:
            s.plate(x, y, w, 0.5)
            s.text("Friends can join with this code:", x + 0.05, y - 0.08, 0.045)
            s.text(str(group["code"]), x + w - 0.05, y - 0.08, 0.08, WHITE, "right")
            for i, m in enumerate(group["members"]):
                s.text(m["name"] + (" (you)" if m["you"] else ""), x + 0.05, y - 0.19 - 0.065 * i, 0.045, WHITE)
            s.button("Leave the group", x, y - 0.54, w, 0.12, GRAY, self.visit.leave_group, 0.048)
        s.switch("Easier matches, for young or new players", x, -0.5, w, you["young"], self.visit.set_young, picture="child")
        s.button("Account", x, -0.69, 0.68, 0.13, GRAY, lambda: self._show(self._account))
        s.button("Back", x + 0.72, -0.69, 0.68, 0.13, GRAY, self._leave)

    # ---------- Questions ----------
    def _ask(self, title: str, hint: str, then: Callable[[str], Any], letters: int, wrong: str = "") -> None:
        s = self.sheet
        s.text(title, 0, 0.45, 0.07, WHITE, "middle")
        s.text(wrong or hint, 0, 0.32, 0.045, PINK if wrong else DIM, "middle")
        field = s.entry(-0.55, 0.22, 1.1, "", 0.07, letters, then, focus=True)
        s.button("OK", -0.55, 0.0, 0.53, 0.14, BLUE, lambda: then(field.get()))
        s.button("Back", 0.02, 0.0, 0.53, 0.14, GRAY, self.back)

    def _ask_for_group(self) -> None:
        self._ask("The code of your friends' group", "Four letters", lambda text: self._then(self.visit.join_group, text)(), 8)

    def _ask_for_code(self, wrong: str = "") -> None:
        def then(text: str) -> None:
            secret = sec.read_code(text)
            if secret is None:
                self._show(lambda: self._ask_for_code("A code has 16 letters and digits. Please look at it again."))
            else:
                self.enter(sec.write_code(secret))
                self._show(self._draw_state)
        self._ask("The code of your account", "In the phone app it is under Account. It looks like ABCD-EFGH-JKLM-NPQR", then, 24, wrong)

    def _account(self) -> None:
        self._names = []
        self._say("Account", ("Another name", BLUE, lambda: self._show(self._new_name)), ("Show the code of this account", BLUE, lambda: self._show(self._show_code)),
                  ("Use another account", BLUE, lambda: self._show(self._ask_for_code)), ("Delete this account", RED, lambda: self._show(self._sure)), ("Back", GRAY, self.back),
                  more="With its code you play as the same player on a phone and on a computer, one at a time.")

    def _show_code(self) -> None:
        self._say(self._code, ("Back", GRAY, self.back), more="Write this down to play as the same player somewhere else. Anyone who has it can play as you.")

    def _sure(self) -> None:
        self._say("Delete this account?", ("Keep it", GRAY, self.back), ("Delete", RED, self._then(self.visit.forget)), more="Its league and stars are gone for good.")

    def _new_name(self) -> None:
        self.sheet.text("Choose a name", -0.8, 0.6, 0.08, WHITE)
        self._offer_names(-0.8, 0.45, self.visit.rename, self._new_name)
        self.sheet.button("Back", 0.02, 0.45 - 0.16 * ((len(self._names) + 1) // 2), 0.78, 0.13, GRAY, self.back, 0.048)
