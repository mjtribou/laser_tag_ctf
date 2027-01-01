"""What players can set for themselves, in the menu and during a match."""
from __future__ import annotations

from typing import Any, Callable

from .look import WHITE, Sheet
from .memory import Choices, recall, remember

LISTEN = (("Automatic", "auto"), ("Headphones", True), ("Speakers", False))


def percent(v: float) -> str:
    return f"{round(100 * v)} %"


def draw_settings(sheet: Sheet, choices: Choices, x: float, y: float, w: float, again: Callable[[], Any]) -> None:
    """Draw all settings in two columns, from (x, y) down. ``again`` draws the page anew, after something was switched."""
    gap, step = 0.14, 0.105
    wide = (w - gap) / 2

    def switch(what: str, name: str, at: float, line: float, usual: bool = False, turned: bool = False) -> None:
        def then(on: bool) -> None:
            choices.set(name, on != turned)
            again()
        sheet.switch(what, at, line, wide, bool(choices.get(name, usual)) != turned, then)

    def slider(what: str, name: str, at: float, line: float, usual: float, low: float, high: float, shown: Callable[[float], str], whole: float = 0.01) -> None:
        sheet.slider(what, at, line, wide, float(choices.get(name, usual)), low, high, shown, lambda v, done: choices.set(name, round(round(v / whole) * whole, 4), done))

    left, line = x, y
    sheet.text("Mouse and view", left, line, 0.055, WHITE)
    slider("Mouse speed", "controls.mouse_sensitivity", left, line - step, 0.12, 0.02, 0.4, lambda v: f"{100 * v:.0f}", 0.005)
    switch("Mouse up looks down", "controls.invert_y", left, line - 2 * step)
    slider("Field of view", "controls.fov", left, line - 3 * step, 85, 70, 110, lambda v: f"{v:.0f}°", 1)
    line -= 4.4 * step
    sheet.text("Screen", left, line, 0.055, WHITE)
    switch("Full screen", "video.fullscreen", left, line - step)
    switch("Shadows, from the next match", "video.shadows", left, line - 2 * step, True)
    switch("Frame rate", "video.show_fps", left, line - 3 * step)

    left, line = x + wide + gap, y
    sheet.text("Sound", left, line, 0.055, WHITE)
    switch("Sound", "audio.muted", left, line - step, turned=True)
    slider("Effects", "audio.effects", left, line - 2 * step, 0.8, 0.0, 1.0, percent)
    slider("Music", "audio.music", left, line - 3 * step, 0.6, 0.0, 1.0, percent)
    heard = choices.get("audio.headphones", "auto")
    sheet.choice("Listen with", left, line - 4 * step, wide, [n for n, _ in LISTEN], next((i for i, (_, v) in enumerate(LISTEN) if v is heard or v == heard), 0),
                 lambda i: (choices.set("audio.headphones", LISTEN[i][1]), again()))
    line -= 5.4 * step
    sheet.text("During a match", left, line, 0.055, WHITE)
    around = bool({**(choices.get("mini_map") or {}), **recall("mini_map", {})}.get("around", False))

    def turn_map(i: int) -> None:
        remember("mini_map", {**(choices.get("mini_map") or {}), **recall("mini_map", {}), "around": bool(i)})
        for tell in choices.watchers:
            tell("mini_map.around", bool(i))
        again()

    def rate(on: bool) -> None:
        remember("show_ratings", on)
        for tell in choices.watchers:
            tell("show_ratings", on)
        again()

    sheet.choice("Mini map", left, line - step, wide, ("Whole town", "Around you"), int(around), turn_map)
    sheet.switch("How strong everyone is (MMR), in the scores", left, line - 2 * step, wide, bool(recall("show_ratings", choices.get("show_ratings", False))), rate)
