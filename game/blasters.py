"""The blasters that players choose from. Which numbers each has is under "blasters" in the settings for gameplay.

There a blaster only says how it differs from the usual rules, so everything
that takes the rules takes those of one blaster just as well.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

PULSE, SCATTER, LONGSHOT = "pulse", "scatter", "longshot"
BLASTERS = (PULSE, SCATTER, LONGSHOT)  # in the order in which they are listed, and in which networks know them
USUAL = PULSE
ABOUT = {  # for those who have to choose
    PULSE: ("Pulse", "quick and steady, good anywhere"),
    SCATTER: ("Scatter", "deadly up close, even on the run"),
    LONGSHOT: ("Longshot", "two hits in one, far away and standing still"),
}
NOISES = {PULSE: "shot", SCATTER: "shot_scatter", LONGSHOT: "shot_longshot"}


def rules_for(gameplay: Mapping[str, Any], blaster: str) -> Dict[str, Any]:
    """Return the rules of the game for whoever has this blaster."""
    return {**gameplay, **(gameplay.get("blasters") or {}).get(blaster, {})}


def known(blaster: Any) -> str:
    """Return the name of a blaster if it is one, or else that of the usual one."""
    return blaster if isinstance(blaster, str) and blaster in BLASTERS else USUAL
