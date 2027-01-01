"""Robot and hat paint: one shared texture set, coloured for each team."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from panda3d.core import (
    CullFaceAttrib,
    InternalName,
    Material,
    MaterialAttrib,
    NodePath,
    RenderState,
    SamplerState,
    Texture,
    TextureAttrib,
    TextureStage,
)
from PIL import Image

from game.hats import PALETTES, SOLID, Areas, robot_areas

GAMMA = 2.2
GLOW_DEPTH = 1.7
STRIPES_ARE = 0.65  # how bright they are in the picture, where they are white
TURNS = 2048 / 448  # how often a palette goes round along a side of the image
MOST_SPECIAL = 12  # looks to keep, as each takes some 30 MB


def _texture(name: str, pixels: np.ndarray, fmt: int) -> Texture:
    height, width = pixels.shape[:2]
    texture = Texture(name)
    texture.setup2dTexture(width, height, Texture.T_unsigned_byte, fmt)
    # Panda3D stores rows bottom to top and channels as blue, green, red.
    texture.setRamImage(pixels[::-1, :, ::-1].tobytes())
    texture.setMinfilter(SamplerState.FT_linear_mipmap_linear)
    texture.setMagfilter(SamplerState.FT_linear)
    texture.setAnisotropicDegree(8)
    return texture


def colours_along(name: str, turn: np.ndarray) -> np.ndarray:
    """Return the colours of a palette from game/hats.py, for how far round each is. The Android app does the same in its shader."""
    bands, six = PALETTES[name]
    at = turn % 1.0 * 6.0
    first = at.astype(int)
    share = (at - first)[:, None]
    if bands:
        share = np.clip(share * 10.0 - 9.0, 0.0, 1.0)  # with soft edges
    six = np.array(six)
    return six[first % 6] * (1.0 - share) + six[(first + 1) % 6] * share


class RobotSkin:
    """Paints ``models/robot_textured.glb``, or other models with the same set of images.

    The ``team`` image marks which areas take the team colour, so armour changes
    with the team while metal, rubber and markings keep their own colours. In
    the ``own`` image, if there is one, each channel marks an area that players
    can give colours from game/hats.py. ``areas`` says which of them they did.
    """

    def __init__(self, prefix: str = "models/textures/robot", glow: float = 1.0, areas: Callable[[Any], Areas] = robot_areas) -> None:
        def read(name: str, mode: str) -> np.ndarray:
            with Image.open(Path(f"{prefix}_{name}.jpg")) as image:
                return np.asarray(image.convert(mode))

        base, self._team, self._glow = read("base", "RGB"), read("team", "L"), read("glow", "L")
        # Each pixel's place in a table of every (colour, team amount) pair.
        self._index = base.astype(np.int32) * 256 + self._team[..., None]
        self._normal = _texture("robot_normal", read("normal", "RGB"), Texture.F_rgb)
        self._rough = _texture("robot_rough", read("rough", "RGB"), Texture.F_rgb)
        self._strength = glow
        self._choices = areas
        self._own: Optional[np.ndarray] = None
        own = Path(f"{prefix}_own.png")
        if own.is_file():
            with Image.open(own) as image:
                self._own = np.asarray(image.convert("RGB"))
        self._channels: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # the pixels of each area, and how much of them belongs to it
        self._states: Dict[Tuple[float, ...], RenderState] = {}
        self._special: "OrderedDict[Tuple[Any, ...], RenderState]" = OrderedDict()  # the same with a player's own colours, last used last

    def colored_base(self, color: Sequence[float]) -> np.ndarray:
        """Return the 8-bit colour image for a team."""
        level = np.arange(256) / 255.0
        light = (level**GAMMA)[:, None]  # mix in linear light, as the shader does
        channels = [
            self._encode(light * (1.0 - level + level * tint)).ravel()[self._index[..., i]]
            for i, tint in enumerate(color[:3])
        ]
        return np.stack(channels, axis=-1)

    def _channel(self, channel: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if channel not in self._channels:
            marks = self._team * (1.0 - self._glow / 255.0) if channel == SOLID else self._own[..., channel]
            rows, columns = np.nonzero(marks > 2)  # leaving out noise
            self._channels[channel] = (rows, columns, marks[rows, columns, None] / 255.0)
        return self._channels[channel]

    def own_colours(self, base: np.ndarray, glow: np.ndarray, color: Sequence[float], areas: Areas) -> None:
        """Paint the areas that the player has chosen colours for over the images for the team."""
        for channel, name in areas:
            rows, columns, share = self._channel(channel)
            paint = colours_along(name, (rows + columns) * (TURNS / len(base)))
            plain = ((self._index[rows, columns] >> 8) / 255.0) ** GAMMA  # before the team's colour
            whole = plain.mean(axis=1, keepdims=True) * paint / (STRIPES_ARE if self._choices is robot_areas and channel == 0 else 1.0)
            base[rows, columns] = self._encode((base[rows, columns] / 255.0) ** GAMMA * (1 - share) + whole * share)
            if self._choices is robot_areas and channel == 1:  # what glows on the joints
                light = (self._glow[rows, columns, None] / 255.0) ** GAMMA
                glow[rows, columns] = self._encode(light * (share * paint ** GLOW_DEPTH + (1 - share) * np.asarray(color[:3]) ** GLOW_DEPTH))

    def colored_glow(self, color: Sequence[float]) -> np.ndarray:
        """Return the 8-bit image of the light given off."""
        light = (np.arange(256) / 255.0) ** GAMMA
        # Deepen the colour, or bright lights wash out to pastel on screen.
        return np.stack([self._encode(light * c**GLOW_DEPTH)[self._glow] for c in color[:3]], axis=-1)

    @staticmethod
    def _encode(linear: np.ndarray) -> np.ndarray:
        return (np.clip(linear, 0.0, 1.0) ** (1.0 / GAMMA) * 255.0 + 0.5).astype(np.uint8)

    def state_for(self, color: Sequence[float], look: Optional[Mapping[str, str]] = None) -> RenderState:
        """Return the render state for a team colour and a player's own ones, built once and shared."""
        team = tuple(round(float(c), 4) for c in tuple(color)[:3])
        areas = self._choices(look) if self._own is not None else ()
        states, key = (self._special, (*team, *areas)) if areas else (self._states, team)
        if key not in states:
            material = Material("robot")
            material.setBaseColor((1, 1, 1, 1))
            material.setMetallic(1.0)  # scaled by the image
            material.setRoughness(1.0)
            material.setEmission((self._strength, self._strength, self._strength, 1))
            attrib = TextureAttrib.make()
            base, glow = self.colored_base(team), self.colored_glow(team)
            self.own_colours(base, glow, team, areas)
            for name, mode, texture in (
                ("base", TextureStage.M_modulate, _texture("robot_base", base, Texture.F_srgb)),
                ("rough", TextureStage.M_selector, self._rough),
                ("normal", TextureStage.M_normal, self._normal),
                ("glow", TextureStage.M_emission, _texture("robot_glow", glow, Texture.F_srgb)),
            ):
                stage = TextureStage(f"robot_{name}")
                stage.setMode(mode)
                stage.setTexcoordName(InternalName.getTexcoordName("0"))  # the name glTF models use
                attrib = attrib.addOnStage(stage, texture)
            states[key] = RenderState.make(
                attrib, MaterialAttrib.make(material), CullFaceAttrib.make(CullFaceAttrib.M_cull_none)
            )
            if len(self._special) > MOST_SPECIAL:  # those in use live on with their robots
                self._special.popitem(last=False)
        if areas:
            self._special.move_to_end(key)
        return states[key]

    def apply(self, model: NodePath, color: Sequence[float], look: Optional[Mapping[str, str]] = None) -> None:
        """Paint every part of ``model`` in a team colour, and small areas as the player likes."""
        state = self.state_for(color, look)
        for path in model.findAllMatches("**/+GeomNode"):
            node = path.node()
            for index in range(node.getNumGeoms()):
                node.setGeomState(index, state)
