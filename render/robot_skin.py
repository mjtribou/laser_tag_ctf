"""Robot and hat paint: one shared texture set, coloured for each team."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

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

GAMMA = 2.2
GLOW_DEPTH = 1.7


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


class RobotSkin:
    """Paints ``models/robot_textured.glb``, or other models with the same set of images.

    The ``team`` image marks which areas take the team colour, so armour changes
    with the team while metal, rubber and markings keep their own colours.
    """

    def __init__(self, prefix: str = "models/textures/robot", glow: float = 1.0) -> None:
        def read(name: str, mode: str) -> np.ndarray:
            with Image.open(Path(f"{prefix}_{name}.jpg")) as image:
                return np.asarray(image.convert(mode))

        base, self._team, self._glow = read("base", "RGB"), read("team", "L"), read("glow", "L")
        # Each pixel's place in a table of every (colour, team amount) pair.
        self._index = base.astype(np.int32) * 256 + self._team[..., None]
        self._normal = _texture("robot_normal", read("normal", "RGB"), Texture.F_rgb)
        self._rough = _texture("robot_rough", read("rough", "RGB"), Texture.F_rgb)
        self._strength = glow
        self._states: Dict[Tuple[float, ...], RenderState] = {}

    def colored_base(self, color: Sequence[float]) -> np.ndarray:
        """Return the 8-bit colour image for a team."""
        level = np.arange(256) / 255.0
        light = (level**GAMMA)[:, None]  # mix in linear light, as the shader does
        channels = [
            self._encode(light * (1.0 - level + level * tint)).ravel()[self._index[..., i]]
            for i, tint in enumerate(color[:3])
        ]
        return np.stack(channels, axis=-1)

    def colored_glow(self, color: Sequence[float]) -> np.ndarray:
        """Return the 8-bit image of the light given off."""
        light = (np.arange(256) / 255.0) ** GAMMA
        # Deepen the colour, or bright lights wash out to pastel on screen.
        return np.stack([self._encode(light * c**GLOW_DEPTH)[self._glow] for c in color[:3]], axis=-1)

    @staticmethod
    def _encode(linear: np.ndarray) -> np.ndarray:
        return (np.clip(linear, 0.0, 1.0) ** (1.0 / GAMMA) * 255.0 + 0.5).astype(np.uint8)

    def state_for(self, color: Sequence[float]) -> RenderState:
        """Return the render state for a team colour, built once and shared."""
        key = tuple(round(float(c), 4) for c in tuple(color)[:3])
        if key not in self._states:
            material = Material("robot")
            material.setBaseColor((1, 1, 1, 1))
            material.setMetallic(1.0)  # scaled by the image
            material.setRoughness(1.0)
            material.setEmission((self._strength, self._strength, self._strength, 1))
            attrib = TextureAttrib.make()
            for name, mode, texture in (
                ("base", TextureStage.M_modulate, _texture("robot_base", self.colored_base(key), Texture.F_srgb)),
                ("rough", TextureStage.M_selector, self._rough),
                ("normal", TextureStage.M_normal, self._normal),
                ("glow", TextureStage.M_emission, _texture("robot_glow", self.colored_glow(key), Texture.F_srgb)),
            ):
                stage = TextureStage(f"robot_{name}")
                stage.setMode(mode)
                stage.setTexcoordName(InternalName.getTexcoordName("0"))  # the name glTF models use
                attrib = attrib.addOnStage(stage, texture)
            self._states[key] = RenderState.make(
                attrib, MaterialAttrib.make(material), CullFaceAttrib.make(CullFaceAttrib.M_cull_none)
            )
        return self._states[key]

    def apply(self, model: NodePath, color: Sequence[float]) -> None:
        """Paint every part of ``model`` in a team colour."""
        state = self.state_for(color)
        for path in model.findAllMatches("**/+GeomNode"):
            node = path.node()
            for index in range(node.getNumGeoms()):
                node.setGeomState(index, state)
