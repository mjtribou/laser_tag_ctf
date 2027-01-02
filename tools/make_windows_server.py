"""Packs the server and everything it needs into a zip for Windows, on any computer.

    python tools/make_windows_server.py LaserTagServer-Windows.zip
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from windows_zip import add_files, add_packages, add_python

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "tools" / "windows_server"
PACKAGES = ("panda3d==1.10.15", "numpy==2.6.0")
TOP = "LaserTagServer"
CODE = ("common", "config", "game", "world")
# All that a server needs of Panda3D: what core and bullet load, by `objdump -p`. The rest is for drawing, video, sound and packaging.
PANDA = {f"panda3d/{name}" for name in (
    "__init__.py", "dtoolconfig.py", "etc/Config.prc", "etc/Confauto.prc", "core.cp313-win_amd64.pyd", "bullet.cp313-win_amd64.pyd", "libpanda.dll", "libpandaexpress.dll",
    "libpandabullet.dll", "libp3dtool.dll", "libp3dtoolconfig.dll", "libp3interrogatedb.dll", "cg.dll", "MSVCP140.dll")}


def wanted(name: str) -> bool:
    return name in PANDA or name.startswith("panda3d/api-ms")


def game_files():
    yield ROOT / "server.py", "server.py"
    for folder in CODE:
        for path in sorted((ROOT / folder).rglob("*.py")):
            yield path, path.relative_to(ROOT).as_posix()
    for pattern in ("defaults.json", "bot_names.json", "noises.json", "themes.json", "robot_ratings.json", "show.json", "maps/*.json", "commanders/**/*.npz", "reflexes/*.npz", "throws/*.npz"):
        for path in sorted((ROOT / "configs").glob(pattern)):
            if path.is_file():
                yield path, path.relative_to(ROOT).as_posix()
    yield PARTS / "start_server.py", "start_server.py"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as out:
        add_python(out, TOP)
        add_packages(out, TOP, PACKAGES, wanted, PANDA)
        add_files(out, TOP, game_files(), (PARTS / "Start Server.bat", PARTS / "Read me.txt"))
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
