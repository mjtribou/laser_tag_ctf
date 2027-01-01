"""Packs the desktop game and everything it needs into a zip for Windows, on any computer.

    python tools/make_windows_client.py LaserTag-Windows.zip --server "Game night=192.168.1.20:50007"

It lists the servers on the local network by itself. --server adds others to
that list, for your own friends: leave such a zip out of public places.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from windows_zip import add_files, add_packages, add_python

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "tools" / "windows_client"
PACKAGES = ("panda3d==1.10.15", "panda3d-gltf==1.3.0", "panda3d-simplepbr==0.13.1", "typing_extensions==4.16.0", "numpy==2.6.0", "pillow==12.2.0")
TOP = "LaserTag"
CODE = ("common", "config", "engine", "game", "menu", "render", "tools", "world")
NEEDED = {f"panda3d/{name}" for name in ("core.cp313-win_amd64.pyd", "libpandagl.dll", "libpandaegg.dll", "libp3openal_audio.dll", "etc/Config.prc", "models/misc/sphere.egg.pz")}
# Of Panda3D: what is for video, other makers' tools, Direct3D 9, or building programs.
LEFT_OUT = ("avcodec", "avformat", "avutil", "swscale", "swresample", "libp3ffmpeg", "libp3tinydisplay", "d3dx9", "cgD3D9", "libpandadx9",
            "fmodex", "libp3fmod", "libpandaode", "ode.", "libp3vision", "vision.", "libp3vrpn", "vrpn.", "models/panda", "models/maps/envir", "include/")


def wanted(name: str) -> bool:
    folder, _, rest = name.partition("/")
    return folder == "direct" or (folder == "pandac" and not rest.startswith("input/")) or (folder == "panda3d" and not rest.startswith(LEFT_OUT))


def game_files():
    for name in ("client.py", "scoreboard.py", "server_browser_utils.py"):
        yield ROOT / name, name
    for folder in CODE:
        for path in sorted((ROOT / folder).rglob("*.py")):
            if folder != "tools" or path.name in ("__init__.py", "perf_dump.py"):
                yield path, path.relative_to(ROOT).as_posix()
    for pattern in ("config/*.json", "configs/*.json", "configs/maps/*.json", "models/**/*", "sounds/*"):
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file() and path.name not in ("client_state.json", "known_servers.json"):
                yield path, path.relative_to(ROOT).as_posix()


def known_server(text: str) -> dict:
    name, _, address = text.rpartition("=")
    host, _, port = address.rpartition(":")
    if not host or not port.isdigit():
        raise argparse.ArgumentTypeError(f"not like NAME=HOST:PORT: {text}")
    return {"host": host, "port": int(port), **({"label": name} if name else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--server", type=known_server, action="append", default=[], metavar="NAME=HOST:PORT", help="a server for the list. Can be given more than once")
    args = ap.parse_args()
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as out:
        add_python(out, TOP)
        add_packages(out, TOP, PACKAGES, wanted, NEEDED)
        add_files(out, TOP, game_files(), (PARTS / "Play Laser Tag.bat", PARTS / "Read me.txt"))
        out.writestr(f"{TOP}/game/configs/known_servers.json", json.dumps({"servers": args.server}, indent=2))
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
