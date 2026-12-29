"""Packs the server and everything it needs into a zip for Windows, on any computer.

    python tools/make_windows_server.py LaserTagServer-Windows.zip

Panda3D has no version for Windows on ARM, so the zip is for x64. Windows 11 on
ARM runs that too. Python comes from python.org and the packages from PyPI.
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "tools" / "windows_server"
PYTHON = "3.13.17"  # 3.13 is the first with an exact clock on Windows. The last versions of a series come without a zip
PACKAGES = ("panda3d==1.10.15", "numpy==2.6.0")
TOP = "LaserTagServer"
CODE = ("common", "config", "game", "world")
# All that a server needs of Panda3D: what core and bullet load, by `objdump -p`. The rest is for drawing, video, sound and packaging.
PANDA = {f"panda3d/{name}" for name in (
    "__init__.py", "dtoolconfig.py", "etc/Config.prc", "etc/Confauto.prc", "core.cp313-win_amd64.pyd", "bullet.cp313-win_amd64.pyd", "libpanda.dll", "libpandaexpress.dll",
    "libpandabullet.dll", "libp3dtool.dll", "libp3dtoolconfig.dll", "libp3interrogatedb.dll", "cg.dll", "MSVCP140.dll")}


def packages(folder: Path, out: zipfile.ZipFile) -> None:
    version = PYTHON.rpartition(".")[0]
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--disable-pip-version-check", "--no-deps", "--only-binary=:all:", "--platform", "win_amd64",
                    "--python-version", version, "-d", str(folder), *PACKAGES], check=True)
    for wheel in sorted(folder.glob("*.whl")):
        with zipfile.ZipFile(wheel) as z:
            if wheel.name.startswith("panda3d") and (missing := PANDA - set(z.namelist())):
                raise SystemExit(f"This Panda3D has no {', '.join(sorted(missing))}")
            for item in z.infolist():
                name = item.filename
                if name.split("/")[0] in ("panda3d", "panda3d_tools", "deploy_libs", "direct", "pandac") and name not in PANDA and not name.startswith("panda3d/api-ms"):
                    continue
                if item.is_dir() or ".data/" in name or "/tests/" in name or name.endswith((".pyi", ".lib", ".h")):
                    continue
                out.writestr(f"{TOP}/python/Lib/site-packages/{name}", z.read(item))


def game_files():
    yield ROOT / "server.py", "server.py"
    for folder in CODE:
        for path in sorted((ROOT / folder).rglob("*.py")):
            yield path, path.relative_to(ROOT).as_posix()
    for pattern in ("defaults.json", "noises.json", "themes.json", "maps/*.json", "commanders/**/*.npz"):
        for path in sorted((ROOT / "configs").glob(pattern)):
            if path.is_file():
                yield path, path.relative_to(ROOT).as_posix()
    yield PARTS / "start_server.py", "start_server.py"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as out:
        with urllib.request.urlopen(f"https://www.python.org/ftp/python/{PYTHON}/python-{PYTHON}-embed-amd64.zip") as answer:
            python = zipfile.ZipFile(io.BytesIO(answer.read()))
        name = "python" + PYTHON.rpartition(".")[0].replace(".", "")
        for item in python.infolist():
            if not item.filename.endswith("._pth"):
                out.writestr(f"{TOP}/python/{item.filename}", python.read(item))
        out.writestr(f"{TOP}/python/{name}._pth", f"{name}.zip\r\n.\r\nLib\\site-packages\r\n..\\game\r\n")
        packages(Path(folder), out)
        for path, inside in game_files():
            out.write(path, f"{TOP}/game/{inside}")
        for name in ("Start Server.bat", "Read me.txt"):
            out.writestr(f"{TOP}/{name}", (PARTS / name).read_text(encoding="utf-8").replace("\n", "\r\n"))
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
