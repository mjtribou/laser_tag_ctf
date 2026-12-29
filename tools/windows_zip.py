"""What the zips for Windows have in common: Python itself, the packages, and text files that Notepad likes.

Panda3D has no version for Windows on ARM, so they are for x64. Windows 11 on
ARM runs that too. Python comes from python.org and the packages from PyPI.
"""
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Iterable, Tuple

PYTHON = "3.13.17"  # 3.13 is the first with an exact clock on Windows. The last versions of a series come without a zip


def add_python(out: zipfile.ZipFile, top: str) -> None:
    """Add Python, which finds the game's files in the folder "game" beside its own."""
    with urllib.request.urlopen(f"https://www.python.org/ftp/python/{PYTHON}/python-{PYTHON}-embed-amd64.zip") as answer:
        python = zipfile.ZipFile(io.BytesIO(answer.read()))
    name = "python" + PYTHON.rpartition(".")[0].replace(".", "")
    for item in python.infolist():
        if not item.filename.endswith("._pth"):
            out.writestr(f"{top}/python/{item.filename}", python.read(item))
    out.writestr(f"{top}/python/{name}._pth", f"{name}.zip\r\n.\r\nLib\\site-packages\r\n..\\game\r\n")


def add_packages(out: zipfile.ZipFile, top: str, packages: Iterable[str], wanted: Callable[[str], bool], needed: Iterable[str]) -> None:
    """Add packages, but only the files of Panda3D that are ``wanted``. Those that are ``needed`` have to be there."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--disable-pip-version-check", "--no-deps", "--only-binary=:all:", "--platform", "win_amd64",
                        "--python-version", PYTHON.rpartition(".")[0], "-d", folder, *packages], check=True)
        for wheel in sorted(Path(folder).glob("*.whl")):
            with zipfile.ZipFile(wheel) as z:
                panda = wheel.name.startswith("panda3d-1")
                if panda and (missing := set(needed) - set(z.namelist())):
                    raise SystemExit(f"This Panda3D has no {', '.join(sorted(missing))}")
                for item in z.infolist():
                    name = item.filename
                    if item.is_dir() or ".data/" in name or "/tests/" in name or name.endswith((".pyi", ".lib", ".h")):
                        continue
                    if not panda or ".dist-info/" in name or wanted(name):
                        out.writestr(f"{top}/python/Lib/site-packages/{name}", z.read(item))


def add_files(out: zipfile.ZipFile, top: str, files: Iterable[Tuple[Path, str]], notes: Iterable[Path]) -> None:
    """Add the game's own files, and beside them those that people open themselves."""
    for path, inside in files:
        out.write(path, f"{top}/game/{inside}")
    for path in notes:
        out.writestr(f"{top}/{path.name}", path.read_text(encoding="utf-8").replace("\n", "\r\n"))
