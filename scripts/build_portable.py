"""Script multiplataforma (Linux y Windows) para compilar ejecutable portable con PyInstaller."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sep = ";" if sys.platform == "win32" else ":"
    entry = root / "src" / "trader" / "main.py"
    cfg_src = root / "config"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--name",
        "Trader",
        "--windowed",
        "--add-data",
        f"{cfg_src}{sep}config",
        "--hidden-import",
        "orjson",
        "--hidden-import",
        "pyqtgraph",
        str(entry),
    ]
    print("Ejecutando:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(root))


if __name__ == "__main__":
    raise SystemExit(main())
