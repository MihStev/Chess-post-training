#!/usr/bin/env python3
"""Download the official Stockfish 19 release for this OS into tools/stockfish/.

    python -m distill.get_stockfish
distill/teacher.py finds it there automatically (or set $STOCKFISH to another binary).
"""

import io
import platform
import shutil
import stat
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tools" / "stockfish"
BASE = "https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"


def main():
    system = platform.system()
    DEST.mkdir(parents=True, exist_ok=True)
    if system == "Windows":
        url, target = BASE + "stockfish-windows-x86-64-universal.zip", DEST / "stockfish.exe"
    elif system == "Linux":
        url, target = BASE + "stockfish-linux-x86-64-universal.tar.gz", DEST / "stockfish"
    else:
        raise SystemExit(f"unsupported OS {system}: download Stockfish yourself and set $STOCKFISH")
    if target.exists():
        print("already there:", target)
        return
    print("downloading", url)
    data = urllib.request.urlopen(url).read()
    if url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next(n for n in z.namelist() if n.endswith(".exe"))
            with z.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    else:
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            m = next(m for m in t.getmembers() if m.isfile() and Path(m.name).name.startswith("stockfish-"))
            with t.extractfile(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
        target.chmod(target.stat().st_mode | stat.S_IEXEC)
    print("installed", target)


if __name__ == "__main__":
    main()
