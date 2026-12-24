#!/usr/bin/env python3
"""Download the labels and ego poses of the Argoverse 2 validation split.

150 recordings of 15 s with labels at 10 Hz, about 100 MB; no point clouds or
images (detect_lidar_cpu.py fetches point clouds). The dataset is under CC BY-NC-SA 4.0 (non-commercial), see
https://www.argoverse.org/about.html#terms-of-use.

    python3 scripts/argoverse2/fetch_labels.py <labels>
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://argoverse.s3.us-east-1.amazonaws.com"
PREFIX = "datasets/av2/sensor/val/"
FILES = ("annotations.feather", "city_SE3_egovehicle.feather")


def recordings() -> list[str]:
    url = f"{BUCKET}/?list-type=2&prefix={PREFIX}&delimiter=/&max-keys=1000"
    with urllib.request.urlopen(url, timeout=60) as reply:
        listing = reply.read().decode()
    return sorted(re.findall(rf"<Prefix>{PREFIX}([0-9a-f-]{{36}})/</Prefix>", listing))


def fetch(recording: str, out: Path) -> None:
    for name in FILES:
        target = out / recording / name
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BUCKET}/{PREFIX}{recording}/{name}", timeout=60) as reply:
            data = reply.read()
        partial = target.with_suffix(".partial")
        partial.write_bytes(data)
        partial.rename(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    names = recordings()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda name: fetch(name, a.out), names))
    print(f"{len(names)} recordings in {a.out}")


if __name__ == "__main__":
    main()
