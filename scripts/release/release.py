#!/usr/bin/env python3
"""Helpers for a release (docs/releasing.md).

release.py version               the version, if Cargo.toml and the ROS 2 package agree on it
release.py notes [--tag vX.Y.Z]  the section of CHANGELOG.md for it; with a tag, fails unless
                                 the tag fits the version and the section has a date
release.py licenses TARGET       the licence texts of everything linked into the program
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "robot-perception"
LICENSE_FILES = re.compile(r"(licen[sc]e|copying|copyright|notice|unlicense)", re.IGNORECASE)


def version(root=ROOT):
    package = root / "ros2" / "robot_perception_ros"
    found = {}
    for path, pattern in ((root / "Cargo.toml", r'(?m)^version = "([^"]+)"'),
                          (package / "package.xml", r"<version>([^<]+)</version>"),
                          (package.parent / "robot_perception_examples" / "package.xml",
                           r"<version>([^<]+)</version>"),
                          (package.parent / "robot_perception_nav2" / "package.xml",
                           r"<version>([^<]+)</version>"),
                          (package / "setup.py", r'version="([^"]+)"')):
        match = re.search(pattern, path.read_text())
        found[str(path.relative_to(root))] = match[1] if match else None
    if len(set(found.values())) != 1 or None in found.values():
        raise SystemExit(f"the versions differ: {found}")
    return next(iter(found.values()))


def notes(changelog, number, tag=None):
    """The text below the heading of the version, e.g. `## 0.1.0 (2026-12-31)`."""
    if tag is not None and tag != f"v{number}":
        raise SystemExit(f"tag {tag} does not fit version {number}")
    match = re.search(rf"(?ms)^## {re.escape(number)}(?![\w.])([^\n]*)\n(.*?)(?=^## |\Z)", changelog)
    if not match:
        raise SystemExit(f"CHANGELOG.md has no section '## {number}'")
    if tag is not None and not re.search(r"\d{4}-\d\d-\d\d", match[1]):
        raise SystemExit(f"the section of {number} in CHANGELOG.md has no date yet")
    return match[2].strip() + "\n"


def linked_packages(metadata):
    """The packages that the program is built from, without build and test
    dependencies and without this repository's own crates."""
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    packages = {package["id"]: package for package in metadata["packages"]}
    todo = [i for i, p in packages.items() if p["name"] == PACKAGE]
    seen = set(todo)
    while todo:
        for dep in nodes[todo.pop()]["deps"]:
            if any(kind["kind"] is None for kind in dep["dep_kinds"]) and dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                todo.append(dep["pkg"])
    found = [packages[i] for i in seen if packages[i]["source"] is not None]
    return sorted(found, key=lambda p: (p["name"], p["version"]))


def licenses(target):
    metadata = json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", target],
        cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout)
    print("The program contains the following software besides its own code.\n")
    print("Rust standard library: MIT OR Apache-2.0, https://github.com/rust-lang/rust "
          "(the texts are those of LICENSE-MIT, with \"The Rust Project Contributors\" as the "
          "copyright holders, and LICENSE-APACHE)\n")
    without = []
    for package in linked_packages(metadata):
        directory = Path(package["manifest_path"]).parent
        texts = [p for p in sorted(directory.iterdir()) if p.is_file() and LICENSE_FILES.search(p.name)]
        if not texts:
            without.append(package["name"])
        print("=" * 80)
        print(f"{package['name']} {package['version']}: {package['license']}, {package['repository']}")
        for path in texts:
            print("-" * 80 + f"\n{path.name}\n\n{path.read_text(errors='replace').strip()}\n")
    if without:
        print(f"no licence text in: {', '.join(without)}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("version")
    commands.add_parser("notes").add_argument("--tag")
    commands.add_parser("licenses").add_argument("target")
    args = parser.parse_args()
    if args.command == "version":
        print(version())
    elif args.command == "notes":
        print(notes((ROOT / "CHANGELOG.md").read_text(), version(), args.tag), end="")
    else:
        licenses(args.target)


if __name__ == "__main__":
    main()
