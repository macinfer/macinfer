#!/usr/bin/env python3
"""Formats or inspects C++ source files with clang-format.

Both local development and GitHub Actions run this script so formatting rules
stay identical everywhere.

Run from the repository root or any subfolder:

    python3 tools/format.py          # format all C++ files in place
    python3 tools/format.py --check  # fail if any C++ file needs formatting
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
STYLE_FILE = ROOT / ".clang-format"
DEFAULT_DIRS = ("src", "tools", "tests", "bench")
CPP_SUFFIXES = {".cpp", ".hpp"}
BATCH_SIZE = 100


def find_clang_format() -> str | None:
    found = shutil.which("clang-format")
    if found:
        return found
    for candidate in (
        "/opt/homebrew/bin/clang-format",
        "/opt/homebrew/opt/llvm/bin/clang-format",
        "/usr/local/bin/clang-format",
    ):
        if pathlib.Path(candidate).is_file():
            return candidate
    return None


def collect_files(paths: list[str]) -> list[pathlib.Path]:
    if paths:
        cwd = pathlib.Path.cwd()
        targets = [(cwd / p).resolve() for p in paths]
    else:
        targets = [ROOT / d for d in DEFAULT_DIRS]

    files: list[pathlib.Path] = []
    for target in targets:
        if not target.exists():
            raise FileNotFoundError(f"path does not exist: {target}")
        if target.is_file():
            if target.suffix not in CPP_SUFFIXES:
                raise ValueError(f"not a C++ source or header file: {target}")
            files.append(target)
        elif target.is_dir():
            for path in sorted(target.rglob("*")):
                if path.is_file() and path.suffix in CPP_SUFFIXES:
                    files.append(path)
    return sorted(set(files))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Format or inspect MacInfer C++ files with clang-format."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Inspect formatting without modifying files (exits non-zero on diffs).",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional files or directories to format (default: src tools tests bench).",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    clang_format = find_clang_format()
    if not clang_format:
        print(
            "error: clang-format not found. Install it with: brew install clang-format",
            file=sys.stderr,
        )
        return 1

    try:
        files = collect_files(args.paths)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if not files:
        print("No C++ files found.")
        return 0

    base_cmd = [clang_format, f"--style=file:{STYLE_FILE}"]
    if args.check:
        base_cmd.extend(["--dry-run", "--Werror"])
    else:
        base_cmd.append("-i")

    status = 0
    for start in range(0, len(files), BATCH_SIZE):
        batch = files[start : start + BATCH_SIZE]
        result = subprocess.run([*base_cmd, *(str(path) for path in batch)], cwd=ROOT)
        if result.returncode != 0:
            status = result.returncode

    if status == 0 and args.check:
        print(f"OK: {len(files)} C++ files match .clang-format.")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
