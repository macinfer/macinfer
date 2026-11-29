#!/usr/bin/env python3
"""Runs CTest suites that do not need a Metal 4 GPU.

GitHub-hosted macOS runners are virtual machines without physical Metal 4 GPU
support. This script scans tests/ to find every GoogleTest suite that uses
Metal or a GPU runner, then runs ctest without those suites.

Run from the repository root:

    python3 tools/run_host_tests.py --preset debug
    python3 tools/run_host_tests.py --list
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"

# Top-level test folders where every file requires a Metal 4 GPU.
GPU_DIRS = {"metal", "kernels", "end_to_end"}

# Symbols or headers in C++ code (outside comments) that require a Metal 4 device.
GPU_MARKER_RE = re.compile(
    r'metal::Device|#include\s+"metal/|#include\s+<Metal/Metal\.hpp>'
    r"|MTL::CreateSystemDefaultDevice|gpu_fixture\.hpp|\bGpuRunner\b"
    r"|\bopen_runner\s*\(|MACINFER_METALLIB_PATH"
)
SUITE_RE = re.compile(r"\b(?:TEST(?:_F|_P)?|TYPED_TEST(?:_P)?)\s*\(\s*([A-Za-z0-9_]+)\s*,")

# Single-pass C++ lexer that preserves raw strings, normal strings, and char literals
# while matching line and block comments so URLs like "https://..." stay intact.
TOKEN_RE = re.compile(
    r'R"([A-Za-z0-9_]*)\(.*?\)\1"'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r"|(?P<comment>//[^\n]*|/\*.*?\*/)",
    re.DOTALL,
)


def strip_comments(source: str) -> str:
    return TOKEN_RE.sub(lambda match: " " if match.group("comment") else match.group(0), source)


def discover_suites() -> tuple[list[str], list[str]]:
    host_suites: set[str] = set()
    gpu_suites: set[str] = set()

    for path in sorted(TESTS_DIR.rglob("*.cpp")):
        code = strip_comments(path.read_text(encoding="utf-8"))
        suites = set(SUITE_RE.findall(code))
        if not suites:
            continue
        rel = path.relative_to(TESTS_DIR)
        is_gpu = (rel.parts[0] in GPU_DIRS) or bool(GPU_MARKER_RE.search(code))
        if is_gpu:
            gpu_suites |= suites
        else:
            host_suites |= suites

    overlap = sorted(host_suites & gpu_suites)
    if overlap:
        raise RuntimeError(
            "test suite names appear in both host and GPU files: " + ", ".join(overlap)
        )
    return sorted(host_suites), sorted(gpu_suites)


def build_ctest_command(preset: str, gpu_suites: list[str], extra_args: list[str]) -> list[str]:
    cmd = ["ctest", "--preset", preset, "--output-on-failure", "--no-tests=error"]
    if gpu_suites:
        # Optional prefix handles parameterized GoogleTest suites (Prefix/Suite.Case/0).
        # Use a plain capturing group because CTest's regex engine does not support (?:...).
        pattern = r"^([^/]+/)?(" + "|".join(re.escape(name) for name in gpu_suites) + r")\."
        cmd.extend(["-E", pattern])
    cmd.extend(extra_args)
    return cmd


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MacInfer host tests through ctest without GPU-only suites."
    )
    parser.add_argument(
        "--preset",
        default="debug",
        help="CMake test preset to pass to ctest (default: debug).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print host suites and excluded GPU suites, then exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the ctest command without running it.",
    )
    parser.add_argument(
        "ctest_args",
        nargs="*",
        help="Extra arguments forwarded to ctest (pass after --).",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        host_suites, gpu_suites = discover_suites()
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.list:
        print(f"Host suites ({len(host_suites)}): {', '.join(host_suites)}")
        print(f"Excluded GPU suites ({len(gpu_suites)}): {', '.join(gpu_suites)}")
        return 0

    cmd = build_ctest_command(args.preset, gpu_suites, args.ctest_args)
    print(f"Running {len(host_suites)} host suites (excluding {len(gpu_suites)} GPU suites)...")
    if args.dry_run:
        print(" ".join(cmd))
        return 0

    result = subprocess.run(cmd, cwd=ROOT)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
