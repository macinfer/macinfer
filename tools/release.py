#!/usr/bin/env python3
"""Verifies and bumps MacInfer release versions across CMakeLists.txt, pyproject.toml, and uv.lock.

Run from the repository root:

    python3 tools/release.py check
    python3 tools/release.py bump --bump patch
    python3 tools/release.py bump --version 0.12.2
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CMAKE_PATH = ROOT / "CMakeLists.txt"
PYPROJECT_PATH = ROOT / "pyproject.toml"
LOCK_PATH = ROOT / "uv.lock"

SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
CMAKE_VERSION_RE = re.compile(r"(project\(MacInfer\s+VERSION\s+)(\d+\.\d+\.\d+)")
PYPROJECT_VERSION_RE = re.compile(
    r'(\[project\]\s+name\s*=\s*"macinfer-tools"\s+version\s*=\s*")(\d+\.\d+\.\d+)(")'
)
LOCK_VERSION_RE = re.compile(
    r'(\[\[package\]\]\s+name\s*=\s*"macinfer-tools"\s+version\s*=\s*")(\d+\.\d+\.\d+)(")'
)


def read_versions() -> tuple[str, str, str]:
    cmake = CMAKE_VERSION_RE.search(CMAKE_PATH.read_text(encoding="utf-8"))
    pyproject = PYPROJECT_VERSION_RE.search(PYPROJECT_PATH.read_text(encoding="utf-8"))
    lock = LOCK_VERSION_RE.search(LOCK_PATH.read_text(encoding="utf-8"))
    if not (cmake and pyproject and lock):
        sys.exit("Could not read version from CMakeLists.txt, pyproject.toml, and uv.lock")
    return cmake.group(2), pyproject.group(2), lock.group(2)


def verify_matching_version() -> str:
    cmake_v, pyproject_v, lock_v = read_versions()
    if not (cmake_v == pyproject_v == lock_v):
        sys.exit(
            f"Version mismatch: CMakeLists.txt={cmake_v}, "
            f"pyproject.toml={pyproject_v}, uv.lock={lock_v}"
        )
    return cmake_v


def compute_next_version(current: str, bump: str, explicit: str) -> str:
    if explicit:
        if not SEMVER_RE.fullmatch(explicit):
            sys.exit(f"Invalid version '{explicit}': expected X.Y.Z")
        return explicit
    major, minor, patch = (int(part) for part in current.split("."))
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def collect_changes() -> tuple[str, str]:
    prev = subprocess.run(
        ["git", "describe", "--tags", "--abbrev=0", "--match", "v*"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    prev_tag = prev.stdout.strip() if prev.returncode == 0 else ""
    rev_range = f"{prev_tag}..HEAD" if prev_tag else "HEAD"
    log = subprocess.run(
        ["git", "log", "--no-merges", "--format=- %s", rev_range],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    changes = log.stdout.strip() or "- No commits found since the previous tag."
    return prev_tag, changes


def write_version(target: str) -> None:
    specs = [
        (CMAKE_PATH, CMAKE_VERSION_RE, rf"\g<1>{target}"),
        (PYPROJECT_PATH, PYPROJECT_VERSION_RE, rf"\g<1>{target}\g<3>"),
        (LOCK_PATH, LOCK_VERSION_RE, rf"\g<1>{target}\g<3>"),
    ]
    updated: list[tuple[pathlib.Path, str]] = []
    for path, pattern, repl in specs:
        text = path.read_text(encoding="utf-8")
        new_text, count = pattern.subn(repl, text, count=1)
        if count != 1:
            sys.exit(f"Expected 1 version match in {path.name}, found {count}")
        updated.append((path, new_text))
    for path, new_text in updated:
        path.write_text(new_text, encoding="utf-8")


def build_commit_message(version: str, prev_tag: str, changes: str) -> str:
    lead = f"Changes since {prev_tag}:" if prev_tag else "Included changes:"
    return f"chore: prepare release {version}\n\n{lead}\n{changes}\n"


def build_pr_body(version: str, prev_tag: str, changes: str) -> str:
    lead = (
        f"Prepare release `{version}` with all changes merged since `{prev_tag}`:"
        if prev_tag
        else f"Prepare release `{version}`:"
    )
    return (
        "## Summary\n\n"
        f"{lead}\n\n"
        f"{changes}\n\n"
        f"Merging this pull request tags `v{version}` on `main`.\n\n"
        "## AI use\n\n"
        "None (automated release workflow).\n\n"
        "## Testing\n\n"
        "- [ ] `cmake --build --preset debug` succeeds with zero warnings\n"
        "- [ ] `ctest --preset debug` passes (state which GPU or real-model tests ran or skipped)\n"
        "- [x] You formatted changed C++ files with `python3 tools/format.py` (no C++ files changed)\n"
        "- [ ] You added or updated tests in `tests/`\n"
        "- [ ] If you ported external code or added model reference data, you updated `THIRD_PARTY_NOTICES.md`\n"
        "- [ ] If you changed architecture, formats, or defaults, you added an ADR in `docs/adr/`\n\n"
        "## Hardware and benchmarks\n\n"
        "Skipped (version bump only).\n"
    )


def cmd_check() -> int:
    print(verify_matching_version())
    return 0


def cmd_bump(args: argparse.Namespace) -> int:
    current = verify_matching_version()
    target = compute_next_version(current, args.bump, args.version.strip())
    if target == current:
        sys.exit(f"Target version {target} equals current version {current}")

    tag = f"v{target}"
    existing = subprocess.run(
        ["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if existing.returncode == 0:
        sys.exit(f"Tag {tag} already exists")

    prev_tag, changes = collect_changes()
    write_version(target)

    if args.commit_msg_file:
        pathlib.Path(args.commit_msg_file).write_text(
            build_commit_message(target, prev_tag, changes), encoding="utf-8"
        )
    if args.pr_body_file:
        pathlib.Path(args.pr_body_file).write_text(
            build_pr_body(target, prev_tag, changes), encoding="utf-8"
        )
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as out:
            out.write(f"current={current}\n")
            out.write(f"version={target}\n")
            out.write(f"branch=chore/release-{target}\n")
            out.write(f"prev_tag={prev_tag}\n")

    print(target)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or bump MacInfer release versions.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Verify all version files match and print the version.")

    bump = sub.add_parser("bump", help="Bump CMakeLists.txt, pyproject.toml, and uv.lock.")
    bump.add_argument("--bump", choices=["patch", "minor", "major"], default="patch")
    bump.add_argument("--version", default="", help="Explicit X.Y.Z version (overrides --bump).")
    bump.add_argument("--commit-msg-file", default="", help="Write commit message to this path.")
    bump.add_argument("--pr-body-file", default="", help="Write PR body to this path.")
    bump.add_argument("--github-output", default="", help="Append GitHub Actions outputs here.")

    args = parser.parse_args()
    if args.command == "check":
        return cmd_check()
    return cmd_bump(args)


if __name__ == "__main__":
    raise SystemExit(main())
