#!/usr/bin/env python3
"""Downloads, inspects, or packs optional safetensors reference files for tests/data/.

MacInfer keeps small fixtures in git and treats large real-model safetensors
reference files as optional test data. Every test that needs one of these files
skips automatically when the file is absent.

Run from the repository root:

    # Compare local files against the SHA-256 manifest:
    python3 tools/fetch_test_data.py --check

    # Pack local files into one folder with flat names for a GitHub Release upload:
    python3 tools/fetch_test_data.py --pack /tmp/macinfer-test-data

    # Download missing files from the default release URL and compare each SHA-256 hash:
    python3 tools/fetch_test_data.py
    python3 tools/fetch_test_data.py --base-url https://github.com/JonathanBerhe/macinfer/releases/download/v0.1.0
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.client
import os
import pathlib
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHUNK_BYTES = 1 << 20  # 1 MiB
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_BASE_URL = "https://github.com/JonathanBerhe/macinfer/releases/download/v0.1.0"


@dataclasses.dataclass(frozen=True)
class Asset:
    model: str
    rel_path: str
    release_name: str
    sha256: str


ASSETS: tuple[Asset, ...] = (
    Asset(
        model="deepseek-v4-flash",
        rel_path="tests/data/deepseek-v4-flash/layers.safetensors",
        release_name="deepseek-v4-flash-layers.safetensors",
        sha256="41f2c9bec464f5371588513c7e56274c48f5fbf801577053b900b4d52d8d7bbc",
    ),
    Asset(
        model="deepseek-v4-flash",
        rel_path="tests/data/deepseek-v4-flash/model.safetensors",
        release_name="deepseek-v4-flash-model.safetensors",
        sha256="6fb5e79bde3437d26192507fb2bbd98b06ee5bab656c1b550f8880168bf640e7",
    ),
    Asset(
        model="gpt-oss-20b",
        rel_path="tests/data/gpt-oss-20b/layers.safetensors",
        release_name="gpt-oss-20b-layers.safetensors",
        sha256="ecc81352f20cb83c3f561ad3777685ba924f6bc4de1e4492e14c0ba79aad7dec",
    ),
    Asset(
        model="gpt-oss-20b",
        rel_path="tests/data/gpt-oss-20b/model.safetensors",
        release_name="gpt-oss-20b-model.safetensors",
        sha256="2bb037c360997c0937b638224bfb1f0d0e8ea8ecc09eccdd427907b708972ccb",
    ),
    Asset(
        model="inkling-2-mini",
        rel_path="tests/data/inkling-2-mini/layers.safetensors",
        release_name="inkling-2-mini-layers.safetensors",
        sha256="b8781d5c4ee3d3e8d25e01bd64d0aa392ef58f3f4308cb3ed20c0527f5465324",
    ),
)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def select_assets(models: list[str] | None) -> list[Asset]:
    if not models:
        return list(ASSETS)
    wanted = set(models)
    return [asset for asset in ASSETS if asset.model in wanted]


def require_http_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"base URL must use http:// or https:// with a host name, got {raw_url!r}"
        )
    return raw_url.rstrip("/")


def cmd_check(assets: list[Asset]) -> int:
    ok = True
    for asset in assets:
        path = ROOT / asset.rel_path
        if not path.is_file():
            print(f"MISSING  {asset.rel_path}")
            ok = False
            continue
        actual = sha256_file(path)
        if actual != asset.sha256:
            print(f"MISMATCH {asset.rel_path}")
            print(f"  expected: {asset.sha256}")
            print(f"  actual:   {actual}")
            ok = False
            continue
        size_mb = path.stat().st_size / 1e6
        print(f"OK       {asset.rel_path} ({size_mb:.1f} MB)")
    return 0 if ok else 1


def cmd_pack(assets: list[Asset], out_dir: pathlib.Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        src = ROOT / asset.rel_path
        if not src.is_file():
            print(f"error: missing source file {src}", file=sys.stderr)
            return 1
        actual = sha256_file(src)
        if actual != asset.sha256:
            print(f"error: SHA-256 mismatch for {src}", file=sys.stderr)
            return 1
        dst = out_dir / asset.release_name
        shutil.copy2(src, dst)
        print(f"PACKED   {dst.name}")
    return 0


def download_one(url: str, dst: pathlib.Path, expected_sha256: str, timeout: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    digest = hashlib.sha256()
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".part",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            with urllib.request.urlopen(url, timeout=timeout) as response:
                while chunk := response.read(CHUNK_BYTES):
                    digest.update(chunk)
                    handle.write(chunk)
        actual = digest.hexdigest()
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {dst.name}: expected {expected_sha256}, got {actual}"
            )
        tmp_path.replace(dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def cmd_fetch(assets: list[Asset], base_url: str, force: bool, timeout: float) -> int:
    try:
        base = require_http_url(base_url)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    for asset in assets:
        dst = ROOT / asset.rel_path
        if dst.is_file() and not force:
            if sha256_file(dst) == asset.sha256:
                print(f"SKIP     {asset.rel_path} (already matches SHA-256)")
                continue
        url = f"{base}/{asset.release_name}"
        print(f"FETCH    {url} -> {asset.rel_path}")
        try:
            download_one(url, dst, asset.sha256, timeout)
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    known_models = sorted({asset.model for asset in ASSETS})
    parser = argparse.ArgumentParser(
        description="Download, compare, or pack optional safetensors test data for MacInfer."
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=known_models,
        help="Limit the operation to one or more model families.",
    )
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Compare local files in tests/data/ against the SHA-256 manifest.",
    )
    mode.add_argument(
        "--pack",
        type=pathlib.Path,
        metavar="DIR",
        help="Copy local files that match the manifest into DIR with flat release names.",
    )
    mode.add_argument(
        "--base-url",
        metavar="URL",
        help="Base HTTP or HTTPS URL for release assets (defaults to MACINFER_TEST_DATA_URL or v0.1.0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download files even if the local file already matches the manifest.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Network timeout in seconds per download (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.timeout <= 0:
        print("error: --timeout must be a positive number", file=sys.stderr)
        return 2

    assets = select_assets(args.model)
    if args.check:
        return cmd_check(assets)
    if args.pack is not None:
        return cmd_pack(assets, args.pack)

    base_url = args.base_url or os.environ.get("MACINFER_TEST_DATA_URL") or DEFAULT_BASE_URL
    return cmd_fetch(assets, base_url, args.force, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
