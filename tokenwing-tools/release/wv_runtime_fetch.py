#!/usr/bin/env python3
"""Fetch and SHA-256 verify the pinned wv_runtime_core binary for CUDA 13 releases.

Pure Python standard library (zero third-party dependencies) so GitHub Actions
Windows and Linux runners can invoke it directly before invoking build_windows.py
or build_linux.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.error
import urllib.request

DEFAULT_MANIFEST = Path(__file__).resolve().with_name("wv_runtime_manifest.json")
USER_AGENT = "tokenwing-release-packager/1.0"
CHUNK_BYTES = 1024 * 1024


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def load_manifest(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "variants" not in data:
        raise ValueError(f"Invalid wv_runtime manifest: {path}")
    return data


def verify_entry(entry: dict, variant: str) -> None:
    for key in ("filename", "size_bytes", "sha256", "url"):
        if key not in entry or not entry[key]:
            raise ValueError(f"Manifest entry for {variant} missing '{key}'")
    sha = str(entry["sha256"]).lower()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"Manifest entry for {variant} has invalid sha256: {sha!r}")
    if int(entry["size_bytes"]) <= 0:
        raise ValueError(f"Manifest entry for {variant} has invalid size_bytes")
    if not str(entry["url"]).startswith("https://"):
        raise ValueError(f"Manifest entry for {variant} must use https:// URL")


def fetch_variant(
    variant: str,
    dest_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    retries: int = 3,
    timeout_s: int = 180,
) -> Path:
    manifest = load_manifest(manifest_path)
    variants = manifest["variants"]
    if variant not in variants:
        raise KeyError(
            f"Variant {variant!r} not in {manifest_path} "
            f"(available: {', '.join(sorted(variants))})"
        )

    entry = variants[variant]
    verify_entry(entry, variant)

    expected_sha = str(entry["sha256"]).lower()
    expected_size = int(entry["size_bytes"])
    filename = str(entry["filename"])
    url = str(entry["url"])

    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / filename

    if out_path.is_file() and out_path.stat().st_size == expected_size:
        existing_sha, existing_size = sha256_file(out_path)
        if existing_size == expected_size and existing_sha == expected_sha:
            print(
                f"wv_runtime_fetch: verified cached {out_path} "
                f"({existing_size} B, sha256={existing_sha[:16]}...)",
                file=sys.stderr,
            )
            return out_path
        print(
            f"wv_runtime_fetch: cached {out_path} hash mismatch "
            f"({existing_sha[:16]} != {expected_sha[:16]}); re-downloading",
            file=sys.stderr,
        )

    last_err: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        tmp_path = dest_dir / f".{filename}.tmp.{os.getpid()}.{attempt}"
        try:
            print(
                f"wv_runtime_fetch: [{attempt}/{retries}] downloading {variant} -> {out_path}",
                file=sys.stderr,
            )
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            digest = hashlib.sha256()
            total = 0
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                with tmp_path.open("wb") as out:
                    while True:
                        chunk = resp.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        digest.update(chunk)
                        total += len(chunk)

            got_sha = digest.hexdigest()
            if total != expected_size:
                raise RuntimeError(
                    f"Size mismatch for {variant}: got {total} B, expected {expected_size} B"
                )
            if got_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for {variant}: got {got_sha}, expected {expected_sha}"
                )

            os.replace(tmp_path, out_path)
            print(
                f"wv_runtime_fetch: verified {out_path} "
                f"({total} B, sha256={got_sha[:16]}...)",
                file=sys.stderr,
            )
            return out_path
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_err = exc
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            print(
                f"wv_runtime_fetch: attempt {attempt}/{retries} failed: {exc}",
                file=sys.stderr,
            )
            if attempt < retries:
                time.sleep(min(10, 2 ** attempt))

    raise RuntimeError(f"Failed to fetch {variant} after {retries} attempts: {last_err}")


def run_self_test(manifest_path: Path) -> int:
    manifest = load_manifest(manifest_path)
    expected_variants = {
        "tokenwing-windows-x64-cuda13": "wv_runtime_core.dll",
        "tokenwing-linux-x64-cuda13": "wv_runtime_core.so",
    }
    variants = manifest.get("variants", {})
    for v, expected_file in expected_variants.items():
        if v not in variants:
            raise AssertionError(f"Missing expected variant {v} in {manifest_path}")
        verify_entry(variants[v], v)
        if variants[v]["filename"] != expected_file:
            raise AssertionError(
                f"Variant {v} filename {variants[v]['filename']!r} != {expected_file!r}"
            )

    # Verify cache-hit and hash-mismatch detection using a synthetic local file.
    with tempfile.TemporaryDirectory(prefix="wv_fetch_test_") as td:
        tmp_dir = Path(td)
        payload = b"synthetic-wv-runtime-test-payload"
        payload_sha = hashlib.sha256(payload).hexdigest()
        synth_manifest = tmp_dir / "manifest.json"
        synth_manifest.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "variants": {
                        "test-variant": {
                            "filename": "wv_runtime_core.dll",
                            "size_bytes": len(payload),
                            "sha256": payload_sha,
                            "url": "https://example.invalid/unreachable",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        out_dir = tmp_dir / "out"
        out_dir.mkdir()
        cached = out_dir / "wv_runtime_core.dll"
        cached.write_bytes(payload)

        # Must hit cache without touching network.
        got = fetch_variant("test-variant", out_dir, manifest_path=synth_manifest, retries=1)
        assert got == cached, f"Expected {cached}, got {got}"

        # Corrupting the cached byte must reject cache and fail (unreachable URL).
        cached.write_bytes(b"corrupted" + payload[9:])
        failed = False
        try:
            fetch_variant(
                "test-variant", out_dir, manifest_path=synth_manifest, retries=1, timeout_s=2
            )
        except RuntimeError:
            failed = True
        assert failed, "Expected hash mismatch to reject corrupted cached file"

    print(
        f"wv_runtime_fetch --self-test PASS "
        f"(version={manifest.get('version')}, abi={manifest.get('abi_version')}, "
        f"variants={sorted(expected_variants)})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", help="Release variant name (e.g. tokenwing-windows-x64-cuda13)")
    ap.add_argument("--dest", type=Path, help="Destination directory for wv_runtime_core.{dll,so}")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--self-test", action="store_true", help="Validate manifest and hash checks")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test(args.manifest)

    if not args.variant or not args.dest:
        ap.error("--variant and --dest are required unless --self-test is passed")

    out_path = fetch_variant(
        args.variant,
        args.dest,
        manifest_path=args.manifest,
        retries=args.retries,
        timeout_s=args.timeout,
    )
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
