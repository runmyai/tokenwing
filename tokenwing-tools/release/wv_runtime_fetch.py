#!/usr/bin/env python3
"""Fetch and SHA-256 verify pinned wv_runtime_core and wv_quant_plugin binaries.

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
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request

DEFAULT_MANIFEST = Path(__file__).resolve().with_name("wv_runtime_manifest.json")
USER_AGENT = "tokenwing-release-packager/1.0"
CHUNK_BYTES = 1024 * 1024
PLACEHOLDER_SHA256 = "0" * 64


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


def is_placeholder_entry(entry: dict) -> bool:
    return (
        str(entry.get("sha256", "")).lower() == PLACEHOLDER_SHA256
        and int(entry.get("size_bytes", 0)) == 0
    )


def verify_entry(entry: dict, variant: str, allow_placeholder: bool = False) -> None:
    for key in ("filename", "sha256", "url"):
        if key not in entry or not entry[key]:
            raise ValueError(f"Manifest entry for {variant} missing '{key}'")
    sha = str(entry["sha256"]).lower()
    if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError(f"Manifest entry for {variant} has invalid sha256: {sha!r}")
    if not (allow_placeholder and is_placeholder_entry(entry)):
        if int(entry.get("size_bytes", 0)) <= 0:
            raise ValueError(f"Manifest entry for {variant} has invalid size_bytes")
    if not str(entry["url"]).startswith("https://"):
        raise ValueError(f"Manifest entry for {variant} must use https:// URL")


def fetch_entry(
    section: str,
    variant: str,
    dest_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    retries: int = 3,
    timeout_s: int = 180,
    allow_pending: bool = False,
) -> Path | None:
    manifest = load_manifest(manifest_path)
    entries = manifest.get(section, {})
    if variant not in entries:
        if allow_pending:
            print(f"wv_runtime_fetch: no {section} entry for {variant}; skipping", file=sys.stderr)
            return None
        raise KeyError(
            f"Variant {variant!r} not in {manifest_path}[{section!r}] "
            f"(available: {', '.join(sorted(entries))})"
        )

    entry = entries[variant]
    filename = str(entry["filename"])

    # Allow CI/local workflows to inject pre-built plugin binaries via env override.
    if section == "quant_plugins":
        env_override = os.environ.get("TOKENWING_LOCAL_QUANT_PLUGIN", "").strip()
        if env_override:
            src = Path(env_override)
            if not src.is_file():
                raise FileNotFoundError(f"TOKENWING_LOCAL_QUANT_PLUGIN does not exist: {src}")
            dest_dir.mkdir(parents=True, exist_ok=True)
            out_path = dest_dir / filename
            shutil.copy2(src, out_path)
            got_sha, got_size = sha256_file(out_path)
            if not is_placeholder_entry(entry):
                exp_sha = str(entry["sha256"]).lower()
                exp_size = int(entry["size_bytes"])
                if got_size != exp_size or got_sha != exp_sha:
                    raise RuntimeError(
                        f"Local override SHA-256/size mismatch for {variant}: "
                        f"({got_size} B, {got_sha}) != ({exp_size} B, {exp_sha})"
                    )
            print(
                f"wv_runtime_fetch: staged local plugin override {out_path} "
                f"({got_size} B, sha256={got_sha[:16]}...)",
                file=sys.stderr,
            )
            return out_path

    if is_placeholder_entry(entry):
        if allow_pending or entry.get("optional", False):
            print(
                f"wv_runtime_fetch: {section}[{variant}] is pending publish (placeholder SHA-256); skipping",
                file=sys.stderr,
            )
            return None
        raise RuntimeError(f"{section}[{variant}] has placeholder SHA-256 and --allow-pending was not set")

    verify_entry(entry, variant, allow_placeholder=False)

    expected_sha = str(entry["sha256"]).lower()
    expected_size = int(entry["size_bytes"])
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
                f"wv_runtime_fetch: [{attempt}/{retries}] downloading {variant} ({section}) -> {out_path}",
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


def fetch_variant(
    variant: str,
    dest_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    retries: int = 3,
    timeout_s: int = 180,
) -> Path:
    res = fetch_entry(
        "variants", variant, dest_dir,
        manifest_path=manifest_path, retries=retries, timeout_s=timeout_s, allow_pending=False,
    )
    assert res is not None
    return res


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

    expected_plugins = {
        "tokenwing-windows-x64-vulkan": "wv_quant_plugin_vk_cpu.dll",
        "tokenwing-windows-x64-cuda12": "wv_quant_plugin_cu12.dll",
        "tokenwing-windows-x64-cuda13": "wv_quant_plugin_cu13.dll",
        "tokenwing-linux-x64-vulkan": "wv_quant_plugin_vk_cpu.so",
        "tokenwing-linux-x64-cuda12": "wv_quant_plugin_cu12.so",
        "tokenwing-linux-x64-cuda13": "wv_quant_plugin_cu13.so",
    }
    plugins = manifest.get("quant_plugins", {})
    for v, expected_file in expected_plugins.items():
        if v not in plugins:
            raise AssertionError(f"Missing expected quant_plugin {v} in {manifest_path}")
        verify_entry(plugins[v], v, allow_placeholder=True)
        if plugins[v]["filename"] != expected_file:
            raise AssertionError(
                f"Plugin {v} filename {plugins[v]['filename']!r} != {expected_file!r}"
            )

    # Verify cache-hit, placeholder-skip, and hash-mismatch detection using synthetic local files.
    with tempfile.TemporaryDirectory(prefix="wv_fetch_test_") as td:
        tmp_dir = Path(td)
        payload = b"synthetic-wv-runtime-test-payload"
        payload_sha = hashlib.sha256(payload).hexdigest()
        synth_manifest = tmp_dir / "manifest.json"
        synth_manifest.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "variants": {
                        "test-variant": {
                            "filename": "wv_runtime_core.dll",
                            "size_bytes": len(payload),
                            "sha256": payload_sha,
                            "url": "https://example.invalid/unreachable",
                        }
                    },
                    "quant_plugins": {
                        "test-plugin-pending": {
                            "filename": "wv_quant_plugin_vk_cpu.dll",
                            "size_bytes": 0,
                            "sha256": PLACEHOLDER_SHA256,
                            "url": "https://example.invalid/unreachable",
                            "optional": True,
                        },
                        "test-plugin-pinned": {
                            "filename": "wv_quant_plugin_vk_cpu.dll",
                            "size_bytes": len(payload),
                            "sha256": payload_sha,
                            "url": "https://example.invalid/unreachable",
                        },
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

        # Pending placeholder plugin must skip gracefully with allow_pending=True.
        got_pending = fetch_entry(
            "quant_plugins", "test-plugin-pending", out_dir,
            manifest_path=synth_manifest, retries=1, allow_pending=True,
        )
        assert got_pending is None, "Expected None for pending placeholder plugin"

        # Pinned plugin cache-hit must succeed.
        cached_plug = out_dir / "wv_quant_plugin_vk_cpu.dll"
        cached_plug.write_bytes(payload)
        got_plug = fetch_entry(
            "quant_plugins", "test-plugin-pinned", out_dir,
            manifest_path=synth_manifest, retries=1,
        )
        assert got_plug == cached_plug, f"Expected {cached_plug}, got {got_plug}"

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
        f"plugin_abi={manifest.get('plugin_abi_version')}, "
        f"variants={sorted(expected_variants)}, plugins={sorted(expected_plugins)})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", help="Release variant name (e.g. tokenwing-windows-x64-cuda13)")
    ap.add_argument("--dest", type=Path, help="Destination directory for fetched artifact")
    ap.add_argument("--kind", choices=("runtime", "plugin"), default="runtime",
                    help="Artifact section in manifest (runtime=variants, plugin=quant_plugins)")
    ap.add_argument("--allow-pending", action="store_true",
                    help="Exit 0 if a quant_plugins entry still has placeholder SHA-256")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--self-test", action="store_true", help="Validate manifest and hash checks")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test(args.manifest)

    if not args.variant or not args.dest:
        ap.error("--variant and --dest are required unless --self-test is passed")

    section = "variants" if args.kind == "runtime" else "quant_plugins"
    out_path = fetch_entry(
        section,
        args.variant,
        args.dest,
        manifest_path=args.manifest,
        retries=args.retries,
        timeout_s=args.timeout,
        allow_pending=args.allow_pending,
    )
    if out_path is not None:
        print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
