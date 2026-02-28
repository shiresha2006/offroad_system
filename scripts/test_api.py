#!/usr/bin/env python3
"""
scripts/test_api.py
--------------------
Smoke-test script for the running API server.

Usage:
    # Make sure the server is running first:
    #   ./scripts/run_dev.sh
    python scripts/test_api.py [--url http://localhost:5000] [--image path/to/image.jpg]
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("Install requests:  pip install requests")
    sys.exit(1)


def _header(title: str) -> None:
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print(f"{'─' * 50}")


def _ok(label: str, value: object = "") -> None:
    print(f"  ✓  {label}: {value}")


def _fail(label: str, detail: str = "") -> None:
    print(f"  ✗  {label}: {detail}")


def test_health(base_url: str) -> bool:
    _header("GET /api/health")
    r = requests.get(f"{base_url}/api/health", timeout=5)
    ok = r.status_code == 200 and r.json().get("status") == "ok"
    if ok:
        d = r.json()
        _ok("status",      d["status"])
        _ok("model_loaded", d["model_loaded"])
        _ok("device",       d["device"])
        _ok("num_classes",  d["num_classes"])
    else:
        _fail("health check", r.text[:200])
    return ok


def test_classes(base_url: str) -> bool:
    _header("GET /api/classes")
    r = requests.get(f"{base_url}/api/classes", timeout=5)
    ok = r.status_code == 200
    if ok:
        classes = r.json().get("classes", [])
        _ok("classes returned", len(classes))
        for c in classes:
            print(f"     id={c['id']}  name={c['name']}  color={c['color']}")
    else:
        _fail("classes endpoint", r.text[:200])
    return ok


def test_segment(base_url: str, image_path: Path) -> bool:
    _header(f"POST /api/segment  ({image_path.name})")
    with open(image_path, "rb") as fh:
        t0 = time.perf_counter()
        r  = requests.post(
            f"{base_url}/api/segment",
            files={"file": (image_path.name, fh, "image/jpeg")},
            timeout=60,
        )
        elapsed = (time.perf_counter() - t0) * 1000

    ok = r.status_code == 200 and r.json().get("success")
    if ok:
        d = r.json()
        _ok("HTTP status",     r.status_code)
        _ok("latency_ms",      d["latency_ms"])
        _ok("round-trip ms",   f"{elapsed:.0f}")
        _ok("image_shape",     d["image_shape"])
        _ok("mask_b64 prefix", d["mask_b64"][:30] + "…")
        _ok("statistics rows", len(d["statistics"]))
        print()
        for s in d["statistics"]:
            bar_w = int(s["coverage_pct"] / 2)
            bar   = "█" * bar_w
            print(f"     {s['class_name']:12s} {s['coverage_pct']:6.2f}%  {bar}")
    else:
        _fail("segment endpoint", r.text[:400])
    return ok


def test_csv(base_url: str, image_path: Path) -> bool:
    _header(f"POST /api/segment/csv  ({image_path.name})")
    with open(image_path, "rb") as fh:
        r = requests.post(
            f"{base_url}/api/segment/csv",
            files={"file": (image_path.name, fh, "image/jpeg")},
            timeout=60,
        )
    ok = r.status_code == 200 and "text/csv" in r.headers.get("Content-Type", "")
    if ok:
        lines = r.text.splitlines()
        _ok("Content-Type", r.headers["Content-Type"])
        _ok("header row",   lines[0])
        _ok("data rows",    len(lines) - 1)
    else:
        _fail("csv endpoint", r.text[:200])
    return ok


def test_error_handling(base_url: str) -> bool:
    _header("Error handling")
    results = []

    # 404
    r = requests.get(f"{base_url}/api/does-not-exist", timeout=5)
    passed = r.status_code == 404 and "error" in r.json()
    results.append(passed)
    (print(f"  ✓  404 → JSON error") if passed else print(f"  ✗  404 response unexpected"))

    # 400 — no file
    r = requests.post(f"{base_url}/api/segment", timeout=5)
    passed = r.status_code in (400, 415)
    results.append(passed)
    (print(f"  ✓  400/415 on empty request") if passed else print(f"  ✗  expected 400/415, got {r.status_code}"))

    return all(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="API smoke test")
    parser.add_argument("--url",   default="http://localhost:5000", help="Base URL of the API")
    parser.add_argument("--image", default=None, help="Path to a test image (optional)")
    args = parser.parse_args()

    print("\n═══════════════════════════════════════")
    print("  TERRA API — Smoke Test")
    print(f"  Target: {args.url}")
    print("═══════════════════════════════════════")

    results: list[bool] = []
    results.append(test_health(args.url))
    results.append(test_classes(args.url))
    results.append(test_error_handling(args.url))

    if args.image:
        img = Path(args.image)
        if img.exists():
            results.append(test_segment(args.url, img))
            results.append(test_csv(args.url, img))
        else:
            print(f"\n  ⚠  Image not found: {img}  (skipping inference tests)")
    else:
        print("\n  ℹ  Pass --image <path> to run inference tests.")

    passed = sum(results)
    total  = len(results)
    print(f"\n{'═' * 50}")
    print(f"  Results: {passed}/{total} passed")
    print(f"{'═' * 50}\n")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
