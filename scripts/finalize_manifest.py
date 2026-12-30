#!/usr/bin/env python3
"""Finalize ops_manifest.json with implementation metadata from the live registry."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main() -> int:
    manifest_path = ROOT / "ops_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    import tilelang_ops.ops  # noqa: F401
    from tilelang_ops.registry import CASES

    missing = []
    host = []
    for op in manifest["ops"]:
        case = CASES.get(op["name"])
        if case is None:
            op["status"] = "missing"
            op["device_kernel"] = False
            missing.append(op["name"])
            continue
        op["status"] = "implemented"
        op["device_kernel"] = case.build_kernels is not None
        op["cann_mode"] = case.cann_mode
        op["backends"] = ["cuda", "cann"]
        op["group"] = case.group
        if case.build_kernels is None:
            host.append(op["name"])
    manifest["implemented"] = len(manifest["ops"]) - len(missing)
    manifest["host_meta_ops"] = len(host)
    manifest["device_kernel_ops"] = len(manifest["ops"]) - len(host)
    manifest["devices"] = ["cuda", "cann"]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest updated: {manifest['implemented']}/{len(manifest['ops'])} implemented, {len(host)} host/meta, {len(missing)} missing")
    return 1 if missing else 0

if __name__ == "__main__":
    raise SystemExit(main())