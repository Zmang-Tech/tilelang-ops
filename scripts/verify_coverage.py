#!/usr/bin/env python3
"""Check which ops from ops_manifest.json are registered, and print progress per group."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    manifest = json.loads((ROOT / "ops_manifest.json").read_text(encoding="utf-8"))
    from tilelang_ops.registry import CASES
    import tilelang_ops.ops  # noqa: F401

    expected = {op["name"]: op for op in manifest["ops"]}
    registered = set(CASES)
    missing = sorted(set(expected) - registered)
    extra = sorted(registered - set(expected))
    by_group = {}
    for name, meta in expected.items():
        g = meta["group"]
        by_group.setdefault(g, {"total": 0, "done": 0, "missing": []})
        by_group[g]["total"] += 1
        if name in registered:
            by_group[g]["done"] += 1
        else:
            by_group[g]["missing"].append(name)
    print(f"registered {len(registered)} / {len(expected)} ops")
    for g in sorted(by_group):
        info = by_group[g]
        print(f"  {g:12s} {info['done']:3d}/{info['total']:3d}" + (f"  missing: {', '.join(info['missing'][:8])}" + (" ..." if len(info['missing']) > 8 else "") if info["missing"] else ""))
    if extra:
        print(f"  extra (not in OPS.md): {extra}")
    if missing:
        print(f"MISSING ({len(missing)}): {', '.join(missing)}")
        return 1
    if extra:
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())