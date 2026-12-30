#!/usr/bin/env python3
"""Merge shard JSON reports produced by the verification runner."""

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--label", default="Verification")
    args = p.parse_args()
    results = []
    backends = []
    elapsed = 0.0
    for path in args.inputs:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        results.extend(data.get("results", []))
        for b in data.get("backends", []):
            if b not in backends:
                backends.append(b)
        elapsed += float(data.get("summary", {}).get("elapsed_sec", 0.0))
    results.sort(key=lambda r: r["name"])
    summary = {"total": len(results)}
    for b in backends:
        counts = {}
        for rec in results:
            st = rec.get(b, {}).get("status", "MISSING")
            counts[st] = counts.get(st, 0) + 1
        summary[b] = counts
    summary["elapsed_sec_sum_shards"] = round(elapsed, 2)
    group_stats = {}
    for rec in results:
        g = rec.get("group", "?")
        gs = group_stats.setdefault(g, {"total": 0, "pass": {b: 0 for b in backends}, "fail": {b: 0 for b in backends}})
        gs["total"] += 1
        for b in backends:
            st = rec.get(b, {}).get("status")
            if st == "PASS":
                gs["pass"][b] += 1
            else:
                gs["fail"][b] += 1
    failures = []
    for rec in results:
        for b in backends:
            info = rec.get(b, {})
            if info.get("status") != "PASS":
                failures.append({"name": rec["name"], "group": rec.get("group"), "backend": b,
                                 "status": info.get("status"), "detail": info.get("detail", "")})
    report = {"backends": backends, "summary": summary, "groups": group_stats, "failures": failures, "results": results}
    Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.summary_only:
        print(f"= {args.label} summary ({len(results)} operators) =")
        for b in backends:
            counts = summary[b]
            parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            print(f"  {b:5s}: {parts}")
        print("  per group:")
        for g in sorted(group_stats):
            gs = group_stats[g]
            ok = all(gs["fail"][b] == 0 for b in backends)
            print(f"    {g:12s} {gs['total']:3d} ops  " + "  ".join(f"{b}={gs['pass'][b]}/{gs['total']}" for b in backends) + ("" if ok else "  <-- FAIL"))
        if failures:
            print(f"  FAILURES ({len(failures)}):")
            for f in failures[:60]:
                print(f"    {f['name']} [{f['backend']}] {f['status']}: {str(f['detail'])[:150]}")
            if len(failures) > 60:
                print(f"    ... and {len(failures) - 60} more (see report)")
        else:
            print("  all selected operators PASS on all selected backends")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())