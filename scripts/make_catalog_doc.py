#!/usr/bin/env python3
"""Generate docs/OPERATOR_CATALOG.md from the registered OpCases."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "docs" / "OPERATOR_CATALOG.md"))
    args = p.parse_args()
    manifest = json.loads((ROOT / "ops_manifest.json").read_text(encoding="utf-8"))
    import tachyon_ops.ops  # noqa: F401
    from tachyon_ops.registry import CASES

    lines = []
    version = manifest.get("version", "0.2.0")
    lines.append(f"# TachyonOps Operator Catalog — 超光算子库 v{version} (`ops-v001`)")

    lines.append("This catalog lists every ATen base operator in `docs/OPS.md` under its canonical TachyonOps name (`tachyon_<op>`), its family, whether it is implemented with a TileLang device kernel or host/meta semantics, and the canonical test case exercised by `test_ops.sh` (see each module's `notes`/docstrings for details).")

    total = len(manifest["ops"])
    host = [o["name"] for o in manifest["ops"] if o["name"] in CASES and CASES[o["name"]].build_kernels is None]
    lines.append(f"- Total operators: **{total}**")

    lines.append(f"- TileLang device-kernel operators: **{total - len(host)}**")

    lines.append(f"- Host/meta operators (no device kernel needed): **{len(host)}**")

    lines.append("")

    lines.append("## Host/meta operators")

    lines.append("")

    lines.append("These operators are pure metadata/view operations (shape/stride/dtype inspection, views, memory pinning) whose semantics are identical on CUDA and CANN and are executed host-side, exactly as in ATen's meta kernels:")

    lines.append("")

    lines.append(", ".join(f"`{n}`" for n in sorted(host)) if host else "(none)")

    lines.append("")

    lines.append("## Per-group counts")

    lines.append("")

    lines.append("| Group | Ops | Device kernels | Host/meta |")

    lines.append("| :--- | ---: | ---: | ---: |")
    groups = {}
    by_name = {o["name"]: o["group"] for o in manifest["ops"]}
    for o in manifest["ops"]:
        g = o["group"]
        rec = groups.setdefault(g, [0, 0, 0])
        rec[0] += 1
        if o["name"] in CASES and CASES[o["name"]].build_kernels is None:
            rec[2] += 1
        else:
            rec[1] += 1
    for g in sorted(groups):
        t, k, h = groups[g]
        lines.append(f"| `{g}` | {t} | {k} | {h} |")
    lines.append("")

    lines.append("## Full operator list")

    lines.append("")

    lines.append("| Operator | Group | Implementation | In-place | Canonical test case / notes |")

    lines.append("| :--- | :--- | :--- | :---: | :--- |")
    for op in manifest["ops"]:
        name, g = op["name"], op["group"]
        case = CASES.get(name)
        if case is None:
            lines.append(f"| `{name}` | {g} | missing | | |")
            continue
        impl = "host/meta" if case.build_kernels is None else "TileLang kernel"
        notes = (case.notes or "").replace("|", "/").replace("\n", " ")
        if not notes:
            compact = json.dumps(case.config, ensure_ascii=False, sort_keys=True, default=str)
            notes = "config: " + compact
        if len(notes) > 180:
            notes = notes[:177] + "..."
        lines.append(f"| `{name}` | {g} | {impl} | {'yes' if case.inplace else ''} | {notes} |")
    lines.append("")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)  # docs/ is workspace-local and not tracked in Git
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({total} ops, {len(host)} host/meta)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())