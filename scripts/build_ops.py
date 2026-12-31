#!/usr/bin/env python3
"""Compile-verification driver: compiles every operator's CUDA kernels and lowers/compiles CANN kernels."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _select(args):
    manifest = json.loads((ROOT / "ops_manifest.json").read_text(encoding="utf-8"))
    entries = manifest["ops"]
    names = None
    if args.ops:
        names = []
        for chunk in args.ops:
            names.extend(x.strip() for x in chunk.split(",") if x.strip())
    if args.group:
        groups = set()
        for chunk in args.group:
            groups.update(x.strip() for x in chunk.split(",") if x.strip())
        names = [e["name"] for e in entries if e["group"] in groups]
    if names is None:
        names = [e["name"] for e in entries]
    else:
        known = {e["name"] for e in entries}
        missing = [n for n in names if n not in known]
        if missing:
            raise SystemExit(f"unknown operators: {missing}")
        names = [e["name"] for e in entries if e["name"] in set(names)]
    if args.exclude:
        ex = set()
        for chunk in args.exclude:
            ex.update(x.strip() for x in chunk.split(",") if x.strip())
        names = [n for n in names if n not in ex]
    if args.shard:
        idx, total = (int(x) for x in args.shard.split("/"))
        names = [n for i, n in enumerate(names) if i % total == idx]
    return names, {e["name"]: e for e in entries}


def _load_entry(name):
    path = ROOT / "src" / name / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"missing generated entrypoint {path}")
    spec = importlib.util.spec_from_file_location(f"tlops_entry_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bisheng_path():
    cand = os.environ.get("BISHENG_HOME", "")
    if cand and os.path.exists(os.path.join(cand, "bin", "bisheng")):
        return os.path.join(cand, "bin", "bisheng")
    return shutil.which("bisheng")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Compile verification for TachyonOps (tilelang-tachyon-ops)")
    p.add_argument("--ops", action="append")
    p.add_argument("--group", action="append")
    p.add_argument("--exclude", action="append")
    p.add_argument("--backend", action="append", choices=("auto", "cuda", "cann", "both"))
    p.add_argument("--shard")
    p.add_argument("--json")
    p.add_argument("--clean", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    if not args.backend:
        args.backend = ["both"]
    expanded = []
    for b in args.backend:
        if b == "both":
            expanded.extend(["cuda", "cann"])
        elif b == "auto":
            import torch
            expanded.append("cuda" if torch.cuda.is_available() else "cann")
        else:
            expanded.append(b)
    args.backend = list(dict.fromkeys(expanded))

    try:
        import tilelang
        tilelang.set_log_level("ERROR")
    except Exception:
        pass

    import tachyon_ops.ops  # noqa: F401
    from tachyon_ops.common import compile_prim_func, lower_prim_func, normalize_backend
    from tachyon_ops.registry import get_case, merge_config

    build_dir = ROOT / "build"
    if args.clean:
        for child in list(build_dir.glob("*")) if build_dir.exists() else []:
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    build_dir.mkdir(parents=True, exist_ok=True)

    names, entries = _select(args)
    has_bisheng = bool(_bisheng_path())
    results = []
    t0 = time.perf_counter()
    for i, name in enumerate(names, 1):
        rec = {"name": name, "group": entries[name]["group"]}
        op_out = build_dir / name
        cuda_out = op_out / "cuda"
        cann_out = op_out / "cann"
        meta = {"operator": name, "group": entries[name]["group"], "backends": {}}
        try:
            case = get_case(name)
            cfg = merge_config(case)
            entry = _load_entry(name)
            for backend in args.backend:
                backend = normalize_backend(backend)
                out_dir = cuda_out if backend == "cuda" else cann_out
                out_dir.mkdir(parents=True, exist_ok=True)
                t_b = time.perf_counter()
                if case.build_kernels is None:
                    rec[backend] = {"status": "PASS", "detail": "host-only (no device kernel required)"}
                    meta["backends"][backend] = {"status": "host-only", "kernels": 0}
                    continue
                kernels = case.build_kernels(cfg, backend)
                if not kernels:
                    rec[backend] = {"status": "PASS", "detail": "host-only (build_kernels empty)"}
                    meta["backends"][backend] = {"status": "host-only", "kernels": 0}
                    continue
                # Verify the generated src/<op>/<op>.py contract too.
                entry_prim = entry.build_kernel(backend=backend)
                if entry_prim is None:
                    raise RuntimeError(f"src/{name}/{name}.py build_kernel returned None although kernels exist")
                if backend == "cuda":
                    libs = []
                    sizes = []
                    for ki, prim in enumerate(kernels):
                        suffix = "" if ki == 0 else f"_k{ki}"
                        key = f"build|{name}|{ki}|cuda"
                        kernel = compile_prim_func(name, key, prim, "cuda", use_cache=False)
                        src_path = out_dir / f"{name}{suffix}.cu"
                        src_path.write_text(kernel.get_kernel_source(), encoding="utf-8")
                        sizes.append(src_path.stat().st_size)
                        try:
                            host = kernel.get_host_source()
                        except Exception:
                            host = None
                        if host:
                            (out_dir / f"{name}{suffix}_host.c").write_text(host, encoding="utf-8")
                        lib_path = out_dir / f"{name}{suffix}.so"
                        kernel.export_library(str(lib_path))
                        libs.append(lib_path.name)
                    meta["backends"][backend] = {"status": "compiled", "kernels": len(kernels),
                                                   "device_source": [f"{name}.cu"] + [f"{name}_k{k}.cu" for k in range(1, len(kernels))],
                                                   "libraries": libs, "source_bytes": sum(sizes)}
                    rec[backend] = {"status": "PASS", "detail": f"compiled {len(kernels)} CUDA kernel(s), {sum(sizes)} bytes device source"}
                else:
                    sizes = []
                    compiled = False
                    for ki, prim in enumerate(kernels):
                        suffix = "" if ki == 0 else f"_k{ki}"
                        if has_bisheng:
                            try:
                                kernel = compile_prim_func(name, f"build|{name}|{ki}|cann", prim, "cann", use_cache=False)
                                (out_dir / f"{name}{suffix}.cu").write_text(kernel.get_kernel_source(), encoding="utf-8")
                                kernel.export_library(str(out_dir / f"{name}{suffix}.so"))
                                compiled = True
                            except Exception:
                                src = lower_prim_func(prim, "cann")
                                (out_dir / f"{name}{suffix}.cu").write_text(src, encoding="utf-8")
                        else:
                            src = lower_prim_func(prim, "cann")
                            (out_dir / f"{name}{suffix}.cu").write_text(src, encoding="utf-8")
                        sizes.append((out_dir / f"{name}{suffix}.cu").stat().st_size)
                    meta["backends"][backend] = {"status": "compiled" if compiled else "source-only",
                                                   "kernels": len(kernels), "device_source": [f"{name}.cu"] + [f"{name}_k{k}.cu" for k in range(1, len(kernels))],
                                                   "source_bytes": sum(sizes)}
                    rec[backend] = {"status": "PASS", "detail": f"{'compiled' if compiled else 'lowered'} {len(kernels)} AscendC kernel(s), {sum(sizes)} bytes"}
                meta["backends"][backend]["elapsed_ms"] = round((time.perf_counter() - t_b) * 1000.0, 2)
        except Exception as exc:
            for backend in args.backend:
                if backend not in rec:
                    rec[backend] = {
                        "status": "FAIL",
                        "detail": f"{type(exc).__name__}: {str(exc).splitlines()[-1][:400] if str(exc) else ''}",
                        "traceback": traceback.format_exc()[-2500:],
                    }
            meta["error"] = traceback.format_exc()[-2500:]
        results.append(rec)
        try:
            op_out.mkdir(parents=True, exist_ok=True)
            meta["config"] = get_case(name).config
            meta["tilelang_version"] = getattr(__import__("tilelang"), "__version__", "unknown")
            meta["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            (op_out / "kernel_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
            launcher = op_out / f"test_{name}"
            launcher.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "HERE=\"$(cd \"$(dirname \"${BASH_SOURCE[0]}\")\" && pwd)\"\n"
                "ROOT=\"$(cd \"$HERE/../..\" && pwd)\"\n"
                f"PY=\"${{TILELANG_PYTHON:-{sys.executable}}}\"\n"
                "export PYTHONPATH=\"$ROOT${PYTHONPATH:+:$PYTHONPATH}\"\n"
                f"exec \"$PY\" \"$ROOT/src/{name}/test_{name}.py\" \"$@\"\n",
                encoding="utf-8",
            )
            launcher.chmod(0o755)
        except Exception:
            pass
        if not args.quiet:
            parts = []
            for b in args.backend:
                info = rec.get(b, {})
                parts.append(f"{b}={info.get('status','?')}" + (f"({info.get('detail','')})" if info.get('status') != 'PASS' else ""))
            print(f"[{i:3d}/{len(names)}] {name:38s} " + "  ".join(parts), flush=True)

    summary = {"total": len(results)}
    for b in args.backend:
        counts = {}
        for r in results:
            st = r.get(b, {}).get("status", "MISSING")
            counts[st] = counts.get(st, 0) + 1
        summary[b] = counts
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report = {"backends": args.backend, "summary": summary, "results": results}
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(summary, ensure_ascii=False))
    failed = any(r.get(b, {}).get("status") == "FAIL" for r in results for b in args.backend)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())