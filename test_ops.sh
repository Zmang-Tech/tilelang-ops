#!/usr/bin/env bash
# TachyonOps（超光算子库）双后端算子验证脚本 / dual-backend operator verification script
#
# 默认验证 ops_manifest.json 中全部 705 个 TachyonOps 算子（规范名 tachyon_<op>）：
#   * CUDA: 编译并在本地 NVIDIA GPU 上运行，与 PyTorch/ATen 参考结果对比
#   * CANN: 将全部 AscendC kernel lower 为源码（有 NPU/torch_npu 时可直接运行）
#
# 用法: ./test_ops.sh [选项]
#   -b, --backend <both|cuda|cann>   验证后端（默认 both）
#   -j, --jobs <N>                   并行分片数（默认 8）
#       --ops tachyon_add,tachyon_abs  只验证指定算子（规范名 tachyon_<op>；裸 ATen 名作为别名也可用）
#       --group g1,g2                只验证指定算子组
#       --exclude tachyon_add,tachyon_mm  排除指定算子
#       --cann-mode <auto|lower|run> CANN 模式（默认 auto：有 NPU 则运行，否则 lower 验证）
#       --timeout <秒>               单算子超时（默认 300）
#       --report-dir <dir>           报告/日志目录（默认 logs/verify）
#       --no-coverage-check          跳过 705 算子覆盖率检查（调试部分算子时使用）
#       --skip-src-check             跳过 src/ 生成文件一致性检查
#   -h, --help                       显示帮助
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

find_python() {
    local candidates=() py
    [[ -n "${TILELANG_PYTHON:-}" ]] && candidates+=("$TILELANG_PYTHON")
    candidates+=(
        /usr/local/anaconda3/envs/trainbase/bin/python
        /usr/local/anaconda3/envs/*/bin/python
        /opt/conda/envs/*/bin/python
        "$HOME"/miniconda3/envs/*/bin/python
        "$HOME"/anaconda3/envs/*/bin/python
        "$(command -v python3 2>/dev/null || true)"
        "$(command -v python 2>/dev/null || true)"
    )
    for py in "${candidates[@]}"; do
        [[ -n "$py" && -x "$py" ]] || continue
        if "$py" -c 'import tilelang, torch' >/dev/null 2>&1; then
            printf '%s\n' "$py"; return 0
        fi
    done
    return 1
}

BACKEND="both"
JOBS=""
REPORT_DIR="logs/verify"
COVERAGE_CHECK=1
SRC_CHECK=1
RUNNER_ARGS=()
FILTER_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -b|--backend) BACKEND="$2"; shift 2 ;;
        --backend=*) BACKEND="${1#*=}"; shift ;;
        -j|--jobs) JOBS="$2"; shift 2 ;;
        --jobs=*) JOBS="${1#*=}"; shift ;;
        --ops) FILTER_ARGS+=(--ops "$2"); shift 2 ;;
        --ops=*) FILTER_ARGS+=(--ops "${1#*=}"); shift ;;
        --group) FILTER_ARGS+=(--group "$2"); shift 2 ;;
        --group=*) FILTER_ARGS+=(--group "${1#*=}"); shift ;;
        --exclude) FILTER_ARGS+=(--exclude "$2"); shift 2 ;;
        --exclude=*) FILTER_ARGS+=(--exclude "${1#*=}"); shift ;;
        --cann-mode) RUNNER_ARGS+=(--cann-mode "$2"); shift 2 ;;
        --cann-mode=*) RUNNER_ARGS+=(--cann-mode "${1#*=}"); shift ;;
        --timeout) RUNNER_ARGS+=(--timeout "$2"); shift 2 ;;
        --timeout=*) RUNNER_ARGS+=(--timeout "${1#*=}"); shift ;;
        --report-dir) REPORT_DIR="$2"; shift 2 ;;
        --report-dir=*) REPORT_DIR="${1#*=}"; shift ;;
        --no-coverage-check) COVERAGE_CHECK=0; shift ;;
        --skip-src-check) SRC_CHECK=0; shift ;;
        -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[test_ops] 未知参数: $1" >&2; exit 2 ;;
    esac
done

case "$BACKEND" in both|cuda|cann) ;; *) echo "[test_ops] --backend 只能是 both、cuda 或 cann" >&2; exit 2 ;; esac

PYTHON_BIN="$(find_python)" || { echo "[test_ops] 错误: 未找到可导入 tilelang 与 torch 的 Python，请设置 TILELANG_PYTHON" >&2; exit 1; }
echo "[test_ops] python: $PYTHON_BIN"
echo "[test_ops] repo:   $ROOT"

if [[ "$COVERAGE_CHECK" -eq 1 ]]; then
    if ! "$PYTHON_BIN" scripts/verify_coverage.py; then
        echo "[test_ops] 错误: ops_manifest.json 中存在未注册的算子，无法执行全量验证" >&2
        exit 1
    fi
fi
if [[ "$SRC_CHECK" -eq 1 ]]; then
    if ! "$PYTHON_BIN" scripts/generate_src.py --check; then
        echo "[test_ops] 错误: src/ 生成文件已过期，请运行 python scripts/generate_src.py" >&2
        exit 1
    fi
fi

mkdir -p "$REPORT_DIR"
rm -f "$REPORT_DIR"/shard_*.json "$REPORT_DIR"/shard_*.log "$REPORT_DIR"/report.json

# 计算选中算子数量，用于决定分片数。
TOTAL_OPS="$("$PYTHON_BIN" -m tachyon_ops.runner "${FILTER_ARGS[@]}" --list | wc -l | tr -d ' ')"
if [[ "$TOTAL_OPS" -eq 0 ]]; then
    echo "[test_ops] 错误: 没有匹配的算子" >&2; exit 2
fi
if [[ -z "$JOBS" ]]; then
    JOBS="$(nproc 2>/dev/null || echo 4)"
    [[ "$JOBS" -gt 8 ]] && JOBS=8
    [[ "$JOBS" -gt "$TOTAL_OPS" ]] && JOBS="$TOTAL_OPS"
fi
echo "[test_ops] backend=$BACKEND  ops=$TOTAL_OPS  jobs=$JOBS  report_dir=$REPORT_DIR"

START_TS="$(date +%s)"
PIDS=()
if [[ "$JOBS" -le 1 ]]; then
    "$PYTHON_BIN" -m tachyon_ops.runner "${FILTER_ARGS[@]}" --backend "$BACKEND" "${RUNNER_ARGS[@]}" --json "$REPORT_DIR/shard_0.json"
    RC=$?
else
    for ((k=0; k<JOBS; k++)); do
        "$PYTHON_BIN" -m tachyon_ops.runner "${FILTER_ARGS[@]}" --backend "$BACKEND" "${RUNNER_ARGS[@]}" \
            --shard "$k/$JOBS" --json "$REPORT_DIR/shard_$k.json" --quiet > "$REPORT_DIR/shard_$k.log" 2>&1 &
        PIDS+=($!)
    done
    RC=0
    for pid in "${PIDS[@]}"; do
        if ! wait "$pid"; then RC=1; fi
    done
fi
END_TS="$(date +%s)"

SHARDS=("$REPORT_DIR"/shard_*.json)
if [[ ! -f "${SHARDS[0]}" ]]; then
    echo "[test_ops] 错误: 未生成验证报告，请检查 $REPORT_DIR/shard_*.log" >&2
    for f in "$REPORT_DIR"/shard_*.log; do [[ -f "$f" ]] && { echo "--- $f ---"; tail -n 20 "$f"; }; done
    exit 1
fi

"$PYTHON_BIN" scripts/merge_reports.py "${SHARDS[@]}" --output "$REPORT_DIR/report.json"
MERGE_RC=$?
echo "[test_ops] 总耗时: $((END_TS - START_TS))s  报告: $REPORT_DIR/report.json"
if [[ "$RC" -ne 0 || "$MERGE_RC" -ne 0 ]]; then
    echo "[test_ops] 验证未通过" >&2
    exit 1
fi
echo "[test_ops] 全部通过 (backend=$BACKEND, ops=$TOTAL_OPS)"
exit 0