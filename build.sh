#!/usr/bin/env bash
# TachyonOps（超光算子库）编译验证脚本 / compile verification script (CUDA + CANN)
#
# 编译 ops_manifest.json 中的全部 705 个 TachyonOps 算子（规范名 tachyon_<op>）：
#   * CUDA: 编译每个 kernel 为 build/tachyon_<op>/cuda/tachyon_<op>.so，并保存设备端/主机端源码
#   * CANN: 有 bisheng 时编译，否则 lower 为 build/tachyon_<op>/cann/tachyon_<op>.cu (AscendC 源码)
#
# 用法: ./build.sh [选项]
#   -b, --backend <both|cuda|cann>   编译后端（默认 both）
#   -j, --jobs <N>                   并行分片数（默认 8）
#       --ops tachyon_add,tachyon_abs  只编译指定算子（规范名 tachyon_<op>；裸 ATen 名作为别名也可用）
#       --group g1,g2                只编译指定算子组
#       --exclude tachyon_add,tachyon_mm  排除指定算子
#       --no-coverage-check          跳过 705 算子覆盖率检查
#       --skip-src-check             跳过 src/ 生成文件一致性检查
#   -c, --clean                      清理 build/ 后重新编译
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
CLEAN=0
COVERAGE_CHECK=1
SRC_CHECK=1
BUILD_ARGS=()
FILTER_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -b|--backend) BACKEND="$2"; shift 2 ;;
        --backend=*) BACKEND="${1#*=}"; shift ;;
        -j|--jobs) JOBS="$2"; shift 2 ;;
        --jobs=*) JOBS="${1#*=}"; shift ;;
        -c|--clean) CLEAN=1; shift ;;
        --ops) FILTER_ARGS+=(--ops "$2"); shift 2 ;;
        --ops=*) FILTER_ARGS+=(--ops "${1#*=}"); shift ;;
        --group) FILTER_ARGS+=(--group "$2"); shift 2 ;;
        --group=*) FILTER_ARGS+=(--group "${1#*=}"); shift ;;
        --exclude) FILTER_ARGS+=(--exclude "$2"); shift 2 ;;
        --exclude=*) FILTER_ARGS+=(--exclude "${1#*=}"); shift ;;
        --no-coverage-check) COVERAGE_CHECK=0; shift ;;
        --skip-src-check) SRC_CHECK=0; shift ;;
        -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "[build] 未知参数: $1" >&2; exit 2 ;;
    esac
done

case "$BACKEND" in both|cuda|cann) ;; *) echo "[build] --backend 只能是 both、cuda 或 cann" >&2; exit 2 ;; esac

PYTHON_BIN="$(find_python)" || { echo "[build] 错误: 未找到可导入 tilelang 与 torch 的 Python，请设置 TILELANG_PYTHON" >&2; exit 1; }
echo "[build] python: $PYTHON_BIN"
echo "[build] repo:   $ROOT"

if [[ "$COVERAGE_CHECK" -eq 1 ]]; then
    "$PYTHON_BIN" scripts/verify_coverage.py || { echo "[build] 错误: 存在未注册算子" >&2; exit 1; }
fi
if [[ "$SRC_CHECK" -eq 1 ]]; then
    "$PYTHON_BIN" scripts/generate_src.py --check || { echo "[build] 错误: src/ 生成文件已过期" >&2; exit 1; }
fi
if [[ "$CLEAN" -eq 1 ]]; then
    rm -rf build
fi
REPORT_DIR="logs/build"
mkdir -p "$REPORT_DIR" build
rm -f "$REPORT_DIR"/shard_*.json "$REPORT_DIR"/shard_*.log "$REPORT_DIR"/report.json

TOTAL_OPS="$("$PYTHON_BIN" -m tachyon_ops.runner "${FILTER_ARGS[@]}" --list | wc -l | tr -d ' ')"
if [[ "$TOTAL_OPS" -eq 0 ]]; then echo "[build] 没有匹配的算子" >&2; exit 2; fi
if [[ -z "$JOBS" ]]; then
    JOBS="$(nproc 2>/dev/null || echo 4)"
    [[ "$JOBS" -gt 8 ]] && JOBS=8
    [[ "$JOBS" -gt "$TOTAL_OPS" ]] && JOBS="$TOTAL_OPS"
fi
echo "[build] backend=$BACKEND  ops=$TOTAL_OPS  jobs=$JOBS"
START_TS="$(date +%s)"
PIDS=()
for ((k=0; k<JOBS; k++)); do
    "$PYTHON_BIN" scripts/build_ops.py "${FILTER_ARGS[@]}" --backend "$BACKEND" --shard "$k/$JOBS" \
        --json "$REPORT_DIR/shard_$k.json" --quiet > "$REPORT_DIR/shard_$k.log" 2>&1 &
    PIDS+=($!)
done
RC=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then RC=1; fi
done
END_TS="$(date +%s)"
SHARDS=("$REPORT_DIR"/shard_*.json)
if [[ ! -f "${SHARDS[0]}" ]]; then
    echo "[build] 错误: 未生成编译报告" >&2
    for f in "$REPORT_DIR"/shard_*.log; do [[ -f "$f" ]] && { echo "--- $f ---"; tail -n 30 "$f"; }; done
    exit 1
fi
"$PYTHON_BIN" scripts/merge_reports.py "${SHARDS[@]}" --output "$REPORT_DIR/report.json" --label Build
MERGE_RC=$?
echo "[build] 总耗时: $((END_TS - START_TS))s  报告: $REPORT_DIR/report.json"
if [[ "$RC" -ne 0 || "$MERGE_RC" -ne 0 ]]; then
    echo "[build] 编译验证未通过" >&2
    exit 1
fi
echo "[build] 全部编译完成: build/tachyon_<op>/<backend>/{tachyon_<op>.cu,tachyon_<op>.so,kernel_meta.json}"
exit 0