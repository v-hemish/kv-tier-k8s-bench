#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
engine=sglang-hicache
concurrency=8
prefix=8192
out=
dry=0
usage() {
    echo "Usage: $0 [--engine sglang-hicache|vllm] [--concurrency N] [--prefix-tokens N] [--out PREFIX] [--dry-run]" >&2
    exit 2
}
while (($#)); do
    case "$1" in
        --dry-run) dry=1; shift; continue ;;
        --engine) engine=${2:-} ;;
        --concurrency) concurrency=${2:-} ;;
        --prefix-tokens) prefix=${2:-} ;;
        --out) out=${2:?Missing output prefix} ;;
        *) usage ;;
    esac
    (($# >= 2)) || usage
    shift 2
done
case "$engine" in
    sglang|sglang-hicache|sglang-hicache-1x) engine=sglang-hicache ;;
    vllm|vllm-1x) engine=vllm ;;
    *) usage ;;
esac
[[ $concurrency =~ ^[1-9][0-9]*$ && $prefix =~ ^[1-9][0-9]*$ ]] || usage
((concurrency <= 16 && prefix >= 9 && prefix <= 15360)) || usage
out=${out:-results/nsys/${engine}_c${concurrency}_p${prefix}}
out=$(realpath -m "$out")
cd "$root"
profile=(nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none
    --cuda-memory-usage=true --force-overwrite=true -o "$out"
    "$root/workloads/.venv/bin/python" scripts/nsys_capture.py "$engine" "$concurrency" "$prefix" "$out")
stats=(nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum --format csv "$out.nsys-rep")
api=(nsys stats --report cuda_api_sum --format csv "$out.nsys-rep")
extract=("$root/workloads/.venv/bin/python" scripts/nsys_capture.py summarize "$out")
if ! command -v nsys >/dev/null; then
    echo "nsys unavailable. Install Nsight Systems CLI in the engine environment." >&2
    ((dry)) || exit 127
else
    command -v nsys
fi
print_cmd() {
    local word
    for word in "$@"; do
        if [[ $word =~ ^[a-zA-Z0-9,=./_-]+$ ]]; then printf '%s ' "$word"; else printf '%q ' "$word"; fi
    done
}
if ((dry)); then
    print_cmd "${profile[@]}"; printf '\n'
    print_cmd "${stats[@]}"; printf '> %q\n' "${out}_mem_raw.csv"
    print_cmd "${api[@]}"; printf '> %q\n' "${out}_api_stats.csv"
    print_cmd "${extract[@]}"; printf '\n'
    exit 0
fi
mkdir -p "$(dirname "$out")"
[[ -x workloads/.venv/bin/python ]] || { echo 'Run uv --project workloads sync' >&2; exit 1; }
"${profile[@]}"
# Refresh the SQLite export on repeated captures under the same prefix.
if [[ -e "$out.sqlite" ]]; then
    nsys export --type sqlite --force-overwrite=true -o "$out.sqlite" "$out.nsys-rep"
fi
"${stats[@]}" > "${out}_mem_raw.csv"
"${api[@]}" > "${out}_api_stats.csv"
"${extract[@]}"
