#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
export CFLAGS="-O3 -mcpu=native"
if [[ $(uname -m) != arm64 && $(uname -m) != aarch64 ]]; then
    export CFLAGS="-O3 -march=native"
fi
python_bin="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release --bins
clang $CFLAGS -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
"$python_bin" benchmarks/check.py
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )); then
    echo 'Hosted workflows are prohibited' >&2
    exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    tracked=$(git ls-files)
    if grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|.*\.(log|dta)|target/.*|__pycache__/.*|\.github/workflows/.*\.ya?ml)$' <<< "$tracked"; then
        echo 'Forbidden tracked file' >&2
        exit 1
    fi
fi
if [[ ${1:-} == --record ]]; then
    cp target/results.json benchmarks/results.json
    "$python_bin" benchmarks/report.py
fi
echo 'All local gates passed'
