#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release --bins
clang -O3 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
if [[ ! -s target/a9a ]]; then
    curl --retry 3 -fsSL https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a -o target/a9a.part
    mv target/a9a.part target/a9a
fi
python3 benchmarks/check.py
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )); then
    echo 'Hosted workflows are prohibited' >&2
    exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    tracked=$(git ls-files)
    if grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|\.github/workflows/.*\.ya?ml)$' <<< "$tracked"; then
        echo 'Forbidden tracked file' >&2
        exit 1
    fi
fi
echo 'All local gates passed'
