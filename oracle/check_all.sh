#!/bin/bash
# Run every check. Optional argument: fuzz cases per group (default 300).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python; OUT=bench/tmp/audit; mkdir -p "$OUT"
blood check
blood lint
blood test
blood test --release --skip-tag prop
blood test --tag prop --seeds 0:128
"$PY" -W ignore oracle/diff_verify.py
blood build blearn.audit.root --emit cdylib --release -o "$OUT/native.so"
blood build blearn.audit.root --emit cdylib --target wasm32-unknown-unknown --opt 3 -o "$OUT/o3.wasm"
blood build blearn.audit.root --emit cdylib --target wasm32-unknown-unknown --opt z -o "$OUT/oz.wasm"
SEED=$(date +%s)   # new inputs every run; the seed is printed so a failure can be repeated
"$PY" -W ignore oracle/fuzz.py "$OUT" "${1:-300}" "$SEED"
"$PY" -W ignore oracle/edge.py "$OUT" "$SEED"
echo "ALL CHECKS PASSED (seed $SEED)"
