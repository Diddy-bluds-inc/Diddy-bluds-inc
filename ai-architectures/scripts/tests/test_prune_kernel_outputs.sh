#!/bin/bash
# Tests for scripts/prune-kernel-outputs.sh.
# Run: bash scripts/tests/test_prune_kernel_outputs.sh
# Fixture in /tmp — no live kernel outputs are touched.
set -u
LAB="$HOME/workspace/novel-ai-architecture"
FIX="/tmp/prune-kout-test-fixture"
PASS=0; FAIL=0
ok()   { PASS=$((PASS+1)); echo "PASS  $1"; }
bad()  { FAIL=$((FAIL+1)); echo "FAIL  $1"; }

rm -rf "$FIX"
mkdir -p "$FIX/logs" "$FIX/kaggle/dataset/data/wikitext2-raw-v1"
cp "$LAB/scripts/prune-kernel-outputs.sh" "$FIX/"
export PRUNE_LAB="$FIX"
P="$FIX/prune-kernel-outputs.sh"
bash -n "$P" || { echo "FAIL  syntax"; exit 1; }

# Dataset copy (the reference).
echo "dataset-train-bytes" > "$FIX/kaggle/dataset/data/wikitext2-raw-v1/train.txt"

mkout() { # mkout <name> <train-content> <age>
  local d="$FIX/kaggle/kernel-$1/output/lab"
  mkdir -p "$d/data/wikitext2-raw-v1" "$d/results"
  echo "$2" > "$d/data/wikitext2-raw-v1/train.txt"
  echo '{"model": "x"}' > "$d/results/torch-test.json"
  echo "kernel log" > "$FIX/kaggle/kernel-$1/output/kernel.log"
  touch -d "$3" "$FIX/kaggle/kernel-$1/output"
}
mkout foo "dataset-train-bytes" "2 days ago"   # prunable: identical copy, old
mkout bar "DIFFERENT-bytes" "2 days ago"       # kept: md5 mismatch
mkout baz "dataset-train-bytes" "2 days ago"   # kept: kernel active
mkout qux "dataset-train-bytes" "10 minutes ago" # kept: output too fresh
echo "charlesblob/arch-baz" > "$FIX/logs/kaggle-active.txt"

# 1. dry-run lists only foo.
out="$("$P" --dry-run 2>&1)"
echo "$out" | grep -q "kernel-foo/output/lab/data" \
  && echo "$out" | grep -q "SKIP (kernel active)" \
  && echo "$out" | grep -q "SKIP (output <1h old)" \
  && [ -d "$FIX/kaggle/kernel-foo/output/lab/data" ] \
  && ok "dry-run lists only the prunable dir, deletes nothing" \
  || bad "dry-run lists only the prunable dir, deletes nothing"

# 2. --apply deletes foo's data only; log + result JSON survive.
"$P" --apply >/dev/null 2>&1
[ ! -d "$FIX/kaggle/kernel-foo/output/lab/data" ] \
  && [ -f "$FIX/kaggle/kernel-foo/output/kernel.log" ] \
  && [ -f "$FIX/kaggle/kernel-foo/output/lab/results/torch-test.json" ] \
  && ok "apply deletes data dir, keeps log + result JSON" \
  || bad "apply deletes data dir, keeps log + result JSON"

# 3. bar (md5 mismatch) untouched.
[ -f "$FIX/kaggle/kernel-bar/output/lab/data/wikitext2-raw-v1/train.txt" ] \
  && ok "md5-mismatch output kept" || bad "md5-mismatch output kept"
# 4. baz (active kernel) untouched.
[ -f "$FIX/kaggle/kernel-baz/output/lab/data/wikitext2-raw-v1/train.txt" ] \
  && ok "active kernel output kept" || bad "active kernel output kept"
# 5. qux (fresh output) untouched.
[ -f "$FIX/kaggle/kernel-qux/output/lab/data/wikitext2-raw-v1/train.txt" ] \
  && ok "fresh output kept" || bad "fresh output kept"
# 6. second apply is a no-op.
out="$("$P" --apply 2>&1)"
echo "$out" | grep -q "total: 0 bytes in 0 dirs" \
  && ok "second apply is a no-op" || bad "second apply is a no-op"

echo "== test_prune_kernel_outputs: $PASS passed, $FAIL failed =="
[ "$FAIL" = 0 ]
