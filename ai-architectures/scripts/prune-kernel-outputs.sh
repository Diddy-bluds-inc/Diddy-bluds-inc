#!/bin/bash
# Prune duplicate dataset copies out of pulled Kaggle kernel outputs.
#
# Why: `kaggle kernels output` downloads the kernel's whole output dir,
# and every kernel output carries lab/data/ — a verbatim copy of the
# versioned dataset (WT-103 train.txt alone is 541MB). Nine pulled
# outputs held ~4.8GB of it (verified: output train.txt md5-identical
# to kaggle/dataset/data/.../train.txt). The evidence that matters from
# an output is the kernel .log and lab/results/*.json — both are kept.
# The dataset itself lives in kaggle/dataset/data/ and is re-synced by
# kaggle/sync-dataset.sh, so deleting the copy loses nothing.
#
# Rules (all must hold before a data/ dir is deleted):
#   1. The kernel slug is NOT in logs/kaggle-active.txt (a live kernel's
#      output may still be pulled / filed — never touch it).
#   2. The output dir is at least 1 hour old (the pull has finished).
#   3. If a train.txt exists under lab/data, its md5 matches the dataset
#      copy — a mismatch means the output is NOT a plain dataset copy,
#      so it is left alone and warned about.
# Never deletes: the kernel .log, lab/results/*.json, lab/prototypes/,
# lab/*.py, or anything outside lab/data/.
#
# Usage: prune-kernel-outputs.sh --dry-run (default) | --apply
set -u
LAB="${PRUNE_LAB:-$HOME/workspace/novel-ai-architecture}"
KAGGLE_DIR="$LAB/kaggle"
DATASET_DATA="$LAB/kaggle/dataset/data"
ACTIVE="$LAB/logs/kaggle-active.txt"
MODE="${1:---dry-run}"
if [ "$MODE" != "--dry-run" ] && [ "$MODE" != "--apply" ]; then
  echo "usage: $0 [--dry-run|--apply]" >&2; exit 2
fi

# Is this kernel dir's slug still active? Kernel dir names carry the slug
# minus the owner prefix, e.g. kernel-comp85-wt2-d1536-long.
slug_active() {
  local dir="$1"
  [ -s "$ACTIVE" ] || return 1
  local base="${dir##*/kernel-}"
  # Anchor at end-of-line or whitespace: "comp85-wt2-d1536" must not
  # match the active slug "arch-comp85-wt2-d1536-long" (94's output is
  # prunable while 97 runs) — but a trailing " # comment" on the
  # active line (Nov 21: probe A) must still match, or a live
  # kernel's output looks prunable.
  grep -qE "arch-${base}([[:space:]]|$)" "$ACTIVE" 2>/dev/null
}

verify_copy() {
  # verify_copy <data-dir>: every train.txt under it must md5-match the
  # dataset copy. Returns 0 if all match (or no train.txt present).
  local d="$1" f rel
  while IFS= read -r -d '' f; do
    rel="${f#$d/}"
    [ -f "$DATASET_DATA/$rel" ] || { echo "  WARN: $f has no dataset counterpart — skipping"; return 1; }
    [ "$(md5sum "$f" | awk '{print $1}')" = "$(md5sum "$DATASET_DATA/$rel" | awk '{print $1}')" ] || { echo "  WARN: $f md5 differs from dataset — skipping"; return 1; }
  done < <(find "$d" -name 'train.txt' -print0 2>/dev/null)
  return 0
}

TOTAL=0; COUNT=0
for out in "$KAGGLE_DIR"/kernel-*/output "$KAGGLE_DIR"/kernel-*/output-v*; do
  [ -d "$out/lab/data" ] || continue
  kdir="${out%/output*}"
  if slug_active "$kdir"; then
    echo "SKIP (kernel active): $out"
    continue
  fi
  # 1h old: the pull is done (find -mmin +60 on the dir itself).
  if [ -z "$(find "$out" -maxdepth 0 -mmin +60 2>/dev/null)" ]; then
    echo "SKIP (output <1h old): $out"
    continue
  fi
  sz=$(du -sb "$out/lab/data" | cut -f1)
  if [ "$MODE" = "--apply" ]; then
    if verify_copy "$out/lab/data"; then
      rm -rf "$out/lab/data"
      echo "deleted $out/lab/data ($sz bytes)"
      TOTAL=$((TOTAL + sz)); COUNT=$((COUNT + 1))
    fi
  else
    echo "$out/lab/data ($sz bytes)"
    TOTAL=$((TOTAL + sz)); COUNT=$((COUNT + 1))
  fi
done
echo "total: $TOTAL bytes in $COUNT dirs"
if [ "$MODE" = "--dry-run" ]; then
  echo "--- dry run. Re-run with --apply to delete. ---"
else
  echo "deleted $COUNT dirs"
fi
