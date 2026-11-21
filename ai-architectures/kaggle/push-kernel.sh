#!/bin/bash
# Push a Kaggle kernel, with the dataset re-synced first.
#
# Why: the arch-lab dataset went stale in Nov 2026 (missing checkpoint.py,
# load74.py, load75.py, rev72.py) and any kernel using --resume would have
# failed on import. This wrapper makes a stale dataset impossible: every
# kernel push starts with kaggle/sync-dataset.sh --apply, then versions the
# dataset, then pushes the kernel.
#
# Usage:
#   push-kernel.sh <kernel-dir> [--dry-run] [--no-dataset]
#     <kernel-dir>  e.g. kaggle/kernel-comp68-d128
#     --dry-run     default: re-sync dry-run + print the kaggle commands
#     --push        actually version the dataset + push the kernel
#     --no-dataset  skip the dataset versioning (kernel-only change)
# The Kaggle CLI is ~/workspace/novel-ai-architecture/venv/bin/kaggle
# (auth in ~/.kaggle, chmod 600 — never in the repo).
set -e
LAB="$HOME/workspace/novel-ai-architecture"
KAGGLE="$LAB/venv/bin/kaggle"
KERNEL_DIR="${1:-}"
MODE="${2:---dry-run}"
NO_DATASET=0
[ "$3" = "--no-dataset" ] || [ "$2" = "--no-dataset" ] && NO_DATASET=1
if [ -z "$KERNEL_DIR" ] || [ ! -f "$KERNEL_DIR/kernel-metadata.json" ]; then
  echo "usage: $0 <kernel-dir> [--dry-run|--push] [--no-dataset]" >&2
  echo "  kernel dir must contain kernel-metadata.json" >&2
  exit 2
fi
if [ "$MODE" != "--dry-run" ] && [ "$MODE" != "--push" ]; then
  echo "usage: $0 <kernel-dir> [--dry-run|--push] [--no-dataset]" >&2
  exit 2
fi
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
TITLE="$(python3 -c "import json;print(json.load(open('$KERNEL_DIR/kernel-metadata.json'))['title'])" 2>/dev/null || echo "$KERNEL_DIR")"

# 1. Dataset re-sync first — always, even on --dry-run (dry-run shows diff).
echo "== 1. dataset re-sync =="
if [ "$MODE" = "--dry-run" ]; then
  bash "$LAB/kaggle/sync-dataset.sh" --dry-run
else
  bash "$LAB/kaggle/sync-dataset.sh" --apply
fi

# 2. Version the dataset (skip with --no-dataset).
#   -r zip is MANDATORY: the CLI's dir-mode defaults to `skip`, which
#   silently drops data/ and prototypes/ (failure #1, Nov 17; repeated
#   Nov 19 on the comp81 push — the version created without it held
#   only the 3 top-level files). Kaggle extracts the zips server-side.
if [ "$NO_DATASET" = 0 ]; then
  echo "== 2. dataset version =="
  if [ "$MODE" = "--dry-run" ]; then
    echo "[dry-run] $KAGGLE datasets version -p $LAB/kaggle/dataset -m \"sync before $TITLE push\" -r zip"
  else
    "$KAGGLE" datasets version -p "$LAB/kaggle/dataset" -m "sync before $TITLE push" -r zip
  fi
else
  echo "== 2. dataset version skipped (--no-dataset) =="
fi

# 3. Push the kernel.
echo "== 3. kernel push: $TITLE =="
if [ "$MODE" = "--dry-run" ]; then
  echo "[dry-run] $KAGGLE kernels push -p $KERNEL_DIR"
  echo "--- dry run done. Re-run with --push to version + push. ---"
else
  set +e
  "$KAGGLE" kernels push -p "$KERNEL_DIR" > /tmp/push-out-$$.txt 2>&1
  rc=$?
  set -e
  cat /tmp/push-out-$$.txt
  rm -f /tmp/push-out-$$.txt
  [ "$rc" -eq 0 ] || exit "$rc"
  # The CLI can exit 0 while the push was refused (seen Nov 21:
  # "Maximum batch GPU session count of 2 reached" printed, exit 0
  # — the queue then logged a false PUSHED and dropped the entry).
  # Verify the kernel actually exists before reporting success.
  slug="$(python3 -c "import json;print(json.load(open('$KERNEL_DIR/kernel-metadata.json'))['id'])" 2>/dev/null || echo "")"
  if [ -n "$slug" ]; then
    case "$slug" in */*) ;; *) slug="charlesblob/$slug" ;; esac
    st="$("$KAGGLE" kernels status "$slug" 2>&1 || true)"
    case "$st" in *QUEUED*|*RUNNING*|*COMPLETE*) ;;
      *)
        echo "ERROR: push exited 0 but kernel $slug is not on Kaggle: $st" >&2
        exit 1
        ;;
    esac
  fi
fi
