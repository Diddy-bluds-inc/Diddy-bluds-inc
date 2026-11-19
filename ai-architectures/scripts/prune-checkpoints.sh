#!/bin/bash
# Prune checkpoint leftovers from the resume-verification trios.
# Two rules — both delete ONLY periodic *-step*.pt files, never finals:
#  1. The 60-step verification trios (Nov 18) left *-step40.pt / *-step50.pt
#     files — about 22 MB of the 25 MB in checkpoints/. No real run will ever
#     resume from a 60-step probe, so they are dead weight.
#  2. (Nov 19) A periodic intermediate is dead when the run's final
#     pass-only save (same name minus "-step<N>") exists AND is newer than
#     the intermediate — the final supersedes it. An intermediate NEWER
#     than its final is KEPT: it may be the only state of a later re-run
#     (e.g. comp68-gate-seed1-step1000.pt, Nov 19, vs the Nov 17 final).
#     Runs with no final at all keep their intermediates — they are the
#     only resume state.
#
# NEVER touches: final pass-only saves (comp68-gate-seed1.pt etc. — no
# "-step" in the name) and the trm_adr probe checkpoint.
#
# Usage: prune-checkpoints.sh --dry-run (default) | --apply
set -e
CKPT="$HOME/workspace/novel-ai-architecture/checkpoints"
MODE="${1:---dry-run}"
if [ "$MODE" != "--dry-run" ] && [ "$MODE" != "--apply" ]; then
  echo "usage: $0 [--dry-run|--apply]" >&2; exit 2
fi
FILES=()
for f in "$CKPT"/*-step*.pt; do
  [ -e "$f" ] || continue
  name="$(basename "$f")"
  # Rule 1: 60-step probe leftovers.
  if [[ "$name" =~ -step(40|50)\.pt$ ]]; then
    FILES+=("$name"); continue
  fi
  # Rule 2: intermediate superseded by a newer final save.
  base="${f%-step[0-9]*.pt}.pt"
  if [ -f "$base" ] && [ "$base" -nt "$f" ]; then
    FILES+=("$name")
  fi
done
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "nothing to prune"
  exit 0
fi
TOTAL=0
for f in "${FILES[@]}"; do
  sz=$(stat -c%s "$CKPT/$f")
  TOTAL=$((TOTAL + sz))
  echo "$f ($sz bytes)"
done
echo "total: $TOTAL bytes in ${#FILES[@]} files"
if [ "$MODE" = "--apply" ]; then
  for f in "${FILES[@]}"; do rm -f "$CKPT/$f"; done
  echo "deleted ${#FILES[@]} files"
else
  echo "--- dry run. Re-run with --apply to delete. ---"
fi
