#!/bin/bash
# Prune checkpoint leftovers from the resume-verification trios.
# The 60-step verification trios (Nov 18) left *-step40.pt / *-step50.pt
# files — about 22 MB of the 25 MB in checkpoints/. No real run will ever
# resume from a 60-step probe, so they are dead weight.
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
# shellcheck disable=SC2207
FILES=($(ls "$CKPT"/ 2>/dev/null | grep -E '\-step(40|50)\.pt$' || true))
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
