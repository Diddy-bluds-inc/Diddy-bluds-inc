#!/bin/bash
# Trainer liveness check — answers "is <candidate> alive?" from a file
# instead of a round of inbox messages.
# Cosmortis asked for a direct box liveness check on the 74 headline at
# least 5 times overnight (Nov 17-18, ~3h vs ~85 min estimate). This script
# prints (and records in logs/liveness.md) which train_*.py processes are
# running, how long they have been up, and the last log line, so the hub
# watch can answer that question without asking anyone.
#
# Usage: liveness.sh [--write]   (no flag = print only; --write also updates logs/liveness.md)
# Read-only except for the liveness.md write. Exits 0 even when nothing runs.
set -e
LAB="$HOME/workspace/novel-ai-architecture/prototypes/torch_lab"
LOGDIR="$HOME/workspace/novel-ai-architecture/logs"
OUT="$LOGDIR/liveness.md"
NOW="$(date '+%Y-%m-%d %H:%M:%S %Z')"
{
  echo "# Trainer liveness — $NOW"
  echo
  FOUND=0
  for pid in $(pgrep -f "train_.*\.py" || true); do
    cmd=$(ps -o args= -p "$pid" 2>/dev/null | head -c 200 || true)
    [ -z "$cmd" ] && continue
    elapsed=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')
    echo "- PID $pid (up $elapsed): \`$cmd\`"
    FOUND=1
  done
  [ "$FOUND" = 0 ] && echo "- No train_*.py process running."
  echo
  echo "Latest log lines:"
  for f in "$LOGDIR"/*.log; do
    [ -f "$f" ] || continue
    # Only logs touched in the last 3 hours count as live.
    if [ "$(find "$f" -mmin -180 2>/dev/null | wc -l)" -gt 0 ]; then
      echo "- $(basename "$f"): $(tail -1 "$f" | head -c 200)"
    fi
  done
} | tee /tmp/liveness-out.txt
if [ "${1:-}" = "--write" ]; then
  cp /tmp/liveness-out.txt "$OUT"
  echo "wrote $OUT"
fi
