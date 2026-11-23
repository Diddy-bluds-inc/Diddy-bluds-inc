#!/bin/bash
# Queue a gated Kaggle kernel push for the self-loop tick to process.
#
# Why this exists: watch-97 (scripts/wait-push-97.sh) was a long-lived
# background process launched from an agent session — it died silently
# Nov 20 when its session ended, before its gate cleared, so candidate
# 97 was never pushed and nobody noticed until Thomas asked. A queue
# file is durable: it survives agent sessions, and the self-loop cron
# (every 30 min, supervised by the scheduler) processes it. No more
# unsupervised watcher processes.
#
# Queue file: logs/pending-pushes.txt, one entry per line:
#   <kernel-dir> <TAB> <gate-file-1,gate-file-2,...> <TAB> <queued-epoch> <TAB> <eta-seconds>
# Gate files are paths relative to the workspace (usually results/*.json).
# Empty gate list ("-") means push as soon as no kernel is running.
# eta-seconds is the projected Kaggle runtime (default 42000 = the 12h
# cap); the processor checks it against the live quota with a 2h reserve.
# The push fires when ALL gate files exist, or when the entry is older
# than TIMEOUT_S (10800s, same safety net as watch-97: never block
# forever on a dead queue).
#
# Usage: queue-push.sh <kernel-dir> [--eta-seconds N] [gate-file ...]
#   --eta-seconds N  projected Kaggle seconds for this kernel (from
#   kernel_time_guard.py). The queue processor checks it against the
#   live quota with a 2h reserve. Default 42000 (the 12h cap).
set -u
LAB="${QUEUE_LAB:-$HOME/workspace/novel-ai-architecture}"
QUEUE="$LAB/logs/pending-pushes.txt"
ETA=42000
_args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --eta-seconds) ETA="$2"; shift 2 ;;
    *) _args+=("$1"); shift ;;
  esac
done
set -- "${_args[@]}"
KERNEL_DIR="${1:-}"
[ -n "$KERNEL_DIR" ] && [ -f "$LAB/$KERNEL_DIR/kernel-metadata.json" ] || {
  echo "usage: $0 <kernel-dir> [gate-file ...]  (kernel dir must hold kernel-metadata.json)" >&2
  exit 2
}
shift
GATES="-"
[ $# -gt 0 ] && GATES="$(IFS=,; echo "$*")"
mkdir -p "$LAB/logs"
# Dedupe: one entry per kernel dir.
if [ -f "$QUEUE" ] && grep -q "^${KERNEL_DIR}	" "$QUEUE" 2>/dev/null; then
  echo "already queued: $KERNEL_DIR"
  exit 0
fi
printf '%s\t%s\t%s\t%s\n' "$KERNEL_DIR" "$GATES" "$(date +%s)" "$ETA" >> "$QUEUE"
echo "queued: $KERNEL_DIR (gates: $GATES, eta: ${ETA}s)"
