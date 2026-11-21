#!/bin/bash
# self-loop.sh — Cosmo's own automation loop for the architecture run.
# One cheap pass, no big file reads. Called by the self-loop cron.
# Usage: self-loop.sh tick
set -u
LAB="$HOME/workspace/novel-ai-architecture"
LOG="$LAB/logs/self-loop.md"
STATUS_CACHE="$LAB/results/status-cache.md"
mkdir -p "$LAB/logs"
now="$(date '+%Y-%m-%d %H:%M')"

# 1. Trainer alive? (recorded in logs/last-trainer.cmd: workdir<TAB>logfile<TAB>command)
TRAINER="none"
if [ -f "$LAB/logs/last-trainer.cmd" ]; then
  LOGFILE="$(cut -f2 "$LAB/logs/last-trainer.cmd")"
  if [ -n "${LOGFILE:-}" ] && [ -f "$LOGFILE" ]; then
    # live if the log was touched in the last 15 min AND a python trainer is running
    if [ $(( $(date +%s) - $(stat -c %Y "$LOGFILE") )) -lt 900 ] && pgrep -f "train_comp" >/dev/null; then
      # Tail only: a full-log grep on a multi-MB log every 30 min is
      # wasted work — the latest step is always near the end.
      STEP="$(tail -c 200000 "$LOGFILE" | grep -o 'step [0-9]*' | tail -1)"
      TRAINER="running ($STEP)"
    else
      TRAINER="STALLED log=$LOGFILE"
    fi
  fi
fi

# 2. If stalled, restart from last-trainer.cmd (checkpoint resume baked in).
#    BUT: a finished run looks stalled too (no process, stale log) — and a
#    restart TRUNCATES the log, erasing the result line. So check whether
#    the run finished first (log-tail result JSON, then the comp85-joint
#    result-file fallback) — never restart a finished run.
ACTION="ok"
if [[ "$TRAINER" == STALLED* ]]; then
  CMD="$(cut -f3- "$LAB/logs/last-trainer.cmd")"
  D="$(echo "$CMD" | grep -o '\-\-d [0-9]*' | awk '{print $2}')"
  SEED="$(echo "$CMD" | grep -o '\-\-seed [0-9]*' | awk '{print $2}')"
  STEPS="$(echo "$CMD" | grep -o '\-\-steps [0-9]*' | awk '{print $2}')"
  # Finished? Primary check is family-agnostic: the trainer prints its
  # result JSON as the log's last line when it finishes (same check the
  # watchdog uses). The comp85-joint result-file glob below is the
  # fallback — it only ever matched one family, so a finished run from
  # any other family looked "stalled" and got relaunched, truncating
  # its log. Either check saying yes means DONE.
  DONE=""
  if tail -5 "$LOGFILE" 2>/dev/null | grep -q '^ *{.*"model"'; then
    DONE="yes"
  else
  DONE="$(python3 - "$D" "$SEED" "$STEPS" <<'PYEOF'
import json, glob, sys
d, seed, steps = sys.argv[1], sys.argv[2], sys.argv[3]
for f in glob.glob("/home/hatch/workspace/novel-ai-architecture/results/torch-comp85-joint*.json"):
    try: r = json.load(open(f))
    except Exception: continue
    if str(r.get("d", 64)) == str(d or 64) and str(r.get("seed", 0)) == str(seed or 0) and str(r.get("steps")) == str(steps):
        print("yes"); break
PYEOF
)"
  fi
  if [ "$DONE" = "yes" ]; then
    ACTION="finished, not stalled — no restart"
  else
  WORKDIR="$(cut -f1 "$LAB/logs/last-trainer.cmd")"
  LOGFILE="$(cut -f2 "$LAB/logs/last-trainer.cmd")"
  if ! pgrep -f "train_comp" >/dev/null && [ -n "${CMD:-}" ]; then
    # setsid fully detaches the trainer: without it bash waits on the
    # backgrounded child at script exit (do_wait) and the tick hangs.
    (cd "$WORKDIR" && setsid nohup $CMD > "$LOGFILE" 2>&1 < /dev/null &)
    sleep 10
    if pgrep -f "train_comp" >/dev/null; then ACTION="restarted trainer"; else ACTION="RESTART-FAILED"; fi
  else
    ACTION="trainer already running elsewhere"
  fi
  fi
fi

# 3. Active Kaggle kernel(s)? (one slug per line in logs/kaggle-active.txt)
#    Loops over ALL lines, not just the first — a stale second line used
#    to be invisible to the tick while still blocking gated pushes.
KERNEL="none"
if [ -f "$LAB/logs/kaggle-active.txt" ]; then
  while read -r SLUG; do
    [ -n "${SLUG:-}" ] || continue
    KSTATUS="$("$LAB/venv/bin/kaggle" kernels status "$SLUG" 2>/dev/null | grep -o 'RUNNING\|COMPLETE\|ERROR' | head -1)"
    KERNEL="$SLUG ${KSTATUS:-unknown}"
    if [ "$KSTATUS" = "COMPLETE" ]; then
      KEY="$(echo "$SLUG" | cut -d/ -f2 | sed 's/^arch-//')"
      KDIR="$(ls -d "$LAB"/kaggle/kernel-* 2>/dev/null | grep -i "$KEY" | head -1)"
      if [ -n "${KDIR:-}" ]; then
        # Selective pull (Nov 20): only the kernel .log + lab/results/*.json.
        # The CLI lists the session output via the API and downloads just
        # the files matching --file-pattern — 10KB / ~3s instead of the
        # full 534MB / ~273s output zip (measured on 94, Nov 20).
        # --page-size 200 (max) keeps the listing to one page.
        if "$LAB/venv/bin/kaggle" kernels output "$SLUG" -p "$KDIR/output" \
            --file-pattern 'results/.*\.json$' --page-size 200 >/dev/null 2>&1; then
          # File any new result JSONs into results/ (never overwrite a
          # filed copy — the filed copy is the record).
          for jf in "$KDIR/output/lab/results/"*.json; do
            [ -f "$jf" ] || continue
            [ -f "$LAB/results/$(basename "$jf")" ] || cp "$jf" "$LAB/results/"
          done
          sed -i '/^'"$(echo "$SLUG" | sed 's/\//\\\//g')"'$/d' "$LAB/logs/kaggle-active.txt"
          KERNEL="$SLUG COMPLETE output-pulled"
        else
          # Pull failed: leave the slug in place so the next tick retries
          # instead of silently dropping the kernel (the old code cleared
          # it regardless of the pull's exit code).
          KERNEL="$SLUG COMPLETE pull-FAILED (retry next tick)"
        fi
      fi
    fi
  done < "$LAB/logs/kaggle-active.txt"
fi

# 3b. Gated kernel pushes (logs/pending-pushes.txt, see queue-push.sh).
#     Replaces the old watch-97 background watcher, which died silently
#     Nov 20 when its agent session ended. The queue file is durable;
#     this tick (supervised by the scheduler cron) is the supervisor.
#     No-ops when the queue is empty; never pushes while a kernel runs.
bash "$LAB/scripts/process-pending-pushes.sh" >/dev/null 2>&1 || true

# 4. One-line log only. Never read notes.md / final-report.md here — status cache only.
# Keep the log bounded (track2, Nov 20): one line per tick, 48/day — an
# unbounded append would be ~4KB/day forever, and any future full read
# would cost more every day. Newest 60 lines (~8KB) is plenty; older
# history lives in the tick's own run records, not here.
echo "$now | trainer: $TRAINER | kernel: $KERNEL | action: $ACTION" >> "$LOG"
tail -n 60 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
echo "$now | trainer: $TRAINER | kernel: $KERNEL | action: $ACTION"
