#!/bin/bash
# Process the gated kernel-push queue (logs/pending-pushes.txt).
# Called by the self-loop tick (scripts/self-loop.sh, step 3b) — never
# run as a long-lived background process; the queue file is the durable
# state, the cron is the supervisor. See scripts/queue-push.sh.
#
# Per entry (<kernel-dir> TAB <gate-files,comma-sep or -> TAB <queued-epoch>):
#   - skip while any kernel in logs/kaggle-active.txt reports RUNNING
#     (never push while a kernel is running — Kaggle GPU quota is shared)
#   - push when ALL gate files exist, or the entry is older than
#     TIMEOUT_S (10800s: same safety net as the old watch-97 — a dead
#     queue must not block a push forever)
#   - on push success: record the slug in logs/kaggle-active.txt (so the
#     self-loop watches it) and drop the entry; on failure: keep the
#     entry and log why — the next tick retries.
# --dry-run prints what would happen without pushing anything.
set -u
LAB="${QUEUE_LAB:-$HOME/workspace/novel-ai-architecture}"
QUEUE="$LAB/logs/pending-pushes.txt"
ACTIVE="$LAB/logs/kaggle-active.txt"
PUSH_LOG="$LAB/logs/pending-pushes.log"
TIMEOUT_S=10800
DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
mkdir -p "$LAB/logs"

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$PUSH_LOG"; }

kaggle_busy() {
  [ -s "$ACTIVE" ] || return 1
  while read -r slug; do
    [ -n "$slug" ] || continue
    # Strip a trailing " # comment" (Nov 21: probe A's line carried
    # one, so this check silently said "not busy" while probe A ran
    # and the queue would have pushed on top of it).
    slug="${slug%% *}"
    [ -n "$slug" ] || continue
    case "$slug" in */*) ;; *) slug="charlesblob/$slug" ;; esac
    local st
    st=$("$LAB/venv/bin/kaggle" kernels status "$slug" 2>/dev/null || echo "?")
    case "$st" in *RUNNING*) return 0 ;; esac
  done < "$ACTIVE"
  return 1
}

[ -f "$QUEUE" ] || exit 0
[ -s "$QUEUE" ] || exit 0
NOW=$(date +%s)
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT
while IFS="$(printf '\t')" read -r kdir gates queued || [ -n "$kdir" ]; do
  [ -n "${kdir:-}" ] || continue
  # Gate check: all listed files exist (or no gates).
  gate_ok=1
  if [ "$gates" != "-" ]; then
    old_ifs="$IFS"; IFS=','
    for g in $gates; do
      [ -f "$LAB/$g" ] || gate_ok=0
    done
    IFS="$old_ifs"
  fi
  age=$((NOW - ${queued:-$NOW}))
  if [ "$gate_ok" = 0 ] && [ "$age" -lt "$TIMEOUT_S" ]; then
    log "WAIT: $kdir gates not met (age ${age}s)"
    printf '%s\t%s\t%s\n' "$kdir" "$gates" "$queued" >> "$TMP"
    continue
  fi
  [ "$gate_ok" = 1 ] || log "TIMEOUT (${TIMEOUT_S}s): $kdir gates unmet — pushing anyway"
  if kaggle_busy; then
    log "WAIT: $kdir — a kernel is still RUNNING"
    printf '%s\t%s\t%s\n' "$kdir" "$gates" "$queued" >> "$TMP"
    continue
  fi
  if [ "$DRY_RUN" = 1 ]; then
    log "DRY-RUN: would push $kdir"
    printf '%s\t%s\t%s\n' "$kdir" "$gates" "$queued" >> "$TMP"
    continue
  fi
  log "pushing $kdir"
  if bash "$LAB/kaggle/push-kernel.sh" "$LAB/$kdir" --push --no-dataset >> "$PUSH_LOG" 2>&1; then
    slug="$(python3 -c "import json;print(json.load(open('$LAB/$kdir/kernel-metadata.json'))['id'])" 2>/dev/null || echo "arch-${kdir##*/kernel-}")"
    case "$slug" in */*) ;; *) slug="charlesblob/$slug" ;; esac
    echo "$slug" >> "$ACTIVE"
    log "PUSHED $kdir as $slug"
  else
    log "PUSH FAILED: $kdir — keeping entry, next tick retries"
    printf '%s\t%s\t%s\n' "$kdir" "$gates" "$queued" >> "$TMP"
  fi
done < "$QUEUE"
mv "$TMP" "$QUEUE"
