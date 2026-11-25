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

DATASET_SLUG="$(python3 -c "import json;print(json.load(open('$LAB/kaggle/dataset/dataset-metadata.json'))['id'])" 2>/dev/null || echo "charlesblob/arch-lab")"

# Wait until the dataset's latest version reports ready (a version
# created just before queueing can still be processing — a kernel
# pushed now mounts the OLD version and crashes on a missing flag,
# DeltaNet, Nov 22 2026). Returns 0 when ready, 1 on error/timeout.
wait_dataset_ready() {
  local timeout_s="${1:-300}"
  local deadline=$(( $(date +%s) + timeout_s ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    local st
    st="$("$LAB/venv/bin/kaggle" datasets status "$DATASET_SLUG" 2>/dev/null | tr -d '[:space:]' || echo "?")"
    case "$st" in
      ready) return 0 ;;
      error*|failed*) log "dataset status: $st"; return 1 ;;
    esac
    sleep 15
  done
  return 1
}

# Quota guard (pipeline, Nov 22 2026): refuse a push the remaining
# GPU quota cannot afford, keeping a 2-hour reserve. Reads the live
# `kaggle quota` (authoritative — no local ledger to drift). On a
# failed quota read, refuse rather than push blind. Returns 0 when
# the push fits, 1 when it must wait.
quota_ok() {
  local need_s="${1:-42000}"
  local remaining_h
  remaining_h="$("$LAB/venv/bin/kaggle" quota 2>/dev/null | awk '$1 == "GPU" {gsub(/h/, "", $3); print $3}')"
  if [ -z "$remaining_h" ]; then
    log "QUOTA: could not read live quota — refusing to push blind"
    return 1
  fi
  if python3 -c "import sys; sys.exit(0 if float('$remaining_h') * 3600 - 7200 >= $need_s else 1)" 2>/dev/null; then
    return 0
  fi
  log "QUOTA: needs ${need_s}s, only ${remaining_h}h left (2h reserve) — holding"
  return 1
}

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
while IFS="$(printf '\t')" read -r kdir gates queued eta || [ -n "$kdir" ]; do
  [ -n "${kdir:-}" ] || continue
  # eta = projected Kaggle seconds for this kernel (4th field, from
  # queue-push.sh --eta-seconds). Absent = 42000, the 12h cap —
  # conservative, and it forces leg agents to supply a real estimate.
  eta="${eta:-42000}"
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
    printf '%s\t%s\t%s\t%s\n' "$kdir" "$gates" "$queued" "$eta" >> "$TMP"
    continue
  fi
  [ "$gate_ok" = 1 ] || log "TIMEOUT (${TIMEOUT_S}s): $kdir gates unmet — pushing anyway"
  if kaggle_busy; then
    log "WAIT: $kdir — a kernel is still RUNNING"
    printf '%s\t%s\t%s\t%s\n' "$kdir" "$gates" "$queued" "$eta" >> "$TMP"
    continue
  fi
  if ! wait_dataset_ready 300; then
    log "WAIT: $kdir — dataset not ready yet, keeping entry"
    printf '%s\t%s\t%s\t%s\n' "$kdir" "$gates" "$queued" "$eta" >> "$TMP"
    continue
  fi
  if ! quota_ok "$eta"; then
    printf '%s\t%s\t%s\t%s\n' "$kdir" "$gates" "$queued" "$eta" >> "$TMP"
    continue
  fi
  if [ "$DRY_RUN" = 1 ]; then
    log "DRY-RUN: would push $kdir"
    printf '%s\t%s\t%s\t%s\n' "$kdir" "$gates" "$queued" "$eta" >> "$TMP"
    continue
  fi
  log "pushing $kdir"
  # NOTE (Nov 24 2026): do NOT pass --no-dataset here. The queue
  # processor used to, and the MoE d=512 scale leg died 13s in with
  # `TypeError: run_charlm85() got an unexpected keyword argument
  # 'moe'` — the kernel mounted the old dataset version, which
  # predated the MoE wiring, because no new version was ever created.
  # push-kernel.sh versions the dataset on every push by design; the
  # processor must not defeat that. A duplicate version costs minutes;
  # a stale dataset costs the whole run.
  if bash "$LAB/kaggle/push-kernel.sh" "$LAB/$kdir" --push >> "$PUSH_LOG" 2>&1; then
    slug="$(python3 -c "import json;print(json.load(open('$LAB/$kdir/kernel-metadata.json'))['id'])" 2>/dev/null || echo "arch-${kdir##*/kernel-}")"
    case "$slug" in */*) ;; *) slug="charlesblob/$slug" ;; esac
    echo "$slug" >> "$ACTIVE"
    log "PUSHED $kdir as $slug"
  else
    log "PUSH FAILED: $kdir — keeping entry, next tick retries"
    printf '%s\t%s\t%s\t%s\n' "$kdir" "$gates" "$queued" "$eta" >> "$TMP"
  fi
done < "$QUEUE"
mv "$TMP" "$QUEUE"
