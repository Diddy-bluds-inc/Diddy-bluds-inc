#!/bin/bash
# Tests for scripts/queue-push.sh + scripts/process-pending-pushes.sh.
# Run: bash scripts/tests/test_pending_push.sh
# Fixture in /tmp, stubbed kaggle CLI + push-kernel.sh — no network,
# no real pushes, never touches the live workspace.
set -u
LAB="$HOME/workspace/novel-ai-architecture"
FIX="/tmp/pending-push-test-fixture"
PASS=0; FAIL=0
ok()   { PASS=$((PASS+1)); echo "PASS  $1"; }
bad()  { FAIL=$((FAIL+1)); echo "FAIL  $1"; }

rm -rf "$FIX"
mkdir -p "$FIX/logs" "$FIX/kaggle" "$FIX/venv/bin" "$FIX/scripts" \
         "$FIX/kaggle/kernel-test-foo" "$FIX/results"
cp "$LAB/scripts/queue-push.sh" "$LAB/scripts/process-pending-pushes.sh" "$FIX/scripts/"
export QUEUE_LAB="$FIX"

# Fake kernel dir with metadata (id already carries the owner prefix).
cat > "$FIX/kaggle/kernel-test-foo/kernel-metadata.json" <<'EOF'
{"id": "charlesblob/arch-test-foo", "title": "arch-test-foo"}
EOF
echo "gate" > "$FIX/results/gate.json"
# Stub kaggle: kernels status from $STUB_STATUS; datasets status from
# $STUB_DATASET_STATUS (default ready); quota with remaining hours from
# $STUB_QUOTA_REMAINING_H (default 28h). The processor's dataset-READY
# wait + quota guard (pipeline, Nov 22 2026) talk to these, so the stub
# must answer them — the old catch-all stub made every pushable entry
# burn the 5-minute dataset wait and then refuse on unreadable quota.
# NOTE: match on $1 alone — "$1 $2" leaves a trailing space when $2
# is empty ("quota " never matches the "quota" pattern), which made
# the quota stub silently unreachable.
cat > "$FIX/venv/bin/kaggle" <<'EOF'
#!/bin/bash
case "$1" in
  datasets) echo "${STUB_DATASET_STATUS:-ready}" ;;
  quota)
    echo "resource  used    remaining  total   refreshAt"
    echo "GPU       1.00h   ${STUB_QUOTA_REMAINING_H:-28.00h}  30.00h  2026-11-28T00:00:00+00:00"
    ;;
  *) echo "KernelWorkerStatus.${STUB_STATUS:-COMPLETE}" ;;
esac
EOF
chmod +x "$FIX/venv/bin/kaggle"
# Stub push-kernel: record the call, succeed.
cat > "$FIX/kaggle/push-kernel.sh" <<'EOF'
#!/bin/bash
echo "$@" >> "$FIX_PUSH_LOG"
echo "stub push ok: $1"
EOF
chmod +x "$FIX/kaggle/push-kernel.sh"
export FIX_PUSH_LOG="$FIX/push-calls.log"

Q="$FIX/scripts/queue-push.sh"
P="$FIX/scripts/process-pending-pushes.sh"

# 1. queue-push registers; duplicate is a no-op.
out="$("$Q" kaggle/kernel-test-foo results/gate.json 2>&1)"
[ -f "$FIX/logs/pending-pushes.txt" ] && grep -q "kaggle/kernel-test-foo" "$FIX/logs/pending-pushes.txt" \
  && ok "queue-push registers entry" || bad "queue-push registers entry"
n1=$(wc -l < "$FIX/logs/pending-pushes.txt")
"$Q" kaggle/kernel-test-foo results/gate.json >/dev/null 2>&1
n2=$(wc -l < "$FIX/logs/pending-pushes.txt")
[ "$n1" = "$n2" ] && ok "duplicate queue-push is a no-op" || bad "duplicate queue-push is a no-op"

# 2. Gates unmet + fresh entry -> WAIT, entry kept, no push.
rm -f "$FIX/results/gate.json" "$FIX/push-calls.log"
out="$("$P" --dry-run 2>&1)"
echo "$out" | grep -q "WAIT" && [ ! -f "$FIX/push-calls.log" ] \
  && grep -q "kernel-test-foo" "$FIX/logs/pending-pushes.txt" \
  && ok "unmet gates + fresh -> WAIT, no push" || bad "unmet gates + fresh -> WAIT, no push"

# 3. Gates met + no running kernel -> dry-run would push, entry kept.
echo "gate" > "$FIX/results/gate.json"
out="$("$P" --dry-run 2>&1)"
echo "$out" | grep -q "would push" && [ ! -f "$FIX/push-calls.log" ] \
  && grep -q "kernel-test-foo" "$FIX/logs/pending-pushes.txt" \
  && ok "gates met -> dry-run would push, no real push" || bad "gates met -> dry-run would push, no real push"

# 4. Real run, gates met, nothing running -> pushes, entry dropped, slug recorded.
rm -f "$FIX/push-calls.log"; : > "$FIX/logs/kaggle-active.txt"
"$P" >/dev/null 2>&1
[ -f "$FIX/push-calls.log" ] && grep -q "kernel-test-foo" "$FIX/push-calls.log" \
  && [ ! -s "$FIX/logs/pending-pushes.txt" ] \
  && grep -q "charlesblob/arch-test-foo" "$FIX/logs/kaggle-active.txt" \
  && ok "gates met -> pushed, entry dropped, slug recorded" \
  || bad "gates met -> pushed, entry dropped, slug recorded"

# 5. Gates met but a kernel is RUNNING -> WAIT, entry kept, no push.
"$Q" kaggle/kernel-test-foo results/gate.json >/dev/null 2>&1
echo "charlesblob/arch-other-running" > "$FIX/logs/kaggle-active.txt"
export STUB_STATUS="RUNNING"
rm -f "$FIX/push-calls.log"
out="$("$P" 2>&1)"
echo "$out" | grep -q "still RUNNING" && [ ! -f "$FIX/push-calls.log" ] \
  && grep -q "kernel-test-foo" "$FIX/logs/pending-pushes.txt" \
  && ok "kernel RUNNING -> WAIT, no push" || bad "kernel RUNNING -> WAIT, no push"
unset STUB_STATUS

# 6. Gates unmet + entry older than the 10800s timeout -> pushes anyway.
rm -f "$FIX/results/gate.json" "$FIX/push-calls.log"
: > "$FIX/logs/kaggle-active.txt"
old=$(( $(date +%s) - 20000 ))
printf 'kaggle/kernel-test-foo\tresults/gate.json\t%s\n' "$old" > "$FIX/logs/pending-pushes.txt"
"$P" >/dev/null 2>&1
[ -f "$FIX/push-calls.log" ] && [ ! -s "$FIX/logs/pending-pushes.txt" ] \
  && ok "stale entry past timeout -> pushes anyway" \
  || bad "stale entry past timeout -> pushes anyway"

# 7. Gates met but quota too low (1h left, 2h reserve) -> WAIT, no push.
"$Q" kaggle/kernel-test-foo results/gate.json --eta-seconds 3600 >/dev/null 2>&1
echo "gate" > "$FIX/results/gate.json"
: > "$FIX/logs/kaggle-active.txt"
export STUB_QUOTA_REMAINING_H="1.00h"
rm -f "$FIX/push-calls.log"
out="$("$P" 2>&1)"
echo "$out" | grep -q "QUOTA" && [ ! -f "$FIX/push-calls.log" ] \
  && grep -q "kernel-test-foo" "$FIX/logs/pending-pushes.txt" \
  && ok "quota too low -> WAIT, no push" || bad "quota too low -> WAIT, no push"
unset STUB_QUOTA_REMAINING_H

# 8. Gates met but dataset version errored -> WAIT, no push.
export STUB_DATASET_STATUS="error"
rm -f "$FIX/push-calls.log"
out="$("$P" 2>&1)"
echo "$out" | grep -q "dataset not ready" && [ ! -f "$FIX/push-calls.log" ] \
  && grep -q "kernel-test-foo" "$FIX/logs/pending-pushes.txt" \
  && ok "dataset error -> WAIT, no push" || bad "dataset error -> WAIT, no push"
unset STUB_DATASET_STATUS

echo "== test_pending_push: $PASS passed, $FAIL failed =="
[ "$FAIL" = 0 ]
