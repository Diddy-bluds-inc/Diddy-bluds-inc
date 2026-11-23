#!/bin/bash
# Tests for scripts/autobot.sh. Run: bash scripts/tests/test_autobot.sh
#
# Everything runs against a scratch fixture in /tmp (AUTOBOT_LAB), never
# the live workspace: no network, no pushes, no touching the live
# matrix-25 run. The training guard is tested two ways: (a) the bot
# refuses after-matrix while ANY trainer runs — the live matrix25
# train_load77.py trips it, which is itself the proof the guard sees
# real runs; (b) the pgrep pattern the guard uses is checked directly
# against a fake train_*.py process started and killed here.
set -u
LAB="$HOME/workspace/novel-ai-architecture"
BOT="$LAB/scripts/autobot.sh"
FIX="/tmp/autobot-test-fixture"
PASS=0; FAIL=0

ok()   { PASS=$((PASS+1)); echo "PASS  $1"; }
bad()  { FAIL=$((FAIL+1)); echo "FAIL  $1"; }

# --- fixture: scripts + a few results + cache + one spec + empty logs ---
rm -rf "$FIX"
mkdir -p "$FIX"/logs "$FIX"/results "$FIX"/checkpoints "$FIX"/kaggle/dataset/prototypes/torch_lab
cp -r "$LAB/scripts" "$FIX/scripts"
cp "$LAB/results"/torch-load74-mqar-s200-lam0.0-tp64.json \
   "$LAB/results"/torch-load75-mqar-s200-lam0.0-tp64.json \
   "$LAB/results"/torch-comp76-gate-rcopy.json \
   "$LAB/results"/status-cache.md "$FIX/results/" 2>/dev/null
cp "$LAB/kaggle/sync-dataset.sh" "$LAB/kaggle/push-kernel.sh" "$FIX/kaggle/"
cp -r "$LAB/prototypes" "$FIX/" 2>/dev/null || mkdir -p "$FIX/prototypes/torch_lab"
export AUTOBOT_LAB="$FIX"

# A GPU-track fixture spec (test 12): comp85_joint at 20000 steps.
# The estimator now prices it from REAL joint runs (~2.18 s/step, Nov 20
# results) instead of the old 5-step charlm probe (18.46 s/step), so the
# old 2000-step fixture is a ~73-min CPU run now, not GPU-track — the
# estimator got better as results landed (track2, Nov 20). 20000 steps
# (~727 min) still hits the runner's CPU-refusal STOP by design.
printf 'LOG: gpu-track-fixture\n$PY train_comp85_joint.py --steps 20000 --seed 1\n' > "$FIX/scripts/matrix-specs/zz-gpu-track.spec"

# 1. syntax
bash -n "$BOT" && ok "bash -n syntax" || bad "bash -n syntax"

# 2. usage error
"$BOT" >/dev/null 2>&1; [ $? = 3 ] && ok "no args -> exit 3" || bad "no args -> exit 3"

# 3. status runs, exit 0, shows a leader from the cache
out="$("$BOT" status 2>&1)"; rc=$?
[ $rc = 0 ] && echo "$out" | grep -q "Recall leaders" && ok "status exit 0 + leaders" || bad "status exit 0 + leaders"

# 4. tick --dry-run: plans only, no log file, no network. Which push it
#    plans depends on the live run: with a trainer running it plans a
#    liveness-only publish, otherwise a full repo sync.
rm -f "$FIX/logs/autobot.log"
out="$("$BOT" tick --dry-run 2>&1)"; rc=$?
[ $rc = 0 ] && ( echo "$out" | grep -q "would run: sync-results-to-repo.sh --push" \
  || echo "$out" | grep -q "would run: publish-liveness.sh --push" ) \
  && [ ! -f "$FIX/logs/autobot.log" ] && ok "tick --dry-run: plan only, no log, no push" \
  || bad "tick --dry-run: plan only, no log, no push"

# 5. after-matrix --dry-run with a real spec: plans, runs nothing
out="$("$BOT" after-matrix "$FIX/scripts/matrix-specs/matrix17b.spec" --dry-run 2>&1)"; rc=$?
[ $rc = 0 ] && echo "$out" | grep -q "dry run" && ok "after-matrix --dry-run plans only" \
  || bad "after-matrix --dry-run plans only"

# 6. training guard: after-matrix (real mode) must REFUSE while a trainer runs.
#    Starts its own fake trainer so the suite is deterministic (the old
#    version relied on the live matrix25 train_load77.py running — it fails
#    whenever no trainer happens to be live, e.g. 2026-11-20 audit).
cat > "$FIX/train_guard_test.py" <<'EOF'
import time; time.sleep(30)
EOF
python3 "$FIX/train_guard_test.py" & FAKEPID=$!
sleep 1
out="$("$BOT" after-matrix "$FIX/scripts/matrix-specs/matrix17b.spec" 2>&1)"; rc=$?
kill "$FAKEPID" 2>/dev/null; wait "$FAKEPID" 2>/dev/null || true
[ $rc = 2 ] && echo "$out" | grep -q "REFUSED" && ok "after-matrix refuses while a trainer runs" \
  || bad "after-matrix refuses while a trainer runs (rc=$rc)"

# 7. the guard's pgrep pattern matches a fake train_*.py process
cat > "$FIX/train_guard_test.py" <<'EOF'
import time; time.sleep(30)
EOF
python3 "$FIX/train_guard_test.py" & FAKEPID=$!
sleep 1
if pgrep -f "train_.*\.py" | grep -q "$FAKEPID"; then ok "guard pattern matches fake train_*.py"; else bad "guard pattern matches fake train_*.py"; fi
kill "$FAKEPID" 2>/dev/null; wait "$FAKEPID" 2>/dev/null || true

# 8. lock: a held lock makes tick refuse with exit 2
( flock -n "$FIX/logs/autobot.lock" -c "sleep 5" ) &
sleep 1
out="$("$BOT" tick --dry-run 2>&1)"; rc=$?
[ $rc = 2 ] && echo "$out" | grep -q "REFUSED" && ok "tick refuses while lock held" \
  || bad "tick refuses while lock held (rc=$rc)"
wait 2>/dev/null || true

# 9. doctor on the fixture: exit 0 (missing venv is a WARN, not a FAIL)
out="$("$BOT" doctor 2>&1)"; rc=$?
[ $rc = 0 ] && echo "$out" | grep -q "doctor: OK" && ok "doctor exit 0 on fixture" \
  || { bad "doctor exit 0 on fixture (rc=$rc)"; echo "$out" | tail -5; }

# 10. flags with no flags file yet
out="$("$BOT" flags 2>&1)"
echo "$out" | grep -q "No flags" && ok "flags: none yet" || bad "flags: none yet"

# 11. report runs
out="$("$BOT" report 2>&1)"; rc=$?
[ $rc = 0 ] && echo "$out" | grep -q "autobot report" && ok "report exit 0" || bad "report exit 0"

# 12. doctor accepts a GPU-track spec (the zz fixture spec dry-runs to the
#    CPU-refusal STOP — the runner working as designed, not a broken spec).
out="$("$BOT" doctor 2>&1)"; rc=$?
[ $rc = 0 ] && echo "$out" | grep -q "zz-gpu-track.spec dry-run (GPU-track" && ok "doctor accepts GPU-track spec" \
  || bad "doctor accepts GPU-track spec"

# 13. watchdog: a dead recorded trainer with a venv-python command must
#     be FLAGGED, not resumed, on tick --dry-run (pipeline, Nov 22
#     2026: local training is banned — the watchdog used to relaunch
#     dead trainers and resurrected superseded runs, so it now reports
#     and flags instead). Fixture log is stale, last line is not a
#     result JSON, no trainer runs. Dry-run only: nothing is relaunched.
#     SKIP (not fail) when a real trainer is live: watchdog_resume
#     correctly refuses while ANY trainer runs, so the "would flag"
#     line can't appear then — e.g. while Track 1 runs a probe in
#     parallel (track2, Nov 20). Never touch the live trainer to make
#     this test pass.
if pgrep -f "train_.*\.py" >/dev/null 2>&1; then
  echo "SKIP  watchdog flags dead trainer — a live trainer is running, watchdog correctly stands down"
else
printf 'step 100 loss_mqar 0.500\n' > "$FIX/logs/fake-trainer.log"
touch -d "30 minutes ago" "$FIX/logs/fake-trainer.log"
printf '%s\t%s\t%s\n' "$FIX/prototypes/torch_lab" "$FIX/logs/fake-trainer.log" \
  "$FIX/venv/bin/python train_comp85_joint.py --d 64 --steps 2000 --seed 2 --resume --ckpt-interval 500" \
  > "$FIX/logs/last-trainer.cmd"
out="$("$BOT" tick --dry-run 2>&1)"; rc=$?
echo "$out" | grep -q "WATCHDOG: trainer dead, log stale >15m — would flag, not relaunch" \
  && ok "watchdog flags dead trainer, does not offer resume (dry run)" \
  || { bad "watchdog flags dead trainer, does not offer resume (dry run)"; echo "$out" | grep -i watchdog || true; }
fi

echo
echo "autobot tests: $PASS passed, $FAIL failed"
rm -rf "$FIX"
[ "$FAIL" = 0 ]
