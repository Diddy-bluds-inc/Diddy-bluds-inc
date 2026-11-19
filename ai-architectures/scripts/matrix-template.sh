#!/bin/bash
# Template for a future matrix runner. Copy to run_matrixNN.sh and fill in
# the COMMANDS section. Conventions the run has settled on (Nov 18):
#  - one training at a time, smokes (200 steps) first, headline after
#  - every headline command carries --resume (checkpoint wiring, Nov 18) so a
#    VM death resumes instead of restarting from scratch
#  - same --steps on relaunch: checkpoints are only valid for the same total
#  - torch.set_num_threads(2) is already in every trainer; do not re-add
#  - log to ../../logs/matrixNN.log, results land in ../../results/
#  - after the matrix: ../scripts/autobot.sh after-matrix
#    ../scripts/matrix-specs/matrixNN.spec  (runner + early-kill + wrap-up
#    + repo sync, in that order — do not hand-sync)
# Usage: run_matrixNN.sh  (edit MATRIX and COMMANDS first)
set -e
cd "$(dirname "$0")"
MATRIX="NN"   # <-- set: matrix number
PY=../../venv/bin/python
LOG="../../logs/matrix${MATRIX}.log"
{
  echo "=== matrix $MATRIX started $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  # --- COMMANDS: smoke first, then headline, one at a time. Example: ---
  # echo "=== candidate XX smoke ==="; $PY train_compXX.py --steps 200 --seed 0
  # echo "=== candidate XX gate ===";  $PY train_compXX.py --steps 2000 --seed 0 --resume
  # echo "=== candidate XX gate seed1 ==="; $PY train_compXX.py --steps 2000 --seed 1 --resume
  echo "=== matrix $MATRIX done $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
} 2>&1 | tee "$LOG"
