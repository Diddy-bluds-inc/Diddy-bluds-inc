#!/bin/bash
# Generic matrix runner — replaces the 20+ bespoke run_matrix*.sh scripts.
#
# One spec file drives a whole matrix: sequential commands, foreground,
# one training at a time, guarded re-runs skip finished results, and every
# command is time-estimated first (scripts/estimate-run.py): a command
# estimated over ~90 min on CPU is NOT started — the runner stops with
# GPU-routing instructions instead (see below), unless --force-cpu.
#
# Spec format (scripts/matrix-specs/<name>.spec, one entry per line):
#   # comment
#   LOG: matrix25            # log file logs/<name>.log (required, first line)
#   GUARD: <results-file> :: <command>
#                            # run <command> only if results/<file> is missing
#   EARLYKILL: <smoke-json> <family> :: <guard-file> :: <command>
#                            # run <command> only if results/<guard-file> is
#                            # missing AND scripts/early-kill.py says RUN for
#                            # the 200-step smoke (KILL skips the headline and
#                            # logs why; saves ~75 min per killed load headline)
#   MV: <src> <dst>          # rename inside results/ (e.g. lambda arms)
#   ECHO: <text>             # header line in the log
# Commands run with cwd = prototypes/torch_lab; $PY expands to the venv
# python (write commands as: $PY train_load74.py --task mqar --steps 2000 ...).
# A bare line starting with $PY is treated as RUN:.
#
# Usage:
#   run-matrix.sh <spec> [--dry-run] [--force-cpu] [--append]
#     --dry-run   print the plan + estimates, run nothing
#     --force-cpu start even GPU-routed commands locally (your call)
#     --append    append to the log instead of overwriting it
# Exit code is the first failing command's, or 2 on a GPU-routed stop.
set -e
set -o pipefail  # a failing trainer must stop the matrix, not tee's exit 0
LAB="$HOME/workspace/novel-ai-architecture"
TORCH_LAB="$LAB/prototypes/torch_lab"
PY="$LAB/venv/bin/python"

SPEC="${1:-}"
DRY_RUN=0; FORCE_CPU=0; APPEND=0
for a in "${@:2}"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    --force-cpu) FORCE_CPU=1 ;;
    --append) APPEND=1 ;;
    *) echo "unknown flag: $a" >&2; exit 2 ;;
  esac
done
[ -n "$SPEC" ] && [ -f "$SPEC" ] || { echo "usage: $0 <spec> [--dry-run] [--force-cpu] [--append]" >&2; exit 2; }

LOGNAME="$(grep -m1 '^LOG:' "$SPEC" | sed 's/^LOG:[[:space:]]*//')"
[ -n "$LOGNAME" ] || { echo "spec needs a LOG: line" >&2; exit 2; }
LOG="$LAB/logs/$LOGNAME.log"
# Dry runs must NEVER touch the real log (a --dry-run once truncated the
# historical logs/matrix17b.log — results survived, the raw log did not).
[ "$DRY_RUN" = 1 ] && LOG=/dev/null
[ "$APPEND" = 1 ] || [ "$DRY_RUN" = 1 ] || : > "$LOG"

note() { echo "[run-matrix] $*" | tee -a "$LOG"; }
run_cmd() {  # $1 = command string (with $PY already expanded by caller)
  local cmd="$1"
  # Estimate CPU time first (item 6: auto-route long runs to Kaggle GPU).
  local est
  est="$(python3 "$LAB/scripts/estimate-run.py" $cmd 2>/dev/null || true)"
  note "CMD: $cmd"
  [ -n "$est" ] && note "  $est"
  if echo "$est" | grep -q "ROUTE:GPU" && [ "$FORCE_CPU" = 0 ]; then
    note "STOP: estimated over ~90 min on CPU — NOT starting locally."
    note "GPU route: port the trainer with the kaggle/build_comp68_gpu.py pattern,"
    note "then push with kaggle/push-kernel.sh <kernel-dir> --push (it re-syncs"
    note "the dataset first). Re-run this spec with --force-cpu to run it locally anyway."
    exit 2
  fi
  if [ "$DRY_RUN" = 1 ]; then note "  (dry run — skipped)"; return 0; fi
  ( cd "$TORCH_LAB" && eval "$cmd" ) 2>&1 | tee -a "$LOG"
}

note "== matrix spec: $SPEC (log $LOG) =="
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    ''|'#'*) continue ;;
    LOG:*) continue ;;
    ECHO:*) note "${line#ECHO: }" ;;
    GUARD:*)
      rest="${line#GUARD: }"
      guard="${rest%% :: *}"; cmd="${rest#* :: }"
      if [ -f "$LAB/results/$guard" ]; then
        note "SKIP (exists): $guard"
      else
        cmd="${cmd//\$PY/$PY}"
        run_cmd "$cmd"
      fi
      ;;
    EARLYKILL:*)
      rest="${line#EARLYKILL: }"
      smoke="${rest%% :: *}"; rest2="${rest#* :: }"
      guard="${rest2%% :: *}"; cmd="${rest2#* :: }"
      # syntax: EARLYKILL: <smoke-file> <family> :: <guard> :: <cmd>
      smoke_file="$(echo "$rest" | awk '{print $1}')"
      family="$(echo "$rest" | awk '{print $2}')"
      if [ -f "$LAB/results/$guard" ]; then
        note "SKIP (exists): $guard"
      else
        verdict="$(python3 "$LAB/scripts/early-kill.py" --smoke "$LAB/results/$smoke_file" --family "$family" 2>&1 || true)"
        note "EARLYKILL $smoke_file ($family): $verdict"
        if echo "$verdict" | grep -q "^KILL"; then
          note "SKIP (early-kill): $guard — headline not run, ~75 min saved"
        else
          cmd="${cmd//\$PY/$PY}"
          run_cmd "$cmd"
        fi
      fi
      ;;
    MV:*)
      set -- ${line#MV: }
      if [ "$DRY_RUN" = 1 ]; then note "MV (dry run): $1 -> $2"; continue; fi
      mv "$LAB/results/$1" "$LAB/results/$2"
      note "MV: $1 -> $2"
      ;;
    RUN:*)
      cmd="${line#RUN: }"
      cmd="${cmd//\$PY/$PY}"
      run_cmd "$cmd"
      ;;
    \$PY*)
      cmd="${line//\$PY/$PY}"
      run_cmd "$cmd"
      ;;
    *) echo "unrecognised spec line: $line" >&2; exit 2 ;;
  esac
done < "$SPEC"
note "== MATRIX DONE: $SPEC =="
