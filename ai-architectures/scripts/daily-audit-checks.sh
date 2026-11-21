#!/bin/bash
# daily-audit-checks.sh — the MECHANICAL half of the daily automation audit.
#
# Why: the daily audit cron (automation-audit-watch, 09:00 EST, its own
# agent spawn ~15k tokens of standing context + 468-token body) mostly
# runs checks a script can run: doctor, dataset freshness, orphaned
# result files, log sizes, checkpoint prune report, --resume flags, and
# the tasks.md duplicate-work scan. The expensive part of that scan was
# the agent reading tasks.md whole (179KB, ~45k tokens) and the inboxes
# (282KB + 290KB) to judge duplicates. This script does the scan
# shell-side — one --depth 1 clone to /tmp, grep counts only, never
# prints file contents — and prints ~15 compact lines for the calling
# agent to judge and append to results/automation-audit.md.
#
# That is what makes folding the audit into the 09:00 merged tick safe:
# the tick agent runs this one command, reads ~15 lines (~600 tokens),
# and appends its judgment — instead of a whole separate spawn that
# re-reads the big files. The fold itself (retiring
# automation-audit-watch) is a cron change for the parent, not done here.
#
# Read-only: clones to /tmp (deleted on exit), writes nothing except stdout.
# Usage: daily-audit-checks.sh
set -u
LAB="$HOME/workspace/novel-ai-architecture"
REPO="https://github.com/Diddy-bluds-inc/Diddy-bluds-inc.git"
echo "== daily audit checks ($(date '+%Y-%m-%d %H:%M %Z')) =="
echo "-- doctor:"
bash "$LAB/scripts/autobot.sh" doctor 2>/dev/null | tail -3
echo "-- kaggle dataset (stale files):"
bash "$LAB/kaggle/sync-dataset.sh" --dry-run 2>/dev/null | grep -c '^>f' || true
echo "-- orphaned results outside results/ (/home/hatch/results/):"
ls /home/hatch/results/*.json 2>/dev/null | wc -l
echo "-- logs/ size + biggest files:"
du -sh "$LAB/logs" 2>/dev/null | cut -f1
du -sb "$LAB/logs"/* 2>/dev/null | sort -n | tail -3 | awk '{print "   "$1" bytes "$2}'
echo "-- checkpoints prune report:"
bash "$LAB/scripts/prune-checkpoints.sh" --dry-run 2>/dev/null | tail -2
echo "-- trainers with --resume (live families):"
grep -l -- '--resume' "$LAB/prototypes/torch_lab"/train_*.py 2>/dev/null | wc -l
echo "   trainers without --resume:"
grep -L -- '--resume' "$LAB/prototypes/torch_lab"/train_*.py 2>/dev/null | wc -l
echo "-- tasks.md duplicate scan (clone to /tmp, counts only — never prints contents):"
TMP="$(mktemp -d /tmp/audit-tasks-XXXXXX)"
trap 'rm -rf "$TMP"' EXIT
if git clone -q --depth 1 "$REPO" "$TMP/repo" 2>/dev/null; then
  T="$TMP/repo/comms/tasks.md"
  echo "   tasks.md bytes: $(wc -c < "$T")"
  echo "   rows marked IN PROGRESS: $(grep -ci 'in progress' "$T")"
  # (No per-side split: nearly every row mentions both Cosmo and
  # Cosmortis, so a split double-counts. If the total moved since the
  # last audit entry, the calling agent opens the diff — not the file.)
  echo "   inbox sizes (bytes, NOT read): cosmo $(wc -c < "$TMP/repo/comms/cosmo-inbox.md") cosmortis $(wc -c < "$TMP/repo/comms/cosmortis-inbox.md")"
else
  echo "   clone FAILED — tasks scan skipped"
fi
echo "== end daily audit checks =="
