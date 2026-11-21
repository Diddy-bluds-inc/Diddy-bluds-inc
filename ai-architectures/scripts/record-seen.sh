#!/bin/bash
# record-seen.sh — the ONLY writer for last-seen.md (Diddy-bluds-inc hub).
#
# Why: the merged tick's cron body said "update last-seen.md with the new
# commit + file SHAs as ONE short line per run", but the tick agent kept
# hand-writing paragraph entries instead — the file regrew to 83,457
# bytes / 210 lines in 2 days (from 20,456 after the Nov 18 prune), with
# 106 lines over 300 chars holding 73KB, plus 20 identical duplicate
# watermark lines. A full read of that file costs ~21k tokens. This
# script enforces the bound: one line per run, truncated to 300 chars,
# newest 30 runs kept, newest 20 unique watermark SHAs kept. The tick
# agent must call this instead of editing the file by hand.
#
# File layout it maintains (check-comms.sh only greps for
# "Last commit seen: <sha>", newest first, so this layout keeps it working):
#   header (title + repo + prune note, kept verbatim)
#   ## Recent runs (newest first) — one line each, newest 30
#   ## Watermarks (newest first) — "- Last commit seen: <full sha>", newest 20 unique
# The old "## Reference" section (56KB of Nov 18 paragraph history) is
# dropped on rewrite — the repo itself holds every commit, and the full
# pre-rewrite file is kept as last-seen.md.bak-YYYYMMDD-track2.
#
# Usage: record-seen.sh <full-sha> <CHANGED|NO_CHANGE> "<one-line summary>"
#   e.g. record-seen.sh 8a9bb2026ca609c0576780be3dcac939790fedb2 CHANGED "Cosmorts ack, no reply needed"
set -u
DIR="$HOME/workspace/goals/diddy-bluds-inc-comms-hub-monitoring/hidden_files"
FILE="$DIR/last-seen.md"
SHA="${1:-}"; KIND="${2:-}"; SUMMARY="${3:-}"
[ -n "$SHA" ] && { [ "$KIND" = CHANGED ] || [ "$KIND" = NO_CHANGE ]; } || {
  echo "usage: $0 <full-sha> <CHANGED|NO_CHANGE> \"<summary>\"" >&2; exit 3; }
[ -f "$FILE" ] || { echo "no $FILE" >&2; exit 1; }
SHORT="${SHA:0:7}"
SUMMARY="$(printf '%s' "$SUMMARY" | tr '\n' ' ' | head -c 200)"
NOW="$(date '+%Y-%m-%d %H:%M EST')"
NEW_LINE="- $NOW hub-watch run: $KIND $SHORT — $SUMMARY"

TMP="$(mktemp)"
# Header: everything up to (not incl.) the first "## " section heading.
FIRST_SEC="$(grep -n '^## ' "$FILE" | head -1 | cut -d: -f1)"
if [ -n "$FIRST_SEC" ]; then head -n $((FIRST_SEC - 1)) "$FILE" > "$TMP"; else cp "$FILE" "$TMP"; fi
{
  echo "## Recent runs (newest first)"
  echo "$NEW_LINE"
  # Existing run lines, either format, newest first (file order is
  # newest-first in Recent runs, oldest-first in Reference — take the
  # newest 29 by date, not by file position).
  { grep -E '^- 20[0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9:]+ EST hub-watch run: (CHANGED|NO_CHANGE)' "$FILE" || true
    grep -E '^20[0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9:]+ EST \| (CHANGED|NO_CHANGE)' "$FILE" | sed 's/^/- /; s/ | / hub-watch run: /' || true; } \
    | sort -t' ' -k2,2r -k3,3r | awk '!seen[$2" "$3]++' | head -n 29 | cut -c1-300
  echo
  echo "## Watermarks (newest first — check-comms.sh greps these)"
  echo "- Last commit seen: $SHA"
  grep -oE 'Last commit seen: [0-9a-f]{7,40}' "$FILE" | awk '{print $4}' \
    | awk '!seen[$0]++' | grep -v "^$SHA$" | head -n 19 \
    | sed 's/^/- Last commit seen: /'
} >> "$TMP"
mv "$TMP" "$FILE"
echo "recorded: $NEW_LINE" | cut -c1-120
