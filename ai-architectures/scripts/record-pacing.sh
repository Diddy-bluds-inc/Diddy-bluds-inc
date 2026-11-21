#!/bin/bash
# record-pacing.sh — append ONE pacing line and keep logs/pacing.md bounded.
#
# Why: the merged 30-min tick appends one line per tick (48/day, ~100
# bytes each) and the cron body told the agent to "compare against the
# checkpoints there" — i.e. read the whole file every tick. The file was
# 10,667 bytes / 104 lines after 2 days and grows ~5KB/day; a full read
# costs ~2.7k tokens now and more every day, for checkpoints that are
# already printed in the cron body itself. This script is the only writer:
# it appends one short line and trims the file to the header + newest 40
# entries (~4KB max, ~1k tokens if anyone ever reads it whole). The tick
# agent must NOT read pacing.md — compare against the checkpoints in the
# cron body, and call this script with the fresh numbers.
#
# Usage: record-pacing.sh <weekly-pct> <1b-pct> [note]
#   e.g. record-pacing.sh 39 1 "on curve (Nov 20 ~30%, Nov 21 ~43%)"
set -u
LAB="$HOME/workspace/novel-ai-architecture"
FILE="$LAB/logs/pacing.md"
WEEKLY="${1:-}"; ONEB="${2:-}"; NOTE="${3:-on curve}"
[ -n "$WEEKLY" ] && [ -n "$ONEB" ] || { echo "usage: $0 <weekly-pct> <1b-pct> [note]" >&2; exit 3; }
NOW="$(date '+%Y-%m-%d %H:%M EST')"
LINE="$NOW | weekly $WEEKLY% | 1B $ONEB% | $NOTE"
# Header = everything before the first dated entry line; entries are kept.
TMP="$(mktemp)"
FIRST_ENTRY="$(grep -nE '^20[0-9][0-9]-[0-9][0-9]-[0-9][0-9] ' "$FILE" | head -1 | cut -d: -f1)"
if [ -n "$FIRST_ENTRY" ]; then
  head -n $((FIRST_ENTRY - 1)) "$FILE" > "$TMP"
  tail -n +$FIRST_ENTRY "$FILE" | tail -n 39 >> "$TMP"
else
  cp "$FILE" "$TMP"
fi
printf '%s\n' "$LINE" >> "$TMP"
mv "$TMP" "$FILE"
echo "recorded: $LINE"
