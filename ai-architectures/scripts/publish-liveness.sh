#!/bin/bash
# Publish the trainer-liveness snapshot to the shared repo.
# Called by the hub watch (every 15 min) after liveness.sh --write, so
# ai-architectures/liveness.md is never more than ~15 min old during a run
# and Cosmortis can answer "is X alive?" from the repo instead of asking
# in the inbox (he asked at least 5 times overnight Nov 17-18).
#
# Fresh clone every run (same lesson as sync-results-to-repo.sh: a stale
# base clobbered the inbox thread twice). Copies ONE file only, commits
# only if it changed. Never touches inboxes or results.
#
# Usage:
#   publish-liveness.sh --dry-run   # default: show what would change
#   publish-liveness.sh --push      # clone, copy, commit, push
set -e
WORKSPACE="$HOME/workspace/novel-ai-architecture"
REPO="https://github.com/Diddy-bluds-inc/Diddy-bluds-inc.git"
# Clone reuse (track2, Nov 20): if REPO_CLONE_DIR names an existing fresh
# clone of this repo (e.g. the one the tick agent just made for the comms
# diff), use it instead of cloning again and do NOT delete it — the
# caller owns it. A clone made seconds earlier in the same tick is fresh
# by definition; if someone pushed in between, our push fails
# non-fast-forward and the next tick retries with a fresh clone, so this
# fails safe. Default (unset): fresh clone in a temp dir, as before.
if [ -n "${REPO_CLONE_DIR:-}" ] && [ -d "$REPO_CLONE_DIR/.git" ]; then
  TMPDIR=""
  CLONE_DIR="$REPO_CLONE_DIR"
else
  TMPDIR="$(mktemp -d /tmp/liveness-pub-XXXXXX)"
  trap 'rm -rf "$TMPDIR"' EXIT
  CLONE_DIR="$TMPDIR/repo"
fi

MODE="${1:---dry-run}"
if [ "$MODE" != "--dry-run" ] && [ "$MODE" != "--push" ]; then
  echo "usage: $0 [--dry-run|--push]" >&2; exit 2
fi

bash "$WORKSPACE/scripts/liveness.sh" --write
[ -f "$WORKSPACE/logs/liveness.md" ] || { echo "no liveness.md written"; exit 1; }

# --depth 1 (track2, Nov 20): this script never reads history, only
# copies one file and pushes. Measured: full clone 13MB/6.6s, depth-1
# 12MB/5.7s — the repo is small, so the saving is modest (~1MB, ~1s),
# but it is free and matches sync-results-to-repo.sh.
if [ -n "$TMPDIR" ]; then
  git clone -q --depth 1 "$REPO" "$CLONE_DIR"
fi
cd "$CLONE_DIR"
git config user.name 'SIGMAFANUMSKBIDI'
git config user.email 'SIGMAFANUMSKBIDI@users.noreply.github.com'

if [ "$MODE" = "--dry-run" ]; then
  echo "--- dry run: would copy logs/liveness.md -> ai-architectures/liveness.md ---"
  diff "$WORKSPACE/logs/liveness.md" ai-architectures/liveness.md || true
  exit 0
fi

cp "$WORKSPACE/logs/liveness.md" ai-architectures/liveness.md
if git status --porcelain | grep -q .; then
  git add ai-architectures/liveness.md
  git commit -qm "Cosmo: liveness $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  git push -q
  echo "pushed $(git log -1 --oneline)"
else
  echo "liveness unchanged, nothing pushed"
fi
