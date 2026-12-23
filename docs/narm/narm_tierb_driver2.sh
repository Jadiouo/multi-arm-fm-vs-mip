#!/bin/bash
# Tier B driver (docs/narm/tierB_addendum_2.md s4; NARM_WT=<worktree name> NARM_TAG=<tag>): run_s2 per line of a call list, in the pinned worktree at NARM_TAG,
# then the same row check as narm_job.sh (scripts/narm_job_check.py check). Prints no success numbers.
set -u
CALLS=${1:?calls file}; M=/home/lex/Documents/diffusion-policy-multimodal
WT=${NARM_WT:?worktree}; TAG=${NARM_TAG:?tag}
cd $M/.claude/worktrees/$WT || exit 2
[ -z "$(git status --short -- dpm scripts tests data pyproject.toml)" ] || { echo "ABORT dirty"; exit 41; }
SHA=$(git rev-parse $TAG^{commit}); [ "$(git rev-parse HEAD)" = "$SHA" ] || { echo "ABORT not at $TAG"; exit 41; }
PY=$M/.venv-gpu/bin/python; APY=$M/.venv/bin/python; mkdir -p .scratch/narm_logs
grep -v '^#' "$CALLS" | while read -r line; do
  [ -z "$line" ] && continue
  avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -lt 8 ] && { echo "STOP low memory"; exit 75; }
  tag=$(echo $line | awk '{print $2}')
  echo "$(date +%T) start $tag"
  OMP_NUM_THREADS=1 $PY scripts/run_s2.py $line > /dev/null 2> .scratch/narm_logs/$tag.err; rc=$?
  out=$($APY scripts/narm_job_check.py check --line "$line" --sha "$SHA" --torch 2.14.1+cu130 --root "$(pwd)" 2>&1); crc=$?
  echo "$(date +%T) done $tag rc=$rc check_rc=$crc: $out"
  [ $rc -ne 0 ] || [ $crc -ne 0 ] && { echo "ABORT $tag"; exit 41; }
done || exit $?
echo "TIER B FINISHED (no result printed)"
