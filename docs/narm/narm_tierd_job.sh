#!/bin/bash
# Tier D job (docs/narm/tierD_addendum_7.md): runs the lines of one calls file through scripts/narm_tierD_run.py, one after the other, in one gpujob slot.
# Submit ONE gpujob per calls file (the next only after the previous finished):
#   gpujob systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 bash docs/narm/narm_tierd_job.sh docs/narm/calls/tierD_d1.txt
# usage: bash docs/narm/narm_tierd_job.sh CALLS_FILE [--dry-run]
#   CALLS_FILE  one narm_tierD_run.py argv per line (whitespace separated, no quoting); '#' and blank lines ignored
#   --dry-run   runs each line with the runner's own --dry-run (no training, no GPU, no outcome field read); preflight results printed, not enforced
# Preflight (enforced unless --dry-run): the addendum is tracked by git; `git status --porcelain` of dpm scripts tests data pyproject.toml docs/narm is empty
#   (the registration, the calls files and the code are committed before anything runs).  The python script itself checks the pinned worktree
#   (.claude/worktrees/narm-run at 5b1642d, clean), torch 2.14.1+cu130 and waits for MemAvailable >= the --min-avail-gb of the line (<= 30 min, else exit 75).
# Per line: /usr/bin/time -v for max RSS; `timeout` 20700 s as a hang guard (the script's own wall cap of 19800 s ends first); output to the job log.
#   Resumable: finished cells are skipped; re-submit the same job after any stop.
# Exit codes: 0 done | 2 preflight / usage | the script's own code otherwise (3 check failed, 75 memory, 76 wall cap) | 124 hang guard.
set -u
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
CALLS=${1:-}; [ $# -ge 1 ] && shift
DRY=0
while [ $# -gt 0 ]; do case $1 in --dry-run) DRY=1;; *) echo "bad arg $1"; exit 2;; esac; shift; done
[ -n "$CALLS" ] && [ -f "$CALLS" ] || { echo "usage: $0 CALLS_FILE [--dry-run]  (calls file missing)"; exit 2; }
CALLS=$(cd "$(dirname "$CALLS")" && pwd)/$(basename "$CALLS")
cd "$ROOT" || exit 2
PY=${PY:-$ROOT/.venv-gpu/bin/python}
[ $DRY = 1 ] && PY=${APY:-$ROOT/.venv/bin/python}
RUNNER=${RUNNER:-$ROOT/scripts/narm_tierD_run.py}
LOGDIR=${NARM_LOGDIR:-$ROOT/.scratch/narm_logs}; mkdir -p "$LOGDIR"
LOG=$LOGDIR/job_$(basename "${CALLS%.*}").log
log() { echo "$(date +%T) [${SECONDS}s] $*" | tee -a "$LOG"; }
pre() { if [ "$2" = ok ]; then log "preflight ok: $1"; else log "preflight FAIL: $1"; [ $DRY = 1 ] || exit 2; fi; }

git ls-files --error-unmatch docs/narm/tierD_addendum_7.md > /dev/null 2>&1 && pre "addendum is committed" ok || pre "docs/narm/tierD_addendum_7.md is tracked by git" no
[ -z "$(git status --porcelain --untracked-files=normal -- dpm scripts tests data pyproject.toml docs/narm 2>/dev/null)" ] && pre "code and docs/narm are clean" ok \
  || pre "dpm scripts tests data pyproject.toml docs/narm have no uncommitted change" no
[ -x "$PY" ] && pre "python $PY" ok || pre "python $PY" no
log "job calls=$CALLS dry=$DRY sha=$(git rev-parse --short HEAD) calls_sha256=$(sha256sum "$CALLS" | cut -c1-16)"

N=0
while IFS= read -r line || [ -n "$line" ]; do
  [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
  read -ra ARGV <<< "$line"
  N=$(( N + 1 ))
  if [ $DRY = 1 ]; then
    "$PY" "$RUNNER" "${ARGV[@]}" --dry-run 2>&1 | tee -a "$LOG"; rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || { log "dry run rc=$rc"; exit "$rc"; }
    continue
  fi
  TIMEF=$LOGDIR/$(basename "${CALLS%.*}")_$N.time; rm -f "$TIMEF"
  t0=$SECONDS
  log "start line $N: ${ARGV[*]}"
  /usr/bin/time -v -o "$TIMEF" timeout 20700 "$PY" "$RUNNER" "${ARGV[@]}" < /dev/null 2>&1 | tee -a "$LOG"; rc=${PIPESTATUS[0]}
  rss=$(awk -F: '/Maximum resident set size/{gsub(/ /,"",$2); print $2}' "$TIMEF" 2>/dev/null)
  log "line $N rc=$rc secs=$(( SECONDS - t0 )) max_rss_kB=${rss:-n/a} gpu_mem_now=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)"
  [ "$rc" = 0 ] || { log "STOP rc=$rc (137 = killed by the memory limit; 3 = a check failed: ask before going on)"; exit "$rc"; }
done < "$CALLS"
[ $N -gt 0 ] || { log "no call line"; exit 2; }
if [ $DRY = 1 ]; then log "DRY RUN done: nothing was run"; else log "JOB FINISHED (wall ${SECONDS}s, $N lines). No result was printed."; fi
