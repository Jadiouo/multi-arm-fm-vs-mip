#!/bin/bash
# Width-and-steps-matched MIP job (docs/narm/tierB_addendum_3.md; "capmatch" is only an identifier in file/dir/tag names).
# THIS FILE WAS COPIED FROM scripts/narm_job.sh (commit fd38693, `git log -1 --format=%h -- scripts/narm_job.sh`). Differences are ONLY:
#   1. location: this file lives in <root>/docs/narm/ and does `cd <root>/.claude/worktrees/narm-run` (the pinned worktree); MAINROOT = <root>, derived from this
#      file's location (not hard-coded); RUNNER, CHECK, RDIR, LOGDIR default to the worktree's scripts/run_s2.py, scripts/narm_job_check.py, the worktree and
#      <worktree>/.scratch/narm_logs; PY / APY default to $MAINROOT/.venv-gpu/bin/python and $MAINROOT/.venv/bin/python (as before). CALLS_FILE is made absolute
#      before the cd. The old header example and the CALLS_FILE usage line are adapted; the old "git rev-parse --git-common-dir" MAINROOT line is replaced.
#   2. tag/out pairing: --out under results/narm/capmatch* is added and needs a --git-tag starting with narm-frozen (all other pairing rules unchanged).
#   3. after a call's row check passes (also on a skipped complete call), docs/narm/capmatch_pair_check.py compares demo_sha / eval_seed / seed / demo_seed of every
#      new row with the main-sweep MIP row of the same cell (prints counts and cell/field names only, no result column); a failed pair check = failed row check
#      (exit 41). New test-only knobs: NARM_PAIRCHECK (checker script), NARM_MAIN_RESULTS (default $MAINROOT/results/narm).
#   Everything else (preflight, memory wait, /usr/bin/time -v, GPU sampling, watchdog, TERM/INT group kill, wall cap, resume, [ -n "$PLAN" ], exit codes) is unchanged.
# Submit ONE gpujob per calls file, one at a time (the next only after the previous finished); the script cd's to the worktree itself:
#   gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 env NARM_MIN_AVAIL_GB=16 bash docs/narm/narm_capmatch_job.sh docs/narm/calls/capmatch_N1.txt 5173 --git-tag narm-frozen
#   (the exact lines and the reason for `env` are in the addendum s6)
# usage: bash docs/narm/narm_capmatch_job.sh CALLS_FILE EST_SECS_PER_CALL --git-tag TAG [--dry-run]
#   CALLS_FILE   one run_s2 argv per line (the arguments after scripts/run_s2.py; whitespace separated, no quoting); '#' lines and blank lines ignored
#   EST_SECS     expected seconds of ONE call (all calls use the same figure); watchdog = max(3 x EST, 600 s) without a new row
#   --git-tag    plan tag (narm-prerun* | narm-frozen*): must exist, HEAD of this tree must be its commit, and every row must carry that sha
#   --dry-run    prints each command it would run and the expected row count; runs no runner and no waiting; preflight results printed, not enforced
# Tag/out pairing (enforced, by tag-name PREFIX): --out under results/narm/{main,c1,s1,s2,capmatch}* needs a --git-tag starting with narm-frozen; results/narm/{p1,tune}* needs one starting
#   with narm-prerun (narm-prerun2 is allowed); any other --out is refused.
# Resources: <logdir>/resources_<calls file name without extension>.json = {"rss_gb": max over calls (or null), "vram_gb": peak gpu memory.used (or null)} (input of narm_gates.py --resources);
#   rewritten after every call, merged (max) with an earlier file of the same job so a resumed job keeps the earlier peaks.
# Preflight: tag exists | HEAD == tag commit | `git status --short -- dpm scripts tests data pyproject.toml` empty | torch == 2.14.1+cu130 | available RAM >= 8 GB
#   (waits <= 30 min, else exit 75) | the call list parses with run_s2's own parser.
# Per call: skip if its jsonl already has >= the expected rows (the row check still runs on it); else wait for memory, run the runner (own process group,
#   /usr/bin/time -v for max RSS, stdout -> /dev/null because it carries success rates, stderr -> <logdir>/<tag>.err), sample GPU memory.used while it runs,
#   watchdog on "no new row", then check rows == configs x n_demos x seeds x methods and the key fields (scripts/narm_job_check.py).
#   Resumable: the runner skips finished cells; re-submit the same job after any stop.  TERM/INT kills the runner's whole process group, then exit 143.
#   This job NEVER prints success, G, theta or any cross-method number.
# Exit codes: 0 done | 2 preflight / usage | 41 row check | 44 watchdog | 75 memory | 76 wall limit | 77 runner died | 143 TERM/INT
# Test-only knobs (defaults are the protocol values): NARM_POLL (10 s), NARM_WD_FACTOR (3), NARM_WD_MIN (600), NARM_MIN_AVAIL_GB (8), NARM_MEM_WAIT_MIN (30),
#   NARM_TORCH_VERSION (2.14.1+cu130), NARM_WALL_CAP (21000 s; 0 = off; no new call starts when elapsed + EST would exceed it), NARM_LOGDIR, PY, APY, RUNNER, NARM_PAIRCHECK, NARM_MAIN_RESULTS.
set -u
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAINROOT=$(cd "$HERE/../.." && pwd)                 # this file lives in <root>/docs/narm/
CALLS=${1:-}; EST=${2:-}; [ $# -ge 2 ] && shift 2
[ -n "$CALLS" ] && [ -f "$CALLS" ] && CALLS=$(cd "$(dirname "$CALLS")" && pwd)/$(basename "$CALLS")   # absolute, before the cd below
cd "$MAINROOT/.claude/worktrees/narm-run" || { echo "pinned worktree .claude/worktrees/narm-run missing"; exit 2; }
ROOT=$(pwd)
DRY=0; GTAG=""
while [ $# -gt 0 ]; do case $1 in --dry-run) DRY=1;; --git-tag) GTAG=${2:-}; shift;; *) echo "bad arg $1"; exit 2;; esac; shift; done
[ -n "$CALLS" ] && [ -f "$CALLS" ] || { echo "usage: $0 CALLS_FILE EST_SECS_PER_CALL --git-tag TAG [--dry-run]  (calls file missing)"; exit 2; }
[[ "$EST" =~ ^[0-9]+$ ]] && [ "$EST" -gt 0 ] || { echo "EST_SECS_PER_CALL must be a positive integer"; exit 2; }

PY=${PY:-$MAINROOT/.venv-gpu/bin/python}          # runner interpreter (GPU)
APY=${APY:-$MAINROOT/.venv/bin/python}            # helper interpreter (CPU; parses / checks, never prints a result)
RUNNER=${RUNNER:-$ROOT/scripts/run_s2.py}
CHECK=$ROOT/scripts/narm_job_check.py
PAIRCHECK=${NARM_PAIRCHECK:-$HERE/capmatch_pair_check.py}; MAIN_RESULTS=${NARM_MAIN_RESULTS:-$MAINROOT/results/narm}
RDIR=$(cd "$(dirname "$RUNNER")/.." 2>/dev/null && pwd)
LOGDIR=${NARM_LOGDIR:-$ROOT/.scratch/narm_logs}; mkdir -p "$LOGDIR"
LOG=$LOGDIR/job_$(basename "$CALLS" | tr -c 'A-Za-z0-9._\n-' '_').log
POLL=${NARM_POLL:-10}; WD_FACTOR=${NARM_WD_FACTOR:-3}; WD_MIN=${NARM_WD_MIN:-600}
MIN_AVAIL=${NARM_MIN_AVAIL_GB:-8}; MEM_WAIT_MIN=${NARM_MEM_WAIT_MIN:-30}
TORCH_REQ=${NARM_TORCH_VERSION:-2.14.1+cu130}; WALL_CAP=${NARM_WALL_CAP:-21000}
GPEAK=0; MAXRSS_KB=0
RESF=$LOGDIR/resources_$(basename "${CALLS%.*}" | tr -c 'A-Za-z0-9._\n-' '_').json
log() { echo "$(date +%T) [${SECONDS}s] $*" | tee -a "$LOG"; }
nrows() { local f=$1; [ -f "$f" ] && wc -l < "$f" || echo 0; }
pre() { if [ "$2" = ok ]; then log "preflight ok: $1"; else log "preflight FAIL: $1"; [ $DRY = 1 ] || exit 2; fi; }
gpu_mem() { local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '); [[ $m =~ ^[0-9]+$ ]] && echo "$m" || echo 0; }

write_res() { # {"rss_gb","vram_gb"} for narm_gates.py K5; max-merged with an existing file; null when never measured
  [ $DRY = 1 ] && return 0
  "$APY" - "$RESF" "$MAXRSS_KB" "$GPEAK" <<'PYEOF' 2>/dev/null
import json, sys
f, rss_kb, gpu_mib = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
old = {}
try: old = json.load(open(f))
except Exception: pass
def mx(a, b): return b if a is None else (a if b is None else max(a, b))
rss = mx(old.get("rss_gb"), rss_kb / 1048576 if rss_kb > 0 else None)
vram = mx(old.get("vram_gb"), gpu_mib / 1024 if gpu_mib > 0 else None)
json.dump({"rss_gb": rss, "vram_gb": vram}, open(f, "w"))
PYEOF
}
RUNPID=""; RUNPG=""; SLPID=""
stop_runner() { # TERM the runner's whole process group (time, python, pool workers), KILL after 20 s; idempotent
  [ -n "$SLPID" ] && kill "$SLPID" 2>/dev/null
  if [ -n "$RUNPG" ]; then
    kill -TERM -- "-$RUNPG" 2>/dev/null
    local i; for i in $(seq 1 20); do kill -0 -- "-$RUNPG" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$RUNPG" 2>/dev/null
    [ -n "$RUNPID" ] && wait "$RUNPID" 2>/dev/null
    RUNPG=""; RUNPID=""
  fi
}
on_term() { log "TERM/INT: runner process group stopped; re-submit the same job to resume"; stop_runner; exit 143; }
trap on_term TERM INT
trap stop_runner EXIT

# ---------------------------------------------------------------- preflight
TAGSHA=""; [ -n "$GTAG" ] && TAGSHA=$(git rev-parse -q --verify "$GTAG^{commit}" 2>/dev/null)
[ -n "$TAGSHA" ] && pre "tag $GTAG -> ${TAGSHA:0:9}" ok || pre "tag '${GTAG}' exists (--git-tag narm-prerun*|narm-frozen*)" no
[ -f "$RUNNER" ] && pre "runner $RUNNER" ok || pre "runner $RUNNER exists" no
RSHA=""; [ -n "$RDIR" ] && RSHA=$(git -C "$RDIR" rev-parse HEAD 2>/dev/null)
[ -n "$RSHA" ] && [ "$RSHA" = "$TAGSHA" ] && pre "runner tree HEAD == tag commit" ok || pre "runner tree HEAD (${RSHA:0:9}) == tag commit (${TAGSHA:0:9})" no
[ -n "$RSHA" ] && [ -z "$(git -C "$RDIR" status --short -- dpm scripts tests data pyproject.toml 2>/dev/null)" ] && pre "runner tree clean (git status --short -- dpm scripts tests data pyproject.toml)" ok || pre "runner tree clean (git_dirty must be False in every row)" no
[ -x "$PY" ] && pre "python $PY" ok || pre "python $PY" no
TV=$("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null | tail -1)
[ "$TV" = "$TORCH_REQ" ] && pre "torch_version $TV" ok || pre "torch_version '$TV' == $TORCH_REQ" no
PLAN=$("$APY" "$CHECK" plan "$CALLS" --root "$RDIR" 2>&1); PRC=$?
[ $PRC = 0 ] && [ -n "$PLAN" ] && pre "call list parses ($(echo "$PLAN" | wc -l) calls)" ok || { pre "call list parses: $PLAN" no; PLAN=""; }
mapfile -t ARGLINES < <(grep -v '^[[:space:]]*#' "$CALLS" | grep -v '^[[:space:]]*$')
mapfile -t PLANLINES <<< "$PLAN"
if [ -n "$PLAN" ] && [ "${#ARGLINES[@]}" != "${#PLANLINES[@]}" ]; then pre "call list lines (${#ARGLINES[@]}) == parsed calls (${#PLANLINES[@]})" no; fi
# tag / --out pairing (M12); _need is a tag-name PREFIX
WANT_TAG_OK=1
for _l in "${ARGLINES[@]}"; do
  read -ra _a <<< "$_l"; _o=""
  for _j in "${!_a[@]}"; do case ${_a[$_j]} in --out) _o=${_a[$((_j+1))]:-};; --out=*) _o=${_a[$_j]#--out=};; esac; done
  _sub=${_o#*results/narm/}; [ "$_sub" = "$_o" ] && _sub=""
  case $_sub in main*|c1*|s1*|s2*|capmatch*) _need=narm-frozen;; p1*|tune*) _need=narm-prerun;; *) _need="";; esac
  if [ -z "$_need" ]; then pre "--out '$_o' is under results/narm/{main,c1,s1,s2,capmatch} (narm-frozen) or {p1,tune} (narm-prerun); other out is refused" no; WANT_TAG_OK=0
  elif ! [[ "$GTAG" =~ ^${_need}[0-9]*$ ]]; then pre "--out '$_o' needs --git-tag $_need* but got '$GTAG'" no; WANT_TAG_OK=0; fi
done
[ $WANT_TAG_OK = 1 ] && pre "--out / --git-tag pairing" ok
log "job calls=$CALLS est=${EST}s/call dry=$DRY sha=${RSHA:0:9} logdir=$LOGDIR"

avail_gb() { free -g | awk '/^Mem:/{print $7}'; }
wait_mem() { # available >= MIN_AVAIL GB before every call; wait at most MEM_WAIT_MIN minutes, then a clean exit (resumable)
  [ $DRY = 1 ] && { log "DRY: would wait until free -g available >= ${MIN_AVAIL} (max ${MEM_WAIT_MIN} min, else exit 75)"; return 0; }
  local i a; for i in $(seq 0 "$MEM_WAIT_MIN"); do a=$(avail_gb); [ "$a" -ge "$MIN_AVAIL" ] && return 0
    [ "$i" -lt "$MEM_WAIT_MIN" ] && { log "wait mem ${a}G < ${MIN_AVAIL}G ($i/${MEM_WAIT_MIN} min)"; sleep 60; }; done
  log "STOP: available memory < ${MIN_AVAIL}G for ${MEM_WAIT_MIN} min. Clean exit 75; re-submit the same job to resume."; exit 75; }
[ $DRY = 1 ] || wait_mem

post_check() { # row check of a call's file, then the demo pairing check against the main sweep; also run on a skipped (complete) call so a failed check cannot be bypassed by re-submitting
  local line=$1 f=$2 out rc
  out=$("$APY" "$CHECK" check --line "$line" --sha "$TAGSHA" --torch "$TORCH_REQ" --root "$RDIR" 2>&1); rc=$?
  log "$out"
  [ $rc = 0 ] || { log "ABORT row check failed; ask the user"; exit 41; }
  out=$("$APY" "$PAIRCHECK" --new "$f" --main-root "$MAIN_RESULTS" 2>&1 < /dev/null); rc=$?
  log "pair check: $out"
  [ $rc = 0 ] || { log "ABORT demo pairing check failed (same cell of the main sweep must have the same demo_sha/eval_seed/seed/demo_seed); ask the user"; exit 41; }
}

# ---------------------------------------------------------------- run the calls
RAN=0
for i in "${!PLANLINES[@]}"; do
  [ -n "${PLANLINES[$i]}" ] || continue
  IFS=$'\t' read -r idx tag want f <<< "${PLANLINES[$i]}"
  line=${ARGLINES[$i]}; read -ra ARGV <<< "$line"
  have=$(nrows "$f"); wdT=$(( EST * WD_FACTOR )); [ "$wdT" -lt "$WD_MIN" ] && wdT=$WD_MIN
  cmd=( "$PY" "$RUNNER" "${ARGV[@]}" )
  if [ "$have" -ge "$want" ]; then log "skip $tag (complete: $have/$want rows)"; [ $DRY = 1 ] || post_check "$line" "$f"; continue; fi
  if [ $DRY = 1 ]; then
    log "DRY: [$idx] $tag expected_rows=$want have=$have watchdog=${wdT}s"
    log "DRY:   ${cmd[*]} > /dev/null 2> $LOGDIR/$tag.err   (then: row check)"
    continue
  fi
  if [ "$WALL_CAP" -gt 0 ] && [ $RAN -gt 0 ] && [ $(( SECONDS + EST )) -gt "$WALL_CAP" ]; then
    log "STOP: elapsed ${SECONDS}s + est ${EST}s > ${WALL_CAP}s job limit. Clean exit 76; submit the rest as a new job."; exit 76; fi
  [ $RAN -gt 0 ] && wait_mem
  TIMEF=$LOGDIR/$tag.time; rm -f "$TIMEF"
  if [ -x /usr/bin/time ]; then TIMER=( /usr/bin/time -v -o "$TIMEF" ); else TIMER=(); log "note: /usr/bin/time missing, no RSS record"; fi
  last_n=$have; last_t=$SECONDS; t0=$SECONDS; tpeak=$(gpu_mem); [ "$tpeak" -gt "$GPEAK" ] && GPEAK=$tpeak
  log "start $tag [$idx] want=$want have=$have watchdog=${wdT}s"
  setsid "${TIMER[@]}" "${cmd[@]}" > /dev/null 2> "$LOGDIR/$tag.err" &
  RUNPID=$!; RUNPG=$(ps -o pgid= -p "$RUNPID" 2>/dev/null | tr -d ' '); [ -n "$RUNPG" ] || RUNPG=$RUNPID
  while kill -0 "$RUNPID" 2>/dev/null; do
    sleep "$POLL" & SLPID=$!; wait "$SLPID" 2>/dev/null; SLPID=""
    n=$(nrows "$f"); m=$(gpu_mem)
    [ "$m" -gt "$tpeak" ] && tpeak=$m; [ "$m" -gt "$GPEAK" ] && GPEAK=$m
    [ "$n" -gt "$last_n" ] && { last_n=$n; last_t=$SECONDS; }
    if [ $(( SECONDS - last_t )) -gt "$wdT" ]; then   # a worker that died without OOM can leave the pool waiting forever
      log "ABORT watchdog $tag: no new row for $(( SECONDS - last_t ))s (> ${wdT}s = max(${WD_FACTOR} x est ${EST}s, ${WD_MIN}s)); runner stopped; ask the user"
      write_res; stop_runner; exit 44
    fi
  done
  wait "$RUNPID" 2>/dev/null; rc=$?; RUNPID=""
  kill -KILL -- "-$RUNPG" 2>/dev/null && log "note: killed stragglers left in the runner's process group"; RUNPG=""
  [ "$(gpu_mem)" -gt "$tpeak" ] && tpeak=$(gpu_mem); [ "$tpeak" -gt "$GPEAK" ] && GPEAK=$tpeak
  rss=$(awk -F: '/Maximum resident set size/{gsub(/ /,"",$2); print $2}' "$TIMEF" 2>/dev/null); rss=${rss:-n/a}
  [[ $rss =~ ^[0-9]+$ ]] && [ "$rss" -gt "$MAXRSS_KB" ] && MAXRSS_KB=$rss
  write_res
  log "runner $tag rc=$rc secs=$(( SECONDS - t0 )) rows=$(nrows "$f")/$want gpu_mem_peak=${tpeak}MiB (whole GPU incl. display) max_rss_kB=$rss (largest single process; /usr/bin/time -v)"
  [ $rc != 0 ] && { log "STOP: runner died rc=$rc (137 = killed by the memory limit; see $LOGDIR/$tag.err). Re-submit to resume."; exit 77; }
  RAN=$(( RAN + 1 ))
  post_check "$line" "$f"
done
[ $DRY = 1 ] && { log "DRY RUN done: nothing was run"; exit 0; }
log "gpu memory.used peak over the job: ${GPEAK} MiB (whole GPU incl. display / other processes)"
log "JOB FINISHED (wall ${SECONDS}s, ${#PLANLINES[@]} calls listed, $RAN run now). No result was printed."
