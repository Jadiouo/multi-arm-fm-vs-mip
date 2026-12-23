#!/bin/bash
# diag34 gpujob body (docs/ANALYSIS_PLAN_diag34.md s8).  Submit as ONE gpujob per wave (never run directly, never started before the plan tag exists):
#   gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 bash scripts/diag34_job.sh w01      # Wave 0 + Wave 1
#   gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 bash scripts/diag34_job.sh w2       # Wave 2 (machine gate decides the arms)
# usage: bash scripts/diag34_job.sh w01|w2 [--dry-run] [--arms A,B,...]   (--arms only together with --dry-run, w2: stands in for the gate)
# --dry-run prints every command it would run and runs no runner / gate / GPU work; preflight results are printed, not enforced.
# Order of w01: preflight -> Wave 0 (8 reproduction cells; stop on any difference) -> 2 GPU health cells (width x4, steps x3; stop if loss not finite or > 2x baseline)
#   -> Wave 1 arms A1, R1, C34, W34, S34, then DDPM-v A1v, R1v (descriptive).  Before every arm: free memory >= 8G (wait <= 30 min, else clean exit 75),
#   cumulative wall <= 5.5 h (else clean exit 76).  Every runner call is followed by a row check (rows, fields, seed map, sha, git_dirty, expert).
#   Resumable: the runner skips finished cells; finished tags are skipped.  The runner stdout (which contains success rates) goes to /dev/null: this job NEVER prints success.
#   w2 additionally: re-runs ONE reproduction cell first (dg34_repro2_FlowMatching, plan s8.1), and writes results/diag34/wave2_done.json when it finishes
#   (which gate-approved arms ran / were skipped by the cap).  A TERM/INT (gpujob kill) stops the runner too (trap) - no orphan GPU process; re-submit resumes.
#   A watchdog stops the runner when no new row appeared for max(3 x the timing bound, 10 min).  The job logs the GPU memory.used peak (whole GPU incl. display).
# Exit codes: 0 done | 2 preflight | 40 timing guard | 41 row check | 42 reproduction differs (N3) | 43 health cell failed | 44 watchdog (no new row) | 50 gate N3
#             | 75 memory wait | 76 wall cap | 77 runner died | 143 TERM/INT
# Test-only environment knobs (defaults are the protocol values): DG34_POLL (30 s poll), DG34_WD_FACTOR (3), DG34_WD_MIN (600 s).
set -u
cd "$(dirname "$0")/.." || exit 2
ROOT=$(pwd)
JOB=${1:-}; shift
DRY=0; ARMS_OVERRIDE=""
while [ $# -gt 0 ]; do case $1 in --dry-run) DRY=1;; --arms) ARMS_OVERRIDE=$2; shift;; *) echo "bad arg $1"; exit 2;; esac; shift; done
case $JOB in w01|w2) ;; *) echo "usage: $0 w01|w2 [--dry-run] [--arms LIST]"; exit 2;; esac
[ -n "$ARMS_OVERRIDE" ] && { [ $DRY = 1 ] && [ $JOB = w2 ] || { echo "--arms only with w2 --dry-run"; exit 2; }; }

PY=${PY:-$ROOT/.venv-gpu/bin/python}          # runner interpreter (GPU)
APY=${APY:-$ROOT/.venv/bin/python}            # helper interpreter (CPU scripts, never prints success)
RUNNER=${RUNNER:-$ROOT/.claude/worktrees/diag34/scripts/run_s1.py}
RDIR=$(cd "$(dirname "$RUNNER")/.." 2>/dev/null && pwd)
OUT=$ROOT/results/diag34
LOGDIR=$ROOT/.scratch/diag34_logs; mkdir -p "$LOGDIR"
LOG=$LOGDIR/job_$JOB.log
COMMON="--train_base 140000 --eval_base 140500 --T 60 --bar_half 0.16 --device cuda --workers 2 --mmd"
WALL_CAP=19800            # 5.5 h
W2_CAP=7200               # Wave 2 admission cap (expected wall), plan s2.4
POLL=${DG34_POLL:-30}; WD_FACTOR=${DG34_WD_FACTOR:-3}; WD_MIN=${DG34_WD_MIN:-600}
REPRO2=dg34_repro2_FlowMatching
SKIPPED=""; GATE_RUN=""
GPEAK=0                   # max GPU memory.used (MiB, whole GPU incl. display / other processes) seen at any poll
log() { echo "$(date +%T) [${SECONDS}s] $*" | tee -a "$LOG"; }
nrows() { local f=$1; [ -f "$f" ] && wc -l < "$f" || echo 0; }
pre() { # preflight item: print result; abort unless dry-run
  if [ "$2" = ok ]; then log "preflight ok: $1"; else log "preflight FAIL: $1"; [ $DRY = 1 ] || exit 2; fi; }

RUNPID=""; SLPID=""
on_term() { [ -n "$SLPID" ] && kill "$SLPID" 2>/dev/null; if [ -n "$RUNPID" ]; then kill "$RUNPID" 2>/dev/null; wait "$RUNPID" 2>/dev/null; fi
  log "TERM/INT: runner stopped; re-submit to resume"; exit 143; }
trap on_term TERM INT
gpu_mem() { local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '); [[ $m =~ ^[0-9]+$ ]] && echo "$m" || echo 0; }

# ---------------------------------------------------------------- preflight
TAGSHA=$(git rev-parse -q --verify analysis-plan-diag34^{commit} 2>/dev/null)
[ -n "$TAGSHA" ] && pre "tag analysis-plan-diag34 -> ${TAGSHA:0:9}" ok || pre "tag analysis-plan-diag34 exists" no
[ -f "$RUNNER" ] && pre "runner $RUNNER" ok || pre "runner $RUNNER exists (git worktree add .claude/worktrees/diag34 -b diag34 analysis-plan-diag34)" no
RSHA=""; [ -n "$RDIR" ] && RSHA=$(git -C "$RDIR" rev-parse HEAD 2>/dev/null)
[ -n "$RSHA" ] && [ "$RSHA" = "$TAGSHA" ] && pre "runner tree HEAD == tag commit" ok || pre "runner tree HEAD (${RSHA:0:9}) == tag commit (${TAGSHA:0:9})" no
[ -z "$(git -C "$RDIR" status --porcelain --untracked-files=normal -- dpm scripts tests data pyproject.toml 2>/dev/null)" ] && [ -n "$RSHA" ] && pre "runner tree clean" ok || pre "runner tree clean (git_dirty must be False in every row)" no
# the main tree's scripts and the plan must equal the tag (plan s10.3): the rows claim the tag's sha, so the code that sets their parameters may not differ
PINNED="scripts/diag34_job.sh scripts/diag34_gate.py scripts/diag34_arms.py scripts/diag34_repro_check.py scripts/analyze_diag34.py scripts/analyze_s1a.py"
{ [ -n "$TAGSHA" ] && git diff --quiet "$TAGSHA" -- $PINNED docs/ANALYSIS_PLAN_diag34.md 2>/dev/null; } && pre "main tree scripts + plan == tag" ok || pre "main tree scripts + plan == tag (git diff $TAGSHA -- $PINNED docs/ANALYSIS_PLAN_diag34.md must be empty)" no
[ -x "$PY" ] && pre "python $PY" ok || pre "python $PY" no
$APY scripts/diag34_arms.py assert-sigma --calib "$ROOT/.scratch/diag34_calib.json" > /dev/null 2>&1 && pre "sigma constants == scripts/diag34_calib.py output (.scratch/diag34_calib.json)" ok || pre "sigma constants == calibration output (run scripts/diag34_calib.py first)" no
log "nvidia-smi memory.used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)"; GPEAK=$(gpu_mem)
S1SUM_BEFORE=$(find "$ROOT/results/s1" -type f -printf '%p %s\n' 2>/dev/null | sort | md5sum | cut -c1-12)
log "job=$JOB dry=$DRY runner_sha=${RSHA:0:9} results/s1 listing checksum=$S1SUM_BEFORE"

write_done() { # w2 finished: record which gate-approved arms ran and which the cap skipped (plan s2.4; the analysis tells the reasons apart with it)
  [ $DRY = 1 ] && return 0
  local ran="" a; for a in ${GATE_RUN//,/ }; do case ",$SKIPPED," in *",$a,"*) ;; *) ran="$ran,$a";; esac; done
  $APY scripts/diag34_arms.py done --ran "${ran#,}" --skipped "${SKIPPED#,}" --sha "$RSHA" 2>&1 | tee -a "$LOG"; }
wait_mem() { # available >= 8G before every arm; wait at most 30 min, then exit cleanly (resumable)
  [ $DRY = 1 ] && { log "DRY: would wait until free -g available >= 8 (max 30 min, else exit 75)"; return 0; }
  for i in $(seq 0 30); do avail=$(free -g | awk '/^Mem:/{print $7}'); [ "$avail" -ge 8 ] && return 0; log "wait mem ${avail}G ($i/30 min)"; sleep 60; done
  log "STOP: available memory < 8G for 30 min. Clean exit; re-submit the same job to resume."; exit 75; }
wall_guard() { [ $DRY = 1 ] && return 0; [ $SECONDS -gt $WALL_CAP ] && { log "STOP: cumulative wall > 5.5 h. Clean exit; re-submit to resume."; exit 76; }; return 0; }
gpu_has_tag() { local tag=$1 p pp; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do pp=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' '); { tr '\0' ' ' < /proc/$p/cmdline; tr '\0' ' ' < /proc/$pp/cmdline; } 2>/dev/null | grep -q -- "--tag $tag " && return 0; done; return 1; }

post_check() { # row check / health check of a finished tag; also run when a complete tag is skipped on re-submit, so a failed check cannot be bypassed by re-submitting
  local kind=$1 tag=$2
  if [ "$kind" = health ]; then $APY scripts/diag34_arms.py health --tag "$tag" 2>&1 | tee -a "$LOG" ; [ "${PIPESTATUS[0]}" = 0 ] || { log "ABORT health cell failed $tag (final_loss not finite / > 2x baseline / row check): ask the user"; exit 43; }
  else $APY scripts/diag34_arms.py check --tag "$tag" --sha "$RSHA" 2>&1 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { log "ABORT row check failed $tag"; exit 41; }; fi
}

run_call() { # one runner call (one tag = one method): kind tag method outsub links nds ss seeds rows args arm
  local kind=$1 tag=$2 meth=$3 outsub=$4 links=$5 nds=$6 ss=$7 seeds=$8 want=$9 args=${10} arm=${11}
  local odir=$OUT${outsub:+/$outsub} f; f=$odir/$tag.jsonl
  local cmd=( "$PY" "$RUNNER" --tag "$tag" --methods "$meth" $args $COMMON --out "$odir" --links "$links" --n_demos "$nds" --seeds "$seeds" --seed_start "$ss" )
  if [ "$(nrows "$f")" -ge "$want" ]; then log "skip $tag (complete: $(nrows "$f")/$want rows)"; [ $DRY = 1 ] || post_check "$kind" "$tag"; return 0; fi
  wall_guard; wait_mem
  if [ $DRY = 1 ]; then
    log "DRY: [$kind] ${cmd[*]} > /dev/null 2> $LOGDIR/$tag.err"
    local chk=check; [ "$kind" = health ] && chk=health
    log "DRY: then: $APY scripts/diag34_arms.py $chk --tag $tag --sha <runner sha> (expect rows=$want); timing bound (arms only): $($APY scripts/diag34_arms.py bound --tag "$tag") s/cell"
    return 0
  fi
  local tmax=$(( 21600 - SECONDS - 120 )); [ $tmax -lt 300 ] && { log "STOP: no time left before the 6 h limit"; exit 76; }
  local base; base=$(nrows "$f"); local t0=$SECONDS timing_done=0 health_done=0 tpeak=0 last_n last_t wdT
  last_n=$base; last_t=$SECONDS
  wdT=$(awk -v b="$($APY scripts/diag34_arms.py bound --tag "$tag")" -v f="$WD_FACTOR" -v mn="$WD_MIN" 'BEGIN{t=b*f; if (t<mn) t=mn; print int(t)}')
  local hT=480                                                          # health check time: 8 min, or 1.2 x the per-cell timing bound for slow arms (so a slow first cell is not mistaken for a hang)
  if [ "$kind" = arm ]; then hT=$(awk -v b="$($APY scripts/diag34_arms.py bound --tag "$tag")" 'BEGIN{t=b*1.2; if (t<480) t=480; print int(t)}'); fi
  log "start $tag ($kind) want=$want have=$base"
  timeout -k 60 $tmax "${cmd[@]}" > /dev/null 2> "$LOGDIR/$tag.err" &
  local pid=$!; RUNPID=$pid
  while kill -0 $pid 2>/dev/null; do
    sleep "$POLL" & SLPID=$!; wait $SLPID 2>/dev/null; SLPID=""
    local n m; n=$(nrows "$f"); m=$(gpu_mem)
    [ "$m" -gt "$tpeak" ] && tpeak=$m; [ "$m" -gt "$GPEAK" ] && GPEAK=$m
    if [ "$n" -gt "$last_n" ]; then last_n=$n; last_t=$SECONDS; fi
    if [ $(( SECONDS - last_t )) -gt "$wdT" ]; then   # watchdog: a worker that died without OOM can leave the pool waiting until the 6 h timeout
      log "ABORT watchdog $tag: no new row for $(( SECONDS - last_t ))s (> $wdT s = max(${WD_FACTOR} x timing bound, ${WD_MIN} s)); stopping the runner; ask the user"
      kill $pid 2>/dev/null; wait $pid 2>/dev/null; RUNPID=""; exit 44
    fi
    if [ $health_done = 0 ] && [ $(( SECONDS - t0 )) -ge $hT ]; then   # health check after <= 8 min (hT): rows grew and the tag's python is on the GPU
      health_done=1; gpu_has_tag "$tag" && gp=1 || gp=0
      log "health $tag rows $base -> $n gpu_proc=$gp gpu_mem=${m}MiB"
      if [ "$n" -le "$base" ] || [ $gp = 0 ]; then log "ABORT health check failed $tag"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; RUNPID=""; exit 41; fi
    fi
    if [ $timing_done = 0 ] && [ $(( n - base )) -ge 8 ] && [ "$kind" = arm ]; then   # timing guard: mean secs of the first 8 rows <= 1.5 x upper bound (plan s7)
      timing_done=1
      read -r _ mean < <($APY scripts/diag34_arms.py rowstat --tag "$tag"); bound=$($APY scripts/diag34_arms.py bound --tag "$tag")
      log "timing $tag mean_first8=${mean}s bound=${bound}s gpu_mem=${m}MiB"
      if awk -v m="$mean" -v b="$bound" 'BEGIN{exit !(m!="-" && m+0>b+0)}'; then log "ABORT timing guard $tag (mean > 1.5 x upper bound); ask the user"; kill $pid 2>/dev/null; wait $pid 2>/dev/null; RUNPID=""; exit 40; fi
    fi
  done
  wait $pid; local rc=$?; RUNPID=""
  log "runner $tag rc=$rc secs=$(( SECONDS - t0 )) rows=$(nrows "$f") gpu_mem_peak=${tpeak}MiB (whole GPU incl. display; job max ${GPEAK}MiB)"
  [ $rc = 124 ] && { log "STOP: 6 h timeout reached inside $tag. Clean exit; re-submit to resume."; exit 76; }
  [ $rc != 0 ] && { log "STOP: runner died rc=$rc (137 = killed by the memory limit; see $LOGDIR/$tag.err). Re-submit to resume."; exit 77; }
  post_check "$kind" "$tag"
}

# ---------------------------------------------------------------- run the plan
if [ $JOB = w01 ]; then
  mapfile -t LINES < <($APY scripts/diag34_arms.py plan --job w01)
else
  if [ $DRY = 1 ]; then GATE_RUN=$ARMS_OVERRIDE; log "DRY: gate not evaluated; --arms stands in: ${GATE_RUN:-<none>}"
  else
    [ -f "$OUT/wave2_done.json" ] && { log "w2 already finished (results/diag34/wave2_done.json exists). Nothing to do."; exit 0; }
    $APY scripts/diag34_repro_check.py > /dev/null 2>&1 || { log "ABORT reproduction check does not pass (N3)"; exit 42; }
    GATE=$($APY scripts/diag34_gate.py --write "$OUT/gate_wave2.json") || { log "ABORT gate: Wave 1 / reproduction integrity failed (N3)"; exit 50; }
    log "gate: $(echo "$GATE" | tr '\n' ' ')"
    GATE_RUN=$(echo "$GATE" | awk '$1=="RUN"{print $2}'); [ "$GATE_RUN" = "-" ] && GATE_RUN=""
  fi
  [ -z "$GATE_RUN" ] && { log "gate: no Wave 2 arm to run. Done."; write_done; exit 0; }
  mapfile -t LINES < <($APY scripts/diag34_arms.py plan --job w2 --arms "$GATE_RUN")
fi
W2START=$SECONDS; cur=""; skip=0; repro_checked=0; SKIPPED=""
for l in "${LINES[@]}"; do
  IFS='|' read -r kind tag meth outsub links nds ss seeds want args arm <<< "$l"
  if [ $JOB = w01 ] && [ "$kind" = health ] && [ $repro_checked = 0 ]; then   # all 8 reproduction cells must agree before anything else
    if [ $DRY = 1 ]; then log "DRY: $APY scripts/diag34_repro_check.py  (exit != 0 -> N3, stop with exit 42)"
    else $APY scripts/diag34_repro_check.py > "$LOGDIR/repro_check.out" 2>&1 || { log "ABORT reproduction differs (N3); fields in $LOGDIR/repro_check.out; ask the user"; exit 42; }; log "reproduction check passed"; fi
    repro_checked=1
  fi
  if [ $JOB = w2 ] && [ "$kind" = arm ] && [ "$arm" != "$cur" ]; then      # Wave 2 admission by expected wall (plan s2.4)
    cur=$arm; skip=0; w=$($APY scripts/diag34_arms.py wall --arm "$arm")
    if awk -v e=$(( SECONDS - W2START )) -v w="$w" -v c=$W2_CAP 'BEGIN{exit !(e + w*3600 > c)}'; then skip=1; SKIPPED="$SKIPPED,$arm"; log "SKIP $arm: elapsed $(( SECONDS - W2START ))s + expected ${w}h wall > 2 h cap (reported as not run)"; fi
  fi
  [ $skip = 1 ] && continue
  run_call "$kind" "$tag" "$meth" "$outsub" "$links" "$nds" "$ss" "$seeds" "$want" "$args" "$arm"
  if [ "$tag" = "$REPRO2" ]; then                                           # w2 start: the re-run cell must equal the baseline row (plan s8.1)
    if [ $DRY = 1 ]; then log "DRY: $APY scripts/diag34_repro_check.py --w2  (exit != 0 -> N3, stop with exit 42)"
    else $APY scripts/diag34_repro_check.py --w2 > "$LOGDIR/repro2_check.out" 2>&1 || { log "ABORT w2-start reproduction differs (N3); fields in $LOGDIR/repro2_check.out; ask the user"; exit 42; }; log "w2-start reproduction check passed"; fi
  fi
done
[ $JOB = w01 ] && [ $repro_checked = 0 ] && log "note: no health cell in plan"
[ $JOB = w2 ] && write_done
S1SUM_AFTER=$(find "$ROOT/results/s1" -type f -printf '%p %s\n' 2>/dev/null | sort | md5sum | cut -c1-12)
log "results/s1 listing checksum before=$S1SUM_BEFORE after=$S1SUM_AFTER $([ "$S1SUM_BEFORE" = "$S1SUM_AFTER" ] && echo unchanged || echo 'CHANGED (another session may have written there; check by hand, plan s8.5a)')"
log "gpu memory.used peak over the job: ${GPEAK} MiB (whole GPU incl. display; plan s7 claims the job's own use <= 10 GB)"
log "JOB $JOB FINISHED (wall ${SECONDS}s). No result was printed."
