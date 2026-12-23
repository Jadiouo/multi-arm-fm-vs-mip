#!/bin/bash
# Chain submitter for the epoch-matched MIP experiment (docs/narm/tierB_addendum_4.md s6; MIP-E).
# THIS FILE WAS COPIED FROM docs/narm/narm_capmatch_chain.sh (last commit da0130e: `git log -1 --format=%h -- docs/narm/narm_capmatch_chain.sh`).
# Differences are ONLY: (1) calls files are docs/narm/calls/epoch_NAME.txt (was capmatch_NAME.txt); (2) default list N1:4500 N2:4500 N4:4500 N8:3000
# (was the six capmatch files); (3) default log dir <root>/.scratch/epoch_chain (was .scratch/capmatch_chain); (4) default CHAIN_MIN_AVAIL_GB is 11
# (was 16; addendum 4 s6: measured whole-job peak 7.5 GB upper estimate + 3 GB); (5) comments.  The job script is the SAME file as for the capmatch
# experiment (docs/narm/narm_capmatch_job.sh): its tag/out pairing accepts --out results/narm/capmatch_epoch because it starts with capmatch.
# Everything else (one gpujob at a time, memory wait outside the queue, yield to the user's programs, run cap, resume, exit codes, cgroup memory log) is unchanged.
# Submits ONE gpujob per calls file, waits until it has finished, then submits the next one, so that GPU jobs of other
# sessions can interleave in the shared queue.  It never changes the queue's slot count and prints no result numbers.
#
# usage: bash docs/narm/narm_epoch_chain.sh [--dry-run] [NAME:EST ...]
#   NAME:EST = calls file docs/narm/calls/epoch_NAME.txt and the expected seconds of ONE call in it (every file has exactly one call).
#   default list (addendum 4 s6): N1:4500 N2:4500 N4:4500 N8:3000
#   --dry-run  print the gpujob command of every file and exit; submits nothing.
# Each job is: gpujob systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0
#                env NARM_MIN_AVAIL_GB=11 NARM_MEM_WAIT_MIN=2 NARM_WD_FACTOR=1 bash docs/narm/narm_capmatch_job.sh <calls> <EST> --git-tag narm-frozen
#   NARM_WD_FACTOR=1: a call with no new row for max(EST, 600) s is stopped (rows normally appear about every 125 s), so a hung
#   worker pool blocks the single-slot queue for at most one EST instead of three.
# Before every submission the chain waits, OUTSIDE the queue, until available RAM is at least CHAIN_MIN_AVAIL_GB (11 = measured peak upper estimate
#   7.5 GB + 3 GB): a job that waits for memory inside the queue would hold the single GPU slot and block other sessions.  The job itself still
#   checks (NARM_MIN_AVAIL_GB, same value) but waits only 2 minutes (NARM_MEM_WAIT_MIN=2).
#   If memory stays short for CHAIN_PREMEM_MAX s (86400) the chain exits 90.
# Per job:
#   exit 0                      -> next file
#   exit 75 (low memory)        -> wait CHAIN_MEM_SLEEP s, submit the same file again (at most CHAIN_MEM_TRIES submissions)
#   exit 76 (wall cap)          -> submit the same file again; the runner resumes (at most CHAIN_RESUME_TRIES extra submissions)
#   RUNNING longer than CHAIN_RUN_CAP s (default 20700 = 5.75 h; the pre-authorised limit of one job is 6 h)
#                               -> gpujob kill, then submit the same file again to resume (counts as a resume try)
#   available RAM below CHAIN_YIELD_GB (4) for CHAIN_YIELD_POLLS (2) consecutive polls while the job is RUNNING
#                               -> "yield": gpujob kill (our job gives memory back to the user's programs), wait in wait_mem
#                                  OUTSIDE the queue until RAM is back, then submit the same file again (the runner resumes).  A yield
#                                  uses neither a resume try nor a memory try; at most CHAIN_YIELD_TRIES (6) yields per file.  If the
#                                  job had already finished (wait returns 0) when it was stopped, it counts as done.  Polls whose
#                                  reading is not a number are skipped and not counted.
#   any other exit code         -> stop the chain with that code (41 row/pair check, 44 watchdog, 77 runner died, 2 preflight, ...)
# Exit codes of the chain: 0 all files done | the job's code on a hard failure | 90 memory tries used up | 91 resume tries used up
#   | 92 could not submit or lost track of a job
#   | 93 yield tries used up (memory was short while the job ran, more than CHAIN_YIELD_TRIES times for one file).
# The "submitted" log line carries the available GB at that moment and the "finished" line ends with min_avail_while_running=<n>GB
#   (lowest reading seen during RUNNING polls, NA if none); these are log-only and do not affect the flow.
# The "finished" line also ends with job_mem_peak=<n>MiB job_anon_max=<n>MiB (NA if nothing could be read; log-only, no effect on the flow).
#   While the job is RUNNING, every poll reads the memory cgroup of the job's systemd scope (run-*.scope; the pid comes from
#   `tsp -p <id>` or, failing that, from pgrep on the calls file, and is accepted only if its cgroup name matches run-*.scope).
#   job_mem_peak = the largest of memory.peak and every memory.current seen: memory charged to the whole scope (main process plus
#   workers), INCLUDING reclaimable file cache.  job_anon_max = the largest anonymous memory (memory.stat "anon", not reclaimable)
#   seen at a poll; it is sampled every CHAIN_POLL s, so a short spike between two polls can be missed.
# Log: .scratch/epoch_chain/chain.log (and the tail of every job's output as job_<id>.txt); stdout carries the same lines.
# Overrides (tests): GPUJOB (gpujob), CHAIN_STATE_CMD (prints running|queued|finished for a job id), CHAIN_POLL (60), CHAIN_RUN_CAP,
#   CHAIN_MEM_SLEEP (1800), CHAIN_MEM_TRIES (8), CHAIN_RESUME_TRIES (3), CHAIN_LOGDIR, CHAIN_MIN_AVAIL_GB (11), CHAIN_PREMEM_POLL (300),
#   CHAIN_PREMEM_MAX (86400), CHAIN_AVAIL_CMD (prints available GB),
#   CHAIN_YIELD_GB (4), CHAIN_YIELD_POLLS (2), CHAIN_YIELD_TRIES (6),
#   CHAIN_JOBMEM_CMD (called as "$CHAIN_JOBMEM_CMD <id> <calls>", prints "<current_MiB> <peak_MiB> <anon_MiB>" instead of the cgroup read).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)                      # this file lives in <root>/docs/narm/
cd "$ROOT" || exit 2
GPUJOB=${GPUJOB:-gpujob}
POLL=${CHAIN_POLL:-60}; RUN_CAP=${CHAIN_RUN_CAP:-20700}
MEM_SLEEP=${CHAIN_MEM_SLEEP:-1800}; MEM_TRIES=${CHAIN_MEM_TRIES:-8}; RESUME_TRIES=${CHAIN_RESUME_TRIES:-3}
LOGDIR=${CHAIN_LOGDIR:-$ROOT/.scratch/epoch_chain}
MIN_AVAIL=${CHAIN_MIN_AVAIL_GB:-11}; PRE_POLL=${CHAIN_PREMEM_POLL:-300}; PRE_MAX=${CHAIN_PREMEM_MAX:-86400}
YIELD_GB=${CHAIN_YIELD_GB:-4}; YIELD_POLLS=${CHAIN_YIELD_POLLS:-2}; YIELD_TRIES=${CHAIN_YIELD_TRIES:-6}

DRY=0; LIST=()
for a in "$@"; do case $a in --dry-run) DRY=1;; *:*) LIST+=("$a");; *) echo "bad arg $a"; exit 2;; esac; done
[ ${#LIST[@]} -gt 0 ] || LIST=(N1:4500 N2:4500 N4:4500 N8:3000)

job_cmd() { # $1 calls file, $2 est
  echo "systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 env NARM_MIN_AVAIL_GB=$MIN_AVAIL NARM_MEM_WAIT_MIN=2 NARM_WD_FACTOR=1 bash docs/narm/narm_capmatch_job.sh $1 $2 --git-tag narm-frozen"
}
for item in "${LIST[@]}"; do
  name=${item%%:*}; est=${item##*:}
  [ -f "docs/narm/calls/epoch_$name.txt" ] || { echo "calls file docs/narm/calls/epoch_$name.txt missing"; exit 2; }
  [[ "$est" =~ ^[0-9]+$ ]] && [ "$est" -gt 0 ] || { echo "bad EST in $item"; exit 2; }
done
if [ $DRY = 1 ]; then
  for item in "${LIST[@]}"; do echo "DRY: $GPUJOB $(job_cmd "docs/narm/calls/epoch_${item%%:*}.txt" "${item##*:}")"; done
  exit 0
fi

mkdir -p "$LOGDIR"
log() { echo "$(date '+%m-%d %T') $*" | tee -a "$LOGDIR/chain.log"; }
state() {
  if [ -n "${CHAIN_STATE_CMD:-}" ]; then $CHAIN_STATE_CMD "$1"; else TS_SOCKET="/tmp/gpujob-$(id -u).socket" tsp -s "$1" 2>/dev/null; fi
}

avail_gb() { if [ -n "${CHAIN_AVAIL_CMD:-}" ]; then $CHAIN_AVAIL_CMD; else free -g | awk '/Mem:/{print $7}'; fi; }
job_mem() { # $1 job id, $2 calls file: print "<current_MiB> <peak_MiB> <anon_MiB>", or nothing if it cannot be read (log-only)
  local id=$1 calls=$2 pid cg dir cur pk an
  if [ -n "${CHAIN_JOBMEM_CMD:-}" ]; then $CHAIN_JOBMEM_CMD "$id" "$calls" 2>/dev/null; return; fi
  for pid in $(TS_SOCKET="/tmp/gpujob-$(id -u).socket" tsp -p "$id" 2>/dev/null) $(pgrep -f "narm_capmatch_job.sh $calls" 2>/dev/null); do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    cg=$(sed -n 's/^0:://p' "/proc/$pid/cgroup" 2>/dev/null | head -1)
    [[ "${cg##*/}" =~ ^run-.*\.scope$ ]] || continue          # only the job's own systemd scope, never another cgroup
    dir="/sys/fs/cgroup$cg"
    cur=$(cat "$dir/memory.current" 2>/dev/null) || continue
    pk=$(cat "$dir/memory.peak" 2>/dev/null) || pk=$cur
    an=$(awk '$1=="anon"{print $2}' "$dir/memory.stat" 2>/dev/null)
    [[ "$cur" =~ ^[0-9]+$ && "$pk" =~ ^[0-9]+$ && "$an" =~ ^[0-9]+$ ]] || continue
    echo "$(( cur / 1048576 )) $(( pk / 1048576 )) $(( an / 1048576 ))"; return 0
  done
  return 1
}
wait_mem() { # wait OUTSIDE the queue until available RAM >= MIN_AVAIL GB, so a waiting job never holds the single GPU slot
  local t0=$SECONDS last=-999999 a
  while :; do
    a=$(avail_gb); [[ "$a" =~ ^[0-9]+$ ]] || a=0
    [ "$a" -ge "$MIN_AVAIL" ] && return 0
    if [ $(( SECONDS - t0 )) -gt "$PRE_MAX" ]; then log "available memory stayed below ${MIN_AVAIL} GB for more than ${PRE_MAX}s, giving up"; exit 90; fi
    if [ $(( SECONDS - last )) -ge 1800 ]; then log "waiting for memory before submitting $1: ${a} GB available, need ${MIN_AVAIL} GB (nothing is in the GPU queue)"; last=$SECONDS; fi
    sleep "$PRE_POLL"
  done
}
log "chain start: ${LIST[*]}"
for item in "${LIST[@]}"; do
  name=${item%%:*}; est=${item##*:}; calls="docs/narm/calls/epoch_$name.txt"
  mem_n=0; res_n=0; yield_n=0
  while :; do
    wait_mem "$name"
    out=$($GPUJOB $(job_cmd "$calls" "$est") 2>&1)
    id=$(echo "$out" | grep -o '#[0-9]\+' | head -1 | tr -d '#')
    [ -n "$id" ] || { log "could not submit $name: $out"; exit 92; }
    log "submitted $name as #$id (est ${est}s per call, available $(avail_gb) GB now)"
    run_start=""; killed=0; unknown=0; low_n=0; min_av=; jm_cur=-1; jm_peak=-1; jm_anon=-1
    while :; do
      st=$(state "$id")
      case $st in
        finished) break ;;
        running)
          unknown=0
          if [ -z "$run_start" ]; then run_start=$SECONDS; log "#$id ($name) running"; fi
          if [ $killed = 0 ] && [ $(( SECONDS - run_start )) -gt "$RUN_CAP" ]; then
            log "#$id ($name) has run for more than ${RUN_CAP}s: stopping it (the runner resumes on the next submission)"
            $GPUJOB kill "$id" > /dev/null 2>&1; killed=1
          fi
          a=$(avail_gb)
          if [[ "$a" =~ ^[0-9]+$ ]]; then
            if [ -z "$min_av" ] || [ "$a" -lt "$min_av" ]; then min_av=$a; fi
            if [ "$a" -lt "$YIELD_GB" ]; then low_n=$(( low_n + 1 )); else low_n=0; fi
            if [ $killed = 0 ] && [ $low_n -ge "$YIELD_POLLS" ]; then
              log "#$id ($name): only ${a} GB available (below ${YIELD_GB} GB) for $low_n polls in a row: stopping our job to give the memory back to your programs; it will be submitted again once memory is back"
              $GPUJOB kill "$id" > /dev/null 2>&1; killed=2
            fi
          fi
          jm=$(job_mem "$id" "$calls" 2>/dev/null)             # log-only: never affects the flow
          if [[ "$jm" =~ ^[0-9]+\ [0-9]+\ [0-9]+$ ]]; then
            read -r jc jp ja <<< "$jm"; jc=$((10#$jc)); jp=$((10#$jp)); ja=$((10#$ja))
            [ "$jc" -gt "$jm_cur" ] && jm_cur=$jc; [ "$jp" -gt "$jm_peak" ] && jm_peak=$jp; [ "$ja" -gt "$jm_anon" ] && jm_anon=$ja
          fi ;;
        queued) unknown=0 ;;
        *) unknown=$(( unknown + 1 ))
           if [ $unknown -ge 30 ]; then log "lost track of #$id ($name): state '$st' for $unknown polls"; exit 92; fi ;;
      esac
      sleep "$POLL"
    done
    $GPUJOB wait "$id" > "$LOGDIR/job_$id.txt" 2>&1; rc=$?
    jm_pk=$jm_peak; [ "$jm_cur" -gt "$jm_pk" ] && jm_pk=$jm_cur
    if [ "$jm_pk" -ge 0 ] && [ "$jm_anon" -ge 0 ]; then jm_txt="job_mem_peak=${jm_pk}MiB job_anon_max=${jm_anon}MiB"; else jm_txt="job_mem_peak=NA job_anon_max=NA"; fi
    log "#$id ($name) finished rc=$rc killed_by_chain=$killed min_avail_while_running=${min_av:-NA}${min_av:+GB} $jm_txt"
    if [ $killed = 1 ]; then rc=76; fi
    if [ $killed = 2 ] && [ "$rc" -ne 0 ]; then
      yield_n=$(( yield_n + 1 ))
      if [ $yield_n -gt "$YIELD_TRIES" ]; then log "$name: yielded to memory pressure $YIELD_TRIES times and still not done, giving up"; exit 93; fi
      log "$name: yielded; will wait for memory outside the queue and submit the same file again ($yield_n/$YIELD_TRIES)"
      continue
    fi
    case $rc in
      0) break ;;
      75) mem_n=$(( mem_n + 1 ))
          if [ $mem_n -ge "$MEM_TRIES" ]; then log "$name: low memory $mem_n times, giving up"; exit 90; fi
          log "$name: low memory; sleeping ${MEM_SLEEP}s before submitting again ($mem_n/$MEM_TRIES)"; sleep "$MEM_SLEEP" ;;
      76) res_n=$(( res_n + 1 ))
          if [ $res_n -gt "$RESUME_TRIES" ]; then log "$name: resumed $RESUME_TRIES times and still not done, giving up"; exit 91; fi
          log "$name: submitting again to resume ($res_n/$RESUME_TRIES)" ;;
      *) log "$name: hard failure rc=$rc; chain stops (see $LOGDIR/job_$id.txt)"; exit "$rc" ;;
    esac
  done
done
log "CHAIN FINISHED: all files done (no result printed)"
exit 0
