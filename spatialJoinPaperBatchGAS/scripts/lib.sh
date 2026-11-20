# Helpers for the experiment scripts. Source config.sh first.

# Start every experiment from the default configuration: configs set their
# own RTSJ_* overrides explicitly.
unset $(env | grep -o '^RTSJ_[A-Z0-9_]*')

# The machine constants of this GPU (config.sh, calibrate.sh) are part of the
# default configuration. Without them the binary would silently use the
# RTX 4090 constants, so stop unless calibrating (CALIBRATING=1) or told to
# (DEFAULT_CONSTANTS=1).
if [ -f "$MACHINE_CONSTANTS" ]; then
  source "$MACHINE_CONSTANTS"
elif [ "${CALIBRATING:-0}" != 1 ] && [ "${DEFAULT_CONSTANTS:-0}" != 1 ]; then
  echo "no machine constants for GPU '$GPU' ($MACHINE_CONSTANTS): run ./calibrate.sh first," \
       "or set DEFAULT_CONSTANTS=1 to use the RTX 4090 defaults"
  exit 1
fi

# run <log> <timeout_s> <cmd...>
# Runs one job in <log>'s folder (our binary writes pair CSVs to the working
# directory), samples GPU memory every 50 ms into <log>.mem, and appends
# "#RUN rc=.. wall=.. gpu_idle_MiB=.. gpu_peak_MiB=.." to <log>. A log that
# already has that line is skipped, so an interrupted script can be rerun.
run() {
  local log=$1 to=$2; shift 2
  [ -s "$log" ] && grep -q "^#RUN rc=" "$log" && return 0
  mkdir -p "$(dirname "$log")"
  local wd="$(dirname "$log")/cwd_$(basename "$log" .log)"; mkdir -p "$wd"
  local idle=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > "$log.mem" 2>/dev/null &
  local smi=$!
  local t0=$(date +%s.%N)
  ( cd "$wd" && echo "#CMD env: $(env | grep '^RTSJ_' | tr '\n' ' ') cmd: $*" && /usr/bin/time -v timeout "$to" "$@" ) > "$log" 2>&1
  local rc=$?
  kill $smi 2>/dev/null; wait $smi 2>/dev/null
  local peak=$(sort -n "$log.mem" | tail -1)
  echo "#RUN rc=$rc wall=$(echo "$(date +%s.%N) - $t0" | bc) gpu_idle_MiB=$idle gpu_peak_MiB=$peak" >> "$log"
  echo "$(date +%T) $(basename "$log") rc=$rc peak=${peak}MiB"
}

# Waits (up to IDLE_WAIT seconds, default 300) until no other process uses the
# GPU and the 1-minute load average is at most 2, since both distort timings;
# the load average lags, so a just-finished job of our own also reads as busy
# for a while. Exits if the machine stays busy. FORCE=1 skips the check.
require_idle_machine() {
  [ "${FORCE:-0}" = 1 ] && return 0
  local waited=0 others load
  while :; do
    others=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    load=$(cut -d' ' -f1 /proc/loadavg)
    [ -z "$others" ] && [ "$(python3 -c "print(int($load > 2))")" = 0 ] && return 0
    [ $waited -ge ${IDLE_WAIT:-300} ] && break
    sleep 10; waited=$((waited + 10))
  done
  echo "machine busy for ${IDLE_WAIT:-300} s (load $load), not starting; set FORCE=1 to run anyway"
  [ -n "$others" ] && echo "GPU processes:" && echo "$others"
  ps -eo pid,pcpu,etime,args --sort=-pcpu | head -5
  exit 1
}

# require <path>... : exits with a hint if an input is missing.
require() {
  for p in "$@"; do
    [ -e "$p" ] || { echo "missing: $p (see scripts/README.md, prepare_data.sh)"; exit 1; }
  done
}
