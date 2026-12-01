#!/bin/bash
# Machine constants of the capacity model (Sec. calibration), once per GPU.
# Run it first on a new machine: every other script loads the constants file
# it writes ($MACHINE_CONSTANTS, default machine/<gpu>.sh).
#   u1  60,000 spheres of 128 triangles (calibration/calib_spheres.py, seed 11),
#       shared capacity K = 1 .. 60,000, insert one sphere after an untimed
#       warm-up insertion -> c', d' (update), b1 (build)
#   u3  200+200 spheres of 49,920 triangles, 72 pieces each
#       (calibration/calib_bigspheres.py, seed 23), owned capacity K = 1 .. 64,
#       same protocol -> e (reported in the paper, not used by the code)
# Fixed capacities throughout, so the constants being calibrated are not used.
# About 15 minutes with CALIB_REPS=5.
#
# Logs:  $RESULTS/calibration/logs/{u1,u3}_K<K>_r<rep>.log
# Fit:   tools/fit_constants.py (run here) -> $RESULTS/calibration/constants.sh,
#        copied to $MACHINE_CONSTANTS (an existing file is kept as .bak)
CALIBRATING=1
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
X=$RESULTS/calibration; L=$X/logs; C=$DATA/calib
REPS=${CALIB_REPS:-5}
require "$BIN"
[ -d "$C/u1" ] || python3 "$ROOT/calibration/calib_spheres.py" "$C/u1" 60000 0.3 100 11
[ -d "$C/u3" ] || python3 "$ROOT/calibration/calib_bigspheres.py" "$C/u3" 200 128 196 1.5 30 23
require_idle_machine
echo "GPU: $GPU -> $MACHINE_CONSTANTS"
for r in $(seq 1 $REPS); do
  for k in 1 2 4 8 16 32 64 128 256 1024 4096 16384 60000; do
    run $L/u1_K${k}_r$r.log 1800 env RTSJ_BATCH_CAPACITY_A=$k RTSJ_UPDATE_WARMUP=$C/u1/warmup.off \
      $BIN --update-experiment $C/u1/A $C/u1/B $LAUNCH_DIM $C/u1/insert.off
  done
  for k in 1 2 4 8 16 32 64; do
    run $L/u3_K${k}_r$r.log 1800 env RTSJ_OWNED_CAPACITY_A=$k RTSJ_UPDATE_WARMUP=$C/u3/warmup.off \
      $BIN --update-experiment $C/u3/A $C/u3/B $LAUNCH_DIM $C/u3/insert.off
  done
done
python3 "$SCRIPTS/tools/fit_constants.py" "$L" "$X/constants.sh" | tee "$X/fit.out" || exit 1
mkdir -p "$(dirname "$MACHINE_CONSTANTS")"
[ -f "$MACHINE_CONSTANTS" ] && cp "$MACHINE_CONSTANTS" "$MACHINE_CONSTANTS.bak"
{ echo "# $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1), $(date +%F)"
  cat "$X/constants.sh"; } > "$MACHINE_CONSTANTS"
echo "calibrate: wrote $MACHINE_CONSTANTS"
