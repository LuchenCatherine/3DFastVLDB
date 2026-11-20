#!/bin/bash
# CPU baseline (CGAL cpu_join, baseline/cpu_join.cpp) for Table tab:overview.
#   24T      build + query, 24 threads (CPU_JOIN_PARALLEL=1), libgomp's default
#            wait policy
#   1T       build + query, one thread
#   update   insert and delete of the same held-out object as our system
#            (CPU_JOIN_UPDATE=<object>); joins before/after check the pairs
#   pairtimes  HuBMAP, one thread, per-candidate-pair timing
# Build cpu_join from the current source first (make cpu_join in build/):
# CPU_JOIN_UPDATE needs it.
#
# Logs:  $RESULTS/cpu/logs/<dataset>_{24T,1T,update}_r<rep>.log
# Parse: take the medians of the "build: X ms", "query: Y ms" and
#        "update: insert X ms delete Y ms" lines
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
L=$RESULTS/cpu/logs
VASC_HOLD=3d-vh-f-blood-vasculature__VH_F_middle_hepatic_vein.off
# name | set A | set B | update set A | held-out object
DS=(
 "hubmap|$MODELS/vasculature_female|$MODELS/liver_female|$DATA/vasc_minus1|$MODELS/vasculature_female/$VASC_HOLD"
 "tissue|$MODELS/nuclei_72900|$MODELS/vessel|$DATA/nuclei_minus1|$MODELS/nuclei_72900/object_072899.off"
 "microns|$MODELS/microns_small/Neurons_1|$MODELS/microns_small/Neurons_2|$DATA/neurons1_minus1|$MODELS/microns_small/Neurons_1/geometry_9.off"
)
require "$CPU_JOIN" "$DATA/vasc_minus1"
require_idle_machine
for entry in "${DS[@]}"; do
  IFS='|' read -r name a b ua obj <<< "$entry"
  for r in $(seq 1 $REPS); do
    run $L/${name}_24T_r$r.log 1800 env -u OMP_WAIT_POLICY CPU_JOIN_PARALLEL=1 $CPU_JOIN $a $b $L/${name}_24T_r${r}_pairs.csv
    run $L/${name}_update_r$r.log 1800 env -u OMP_WAIT_POLICY CPU_JOIN_PARALLEL=1 CPU_JOIN_UPDATE=$obj $CPU_JOIN $ua $b /dev/null
  done
  run $L/${name}_1T_r1.log 1800 env -u OMP_WAIT_POLICY $CPU_JOIN $a $b $L/${name}_1T_r1_pairs.csv
done
run $L/hubmap_1T_pairtimes.log 1800 env -u OMP_WAIT_POLICY CPU_JOIN_PAIR_TIMES=1 $CPU_JOIN \
    $MODELS/vasculature_female $MODELS/liver_female $L/hubmap_1T_pairtimes_pairs.csv
echo "baseline_cpu: done"
