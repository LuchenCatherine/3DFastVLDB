#!/bin/bash
# Pierce baseline for Table tab:overview and Table tab:spheres.
#   preprocess  pierce_preprocess per side (= Pierce's build; an update
#               re-preprocesses the changed side). Grid cell 200 for Tissue,
#               0.005 m for HuBMAP.
#   exact       pierce_overlap_two_pass
#   direct      pierce_overlap with selectivity estimation (both directions, cap 100)
# Each query: REPS processes x (--runs 1 --warmup-runs 10), as in Pierce's own
# benchmark adapter. MICrONS and the spheres use the .pre files produced by
# Pierce's benchmark harness (MICrONS runs out of memory on 24 GB).
#
# Logs:  $RESULTS/pierce/logs/{prep_<name>,q_<dataset>_{exact,direct}_r<rep>}.log (+ .json)
# Parse: paper_experiments/2026-10-05/e2_pierce/parse_e2.py,
#        paper_experiments/2026-10-05/e9_vasc_liver/parse_e9_baselines.py (HuBMAP)
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
L=$RESULTS/pierce/logs; PD=$DATA/pierce
prep() { # name grid
  [ -s $PD/$1.pre ] && return
  run $L/prep_$1.log 3600 $PIERCE_PREP --mode mesh --dataset $PD/$1.obj --output-geometry $PD/$1.pre \
      --output-timing $L/prep_$1_timing.json --generate-grid --grid-cell-size $2
}
query() { # dataset pre1 pre2 [reps]
  local reps=${4:-$REPS}
  for r in $(seq 1 $reps); do
    run $L/q_$1_exact_r$r.log 1800 $PIERCE_BIN/pierce_overlap_two_pass --mesh1 $2 --mesh2 $3 --runs 1 --warmup-runs 10 --output $L/q_$1_exact_r$r.json
    grep -q "^#RUN rc=0" $L/q_$1_exact_r$r.log || break
  done
  for r in $(seq 1 $reps); do
    run $L/q_$1_direct_r$r.log 1800 $PIERCE_BIN/pierce_overlap --mesh1 $2 --mesh2 $3 --runs 1 --warmup-runs 10 \
        --query-direction both --overlap-max-iterations 100 --output $L/q_$1_direct_r$r.json --pairs-output $L/q_$1_direct_r${r}_pairs.csv
    grep -q "^#RUN rc=0" $L/q_$1_direct_r$r.log || break
  done
}
require "$PIERCE_PREP" "$PIERCE_BIN/pierce_overlap" "$PD/nuclei_72900.obj"
require_idle_machine
prep nuclei_72900 200.0; prep vessel 200.0
query tissue $PD/nuclei_72900.pre $PD/vessel.pre
prep vasculature_female 0.005; prep liver_female 0.005
query hubmap $PD/vasculature_female.pre $PD/liver_female.pre
MP=$PIERCE/data/microns_overlap/preprocessed
[ -d "$MP" ] && query microns $MP/microns_small_split_a_aggregated_g700_0.pre $MP/microns_small_split_b_aggregated_g700_0.pre 1
SP=$PIERCE/data/mesh_complexity/preprocessed
for s in ${STAGES:-1 2 3 4 5}; do
  [ -d "$SP" ] && query sphere$s $SP/spheres_tplSphere_Stage_${s}_n500_min1_0_max5_0_sel0_0005_seed42_g5.0_a_g5_0.pre \
                                 $SP/spheres_tplSphere_Stage_${s}_n500_min1_0_max5_0_sel0_0005_seed42_g5.0_b_g5_0.pre
done
echo "baseline_pierce: done"
