#!/bin/bash
# Table tab:spheres (Sec 4.6), our system: Pierce's mesh-complexity spheres,
# stages 1-5 (same objects, finer tessellation per stage). Plain join with
# runs=5 warmup=1. Pierce's side of the table: baseline_pierce.sh.
#
# Logs:  $RESULTS/spheres/logs/stage<s>_default_plain_r<rep>.log
# Parse: paper_experiments/2026-10-12_poolkeep_campaign/e6_spheres/parse_e6.py
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
L=$RESULTS/spheres/logs; S=$DATA/spheres
require "$BIN" "$S/stage1_a"
require_idle_machine
for s in 1 2 3 4 5; do for r in $(seq 1 $REPS); do
  run $L/stage${s}_default_plain_r$r.log 1200 $BIN $S/stage${s}_a $S/stage${s}_b $LAUNCH_DIM 0 5 1
done; done
echo "spheres: done"
