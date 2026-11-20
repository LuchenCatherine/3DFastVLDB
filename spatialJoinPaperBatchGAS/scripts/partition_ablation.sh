#!/bin/bash
# Table tab:partition and Sec 4.4: partitioning and culling ablation on MICrONS
# (and Tissue), plus the edge-deduplication check (same pairs with and without).
#   nopart     no partitioning          RTSJ_PARTITION_MIN_TRIS=0
#   nocull     no unit culling          RTSJ_CULL=0
#   piece256   256-triangle pieces      RTSJ_PIECE_TRIS=256
#   piece4096  4096-triangle pieces     RTSJ_PIECE_TRIS=4096
#   thr500k    partition >= 500k tris   RTSJ_PARTITION_MIN_TRIS=500000
#   thr2M      partition >= 2M tris     RTSJ_PARTITION_MIN_TRIS=2000000
#   nodedup    every edge traced        RTSJ_EDGE_DEDUP=0
# The default row of the table is overview.sh's default configuration.
#
# Logs:  $RESULTS/partition_ablation/logs/<dataset>_<config>_{plain,update}_r<rep>.log
# Parse: parse_e1.py <logs>, then paper_experiments/2026-10-12_poolkeep_campaign/table5.py
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
L=$RESULTS/partition_ablation/logs
declare -A CFG=( [nopart]="RTSJ_PARTITION_MIN_TRIS=0" [nocull]="RTSJ_CULL=0"
                 [piece256]="RTSJ_PIECE_TRIS=256" [piece4096]="RTSJ_PIECE_TRIS=4096"
                 [thr500k]="RTSJ_PARTITION_MIN_TRIS=500000" [thr2M]="RTSJ_PARTITION_MIN_TRIS=2000000"
                 [nodedup]="RTSJ_EDGE_DEDUP=0" )
N1=$MODELS/microns_small/Neurons_1; N2=$MODELS/microns_small/Neurons_2
require "$BIN" "$DATA/neurons1_minus1"
require_idle_machine
for r in $(seq 1 $REPS); do
  for cfg in nopart nocull piece256 piece4096 thr500k thr2M; do
    run $L/microns_${cfg}_plain_r$r.log 1200 env ${CFG[$cfg]} $BIN $N1 $N2 $LAUNCH_DIM 0 5 1
    run $L/microns_${cfg}_update_r$r.log 1200 env ${CFG[$cfg]} $BIN --update-experiment $DATA/neurons1_minus1 $N2 $LAUNCH_DIM $N1/geometry_9.off
  done
  for cfg in nopart nocull piece256 piece4096; do
    run $L/tissue_${cfg}_plain_r$r.log 1200 env ${CFG[$cfg]} $BIN $MODELS/nuclei_72900 $MODELS/vessel $LAUNCH_DIM 0 5 1
  done
  run $L/tissue_nodedup_plain_r$r.log 1200 env ${CFG[nodedup]} $BIN $MODELS/nuclei_72900 $MODELS/vessel $LAUNCH_DIM 0 5 1
  run $L/microns_nodedup_plain_r$r.log 1200 env ${CFG[nodedup]} $BIN $N1 $N2 $LAUNCH_DIM 0 5 1
done
echo "partition_ablation: done"
