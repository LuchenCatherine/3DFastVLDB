#!/bin/bash
# Table tab:overview (Sec 4.2), our system: build, warm query, insert and
# delete on Tissue, MICrONS and HuBMAP (vasculature x liver), three batchings:
#   default   auto K*, large objects partitioned
#   perobj    one GAS per object   (no partitioning, K = 1)
#   onegas    one GAS per dataset  (no partitioning, K = 10^8)
# Plain join with runs=5 warmup=1 gives build + warm query; --update-experiment
# inserts and then removes one held-out object. MICrONS onegas runs out of
# memory on a 24 GB GPU (one repetition is attempted).
#
# Logs:  $RESULTS/overview/logs/<dataset>_<config>_{plain,update}_r<rep>.log
# Parse: paper_experiments/2026-10-12_poolkeep_campaign/e1_three_cost/parse_e1.py <logs>
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
L=$RESULTS/overview/logs
VASC_HOLD=3d-vh-f-blood-vasculature__VH_F_middle_hepatic_vein.off
declare -A CFG=( [default]="X=1"
                 [perobj]="RTSJ_PARTITION_MIN_TRIS=0 RTSJ_BATCH_CAPACITY=1"
                 [onegas]="RTSJ_PARTITION_MIN_TRIS=0 RTSJ_BATCH_CAPACITY=100000000" )
# name | set A | set B | update set A (object held out) | update set B | held-out object
DS=(
 "tissue|$MODELS/nuclei_72900|$MODELS/vessel|$DATA/nuclei_minus1|$MODELS/vessel|$MODELS/nuclei_72900/object_072899.off"
 "microns|$MODELS/microns_small/Neurons_1|$MODELS/microns_small/Neurons_2|$DATA/neurons1_minus1|$MODELS/microns_small/Neurons_2|$MODELS/microns_small/Neurons_1/geometry_9.off"
 "hubmap|$MODELS/vasculature_female|$MODELS/liver_female|$DATA/vasc_minus1|$MODELS/liver_female|$MODELS/vasculature_female/$VASC_HOLD"
)
require "$BIN" "$DATA/nuclei_minus1" "$DATA/neurons1_minus1" "$DATA/vasc_minus1"
require_idle_machine
for cfg in ${CFGS:-default perobj onegas}; do
  for entry in "${DS[@]}"; do
    IFS='|' read -r name a b ua ub obj <<< "$entry"
    for r in $(seq 1 $REPS); do
      run $L/${name}_${cfg}_plain_r$r.log 1200 env ${CFG[$cfg]} $BIN $a $b $LAUNCH_DIM 0 5 1
      run $L/${name}_${cfg}_update_r$r.log 1200 env ${CFG[$cfg]} $BIN --update-experiment $ua $ub $LAUNCH_DIM $obj
      grep -q "^#RUN rc=0" $L/${name}_${cfg}_update_r$r.log || break   # e.g. out of memory: don't repeat
    done
  done
done
echo "overview: done"
