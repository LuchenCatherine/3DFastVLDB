#!/bin/bash
# Figure fig:k-sweep (Sec 4.3) and the cost-model fits of Sec 3 (c', d', e, q):
# build, warm query, insert and delete as the batch capacity K varies. Each
# point is one --update-experiment with RTSJ_BATCH_CAPACITY_A=K (or _B=K; the
# other side stays at its auto K*). With partitioning ("part") each repetition
# also runs the auto K* point. K = 1000000 on MICrONS means one batch per
# neuron and is logged as K_A=22971. MICrONS without partitioning runs out of
# memory from K = 8 on a 24 GB GPU.
#
# Logs:  $RESULTS/ksweep/{part,nopart}/logs/<tag>_<A|B><K>_r<rep>.log
# Parse: paper_experiments/2026-10-12_poolkeep_campaign/ksweep/{part,nopart}/parse_sweep.py,
#        fits: paper_experiments/2026-10-12_poolkeep_campaign/fit/model_fit/fit_joint.py, fit_large.py
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
X=$RESULTS/ksweep
VASC=$MODELS/vasculature_female/3d-vh-f-blood-vasculature__VH_F_middle_hepatic_vein.off
NUC=$MODELS/nuclei_72900/object_072899.off
VES=$MODELS/vessel/object_000728.off
NEU=$MODELS/microns_small/Neurons_1/geometry_9.off

one() { # kind tag side K rep A B obj env...
  local kind=$1 tag=$2 side=$3 k=$4 r=$5 a=$6 b=$7 o=$8; shift 8
  local kk=$k; [ "$k" = 1000000 ] && kk=22971
  local capenv=""; [ "$k" != auto ] && capenv="RTSJ_BATCH_CAPACITY_${side}=$k"
  run $X/$kind/logs/${tag}_${side}${kk}_r$r.log 1800 env X=1 "$@" $capenv $BIN --update-experiment $a $b $LAUNCH_DIM $o
}
sweep() { # kind tag A B obj "K_A list" "K_B list" env...
  local kind=$1 tag=$2 a=$3 b=$4 o=$5 ka=$6 kb=$7; shift 7
  for r in $(seq 1 $REPS); do
    [ "$kind" = part ] && one $kind $tag A auto $r $a $b $o "$@"
    for k in $ka; do one $kind $tag A $k $r $a $b $o "$@"; done
    for k in $kb; do one $kind $tag B $k $r $a $b $o "$@"; done
  done
}

require "$BIN" "$DATA/nuclei_minus1" "$DATA/vessel_minus1" "$DATA/neurons1_minus1" "$DATA/vasc_minus1"
require_idle_machine
NP=RTSJ_PARTITION_MIN_TRIS=0
sweep part   hubmap  $DATA/vasc_minus1     $MODELS/liver_female  $VASC "1 2 4 8 16 32 64 109" "1 2 4 8 26"
sweep part   nv      $DATA/nuclei_minus1   $MODELS/vessel        $NUC  "1 4 16 64 256 1024 4096 16384 72900" "1 4 16 64 256 1024 4096 24000"
sweep part   nvswap  $DATA/vessel_minus1   $MODELS/nuclei_72900  $VES  "1 4 16 32 64 256 1024 4096 24000" ""
sweep part   microns $DATA/neurons1_minus1 $MODELS/microns_small/Neurons_2 $NEU "1 4 16 64 256 1024 4096 16384 1000000" "1 4 16 64 256 1024 4096 16384"
sweep nopart hubmap  $DATA/vasc_minus1     $MODELS/liver_female  $VASC "1 2 4 8 16 32 64 109" "1 2 4 8 26" $NP
sweep nopart nv      $DATA/nuclei_minus1   $MODELS/vessel        $NUC  "1 4 16 64 128 256 1024 4096 16384 72900" "1 2 4 10 25 50 100 250 729" $NP
sweep nopart microns $DATA/neurons1_minus1 $MODELS/microns_small/Neurons_2 $NEU "1 2 4 8 20" "1 2 4 8 19" $NP
echo "ksweep: done"
