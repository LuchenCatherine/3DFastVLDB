#!/bin/bash
# Sec 4.7 case study: registering tissue blocks against the female HuBMAP
# corpus (797 structures).
#   <placement>_folderjoin   all 100 blocks as one set B: which organs they hit
#   <placement>_distinct     block 001 as set B (runs=5 warmup=1), then every
#                            block once as a distinct query: per-block latency
#   blocks1000               1,000 blocks one at a time: throughput, p99
# Placements: generated-tissue-block (vertex-seeded) and
# generated-tissue-block_uniform_placement.
#
# Logs:  $RESULTS/case_study/logs/
# Parse: paper_experiments/2026-10-14_omp_passive/e8/parse_e8.py (per-block, organs),
#        paper_experiments/2026-10-13_atlas/parse.py section (B) (1,000 blocks)
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
L=$RESULTS/case_study/logs
C=$MODELS/hubmap_full_corpus_female
B1000=$MODELS/generated-tissue-block-1000
[ -d "$B1000" ] || B1000=$DATA/generated-tissue-block-1000
require "$BIN" "$C" "$B1000"
require_idle_machine
for pl in generated-tissue-block generated-tissue-block_uniform_placement; do
  require "$MODELS/$pl"
  run $L/${pl}_folderjoin.log 1200 $BIN $C $MODELS/$pl $LAUNCH_DIM 0 1 0
  blocks=$(ls $MODELS/$pl/*.off | sort)
  for r in $(seq 1 $REPS); do
    run $L/${pl}_distinct_r$r.log 1200 $BIN $C $MODELS/$pl/tissue_block_001.off $LAUNCH_DIM 0 5 1 $blocks
  done
done
blocks=$(ls $B1000/*.off | sort)
for r in $(seq 1 $REPS); do
  run $L/blocks1000_r$r.log 3600 $BIN $C $B1000/tissue_block_0001.off $LAUNCH_DIM 0 1 1 $blocks
done
echo "case_study: done"
