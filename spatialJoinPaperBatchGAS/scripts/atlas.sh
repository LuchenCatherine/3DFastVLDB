#!/bin/bash
# Figures fig:atlas-revision and fig:atlas-k (Sec 4.7): revising one organ of
# the female HuBMAP corpus. For each organ, insert all its structures into the
# rest of the corpus (batched vs. one at a time vs. a rebuild), and delete them
# from the full corpus; then the same for the first k structures (fig:atlas-k).
#
# Logs:  $RESULTS/atlas/logs/{insert,delete}_<organ>_r<rep>.log,
#        $RESULTS/atlas/logs_k/{insert,delete}_<organ>_K<k>_r<rep>.log
# Parse: paper_draft/figures/scripts/fig_atlas_data.py, fig_atlas_k_data.py
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
X=$RESULTS/atlas; A=$DATA/atlas
declare -A K=( [kidney-r]=24 [liver]=26 [blood-vasculature]=110 [brain]=281 )
declare -A KS=( [kidney-r]="1 2 4 8 16 24" [liver]="1 2 4 8 16 26"
                [blood-vasculature]="1 2 4 8 16 32 64 110" [brain]="1 2 4 8 16 32 64 128 281" )
require "$BIN" "$A/only_liver"
require_idle_machine
for r in $(seq 1 $REPS); do
  for t in kidney-r liver blood-vasculature brain; do
    run $X/logs/insert_${t}_r$r.log 1800 $BIN --batch-insert-experiment $A/minus_$t $A/only_$t $LAUNCH_DIM 0 ${K[$t]}
    run $X/logs/delete_${t}_r$r.log 1800 $BIN --batch-removal-experiment $A/first_$t $LAUNCH_DIM 0 ${K[$t]}
    for k in ${KS[$t]}; do
      run $X/logs_k/insert_${t}_K${k}_r$r.log 1800 $BIN --batch-insert-experiment $A/minus_$t $A/only_$t $LAUNCH_DIM 0 $k
      run $X/logs_k/delete_${t}_K${k}_r$r.log 1800 $BIN --batch-removal-experiment $A/first_$t $LAUNCH_DIM 0 $k
    done
  done
done
echo "atlas: done"
