#!/bin/bash
# Figures fig:updates (a, b, c) and fig:neurons, Sec 4.5: update costs.
#   (a) stream of 1,000 single nucleus insertions into Tissue, querying the
#       vessels every 100 insertions; base_minus1000 is the from-scratch join
#       before the stream and verify_first72400 the one after 500 insertions
#   (b) batched insertion of K nuclei vs. K single insertions vs. a rebuild
#   (c) batched deletion of K nuclei, same comparison
#   neurons: stream of 10 MICrONS neuron insertions, querying after each
#
# Logs:  $RESULTS/updates/logs/{base_minus1000_plain,stream,batchins_K<K>,batchrm_K<K>,neuron_stream}_r<rep>.log
# Parse: paper_draft/figures/scripts/fig_updates_data.py, fig_neurons_data.py,
#        paper_experiments/2026-10-12_poolkeep_campaign/e7_updates/parse_e7.py
source "$(dirname "$0")/config.sh"; source "$SCRIPTS/lib.sh"
L=$RESULTS/updates/logs
require "$BIN" "$DATA/nuclei_minus1000" "$DATA/nuclei_last1000" "$DATA/nuclei_first72400" "$DATA/neurons1_first10"
require_idle_machine
run $L/base_minus1000_plain_r1.log 1200 $BIN $DATA/nuclei_minus1000 $MODELS/vessel $LAUNCH_DIM 0 1 0
run $L/verify_first72400_plain_r1.log 600 $BIN $DATA/nuclei_first72400 $MODELS/vessel $LAUNCH_DIM 0 1 0
for r in $(seq 1 $REPS); do
  run $L/stream_r$r.log 1800 $BIN --insert-stream-experiment $DATA/nuclei_minus1000 $MODELS/vessel $LAUNCH_DIM $DATA/nuclei_last1000 100
done
for r in $(seq 1 $REPS); do for K in 1 10 100 1000; do
  run $L/batchins_K${K}_r$r.log 1800 $BIN --batch-insert-experiment $DATA/nuclei_minus1000 $DATA/nuclei_last1000 $LAUNCH_DIM 0 $K
  run $L/batchrm_K${K}_r$r.log 1800 $BIN --batch-removal-experiment $MODELS/nuclei_72900 $LAUNCH_DIM 0 $K
done; done
for r in $(seq 1 $REPS); do
  run $L/neuron_stream_r$r.log 1800 $BIN --insert-stream-experiment $DATA/neurons1_first10 $MODELS/microns_small/Neurons_2 $LAUNCH_DIM $DATA/neurons1_last10 1
done
echo "updates: done"
