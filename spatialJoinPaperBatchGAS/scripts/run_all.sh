#!/bin/bash
# Runs every experiment of the paper in order, one GPU job at a time.
# Expect most of a day with REPS=3. Each script skips logs that are already
# complete, so an interrupted run_all.sh can simply be started again (with the
# same RESULTS folder).
#
# usage: ./run_all.sh [script ...]      (default: all, in the order below)
source "$(dirname "$0")/config.sh"
mkdir -p "$RESULTS"
echo "results: $RESULTS"
for s in ${@:-overview ksweep partition_ablation updates spheres case_study atlas baseline_cpu baseline_pierce}; do
  echo "=== $(date +%T) START $s"
  bash "$SCRIPTS/${s%.sh}.sh" || echo "=== $s FAILED (rc $?)"
  echo "=== $(date +%T) END $s"
done
echo "run_all: done"
