#!/usr/bin/env bash
# CPU baseline: CGAL (build/cpu_join) on the three real datasets of the paper
# (Tissue, HuBMAP, MICrONS); single-threaded unless CPU_JOIN_PARALLEL=1 is set. One warm-up run + 3 measured runs per dataset;
# reports the mean of the measured runs.
#
#   usage: baseline/run_table3_cgal.sh [out_dir]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=$ROOT/build/cpu_join
OUT=${1:-$ROOT/table3_cgal}
RUNS=3


DATASETS=(
  "tissue|$ROOT/models/nuclei_72900|$ROOT/models/vessel"
  "hubmap|$ROOT/models/vasculature_female|$ROOT/models/liver_female"
  "microns|$ROOT/models/microns_small/Neurons_1|$ROOT/models/microns_small/Neurons_2"
)

mkdir -p "$OUT"
printf "%-15s %8s %10s %10s %14s %14s %12s\n" dataset pairs candidates load_s build_ms query_ms peak_rss_GB

for entry in "${DATASETS[@]}"; do
  IFS='|' read -r name a b <<< "$entry"
  for r in $(seq 0 $RUNS); do   # r=0 is the warm-up (page cache)
    /usr/bin/time -v "$BIN" "$a" "$b" "$OUT/${name}_pairs_r$r.csv" > "$OUT/${name}_r$r.log" 2>&1
  done
  # every run must report the same pair set
  for r in $(seq 1 $RUNS); do
    cmp -s "$OUT/${name}_pairs_r0.csv" "$OUT/${name}_pairs_r$r.csv" || { echo "$name: pair set differs in run $r"; exit 1; }
  done
  awk -v name="$name" '
    /^intersecting pairs:/ { pairs = $3 }
    /^candidates/          { cand = $4 }
    /^load:/               { load += $2; n++ }
    /^build:/              { build += $2 }
    /^query:/              { query += $2 }
    /Maximum resident/     { rss = ($6 > rss ? $6 : rss) }
    END { printf "%-15s %8d %10d %10.2f %14.2f %14.2f %12.1f\n",
                 name, pairs, cand, load/n, build/n, query/n, rss/1048576 }
  ' $(for r in $(seq 1 $RUNS); do echo "$OUT/${name}_r$r.log"; done)
done
