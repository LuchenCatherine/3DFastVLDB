# Experiment scripts

These scripts reproduce every experiment reported in the paper (`paper_draft/sec4.tex`). Each script runs one table or figure. By default every script uses the binary built from the current source (`build/mainPaperBatchGAS`).

## Quick start

```bash
cd build && make mainPaperBatchGAS cpu_join          # cpu_join only for baseline_cpu.sh
cd ../spatialJoinPaperBatchGAS/scripts
./calibrate.sh                                        # machine constants, once per GPU
./prepare_data.sh                                     # derived inputs, once
./overview.sh                                         # one experiment
./run_all.sh                                          # or everything
```

`config.sh` sets all paths. Any of them can be overridden from the environment:

| Variable | Default | Meaning |
|---|---|---|
| `BIN` | `build/mainPaperBatchGAS` | our system |
| `CPU_JOIN` | `build/cpu_join` | CGAL baseline |
| `PIERCE` | `~/research/Pierce` | Pierce checkout (`PIERCE_BIN`, `PIERCE_PREP` for its binaries) |
| `MODELS` | `models/` | input meshes |
| `DATA` | `experiment_data/` | derived inputs from `prepare_data.sh` |
| `RESULTS` | `results/<today>/` | logs, one folder per experiment |
| `REPS` | 3 | repetitions per configuration |
| `FORCE` | 0 | 1 = run even if the machine looks busy |
| `IDLE_WAIT` | 300 | seconds to wait for an idle machine before giving up |
| `GPU` | from `nvidia-smi`, e.g. `rtx4090` | selects the machine constants file |
| `MACHINE_CONSTANTS` | `machine/$GPU.sh` | `RTSJ_KSTAR_*` constants of this GPU, written by `calibrate.sh` |

Example: a quick single-repetition pass into a scratch folder:

```bash
REPS=1 RESULTS=/tmp/try ./overview.sh
```

Other options:
- `CFGS="default"` limits `overview.sh` to some configurations.
- `STAGES="1 2"` limits `baseline_pierce.sh` to some sphere stages.

## Behavior

- **Busy-machine check.** Before starting, a script waits (up to `IDLE_WAIT` seconds) until no other process uses the GPU and the 1-minute load average is at most 2, because both distort timings. It gives up if the machine stays busy. Set `FORCE=1` to skip the check.
- **One job at a time.** Every job runs alone in its own working directory: our binary writes `our_pairs.csv` into the current directory.
- **Log contents.** Each log starts with the command and its `RTSJ_*` environment. It ends with `#RUN rc=.. wall=.. gpu_idle_MiB=.. gpu_peak_MiB=..`. GPU memory is sampled every 50 ms into `<log>.mem`.
- **Resumable.** A log that already ends with `#RUN` is skipped. Rerun a script with the same `RESULTS` to finish an interrupted run. To force a rerun, delete the log.
- **Machine constants.** Every script loads `$MACHINE_CONSTANTS` (`lib.sh`) and stops if this GPU has none; run `calibrate.sh` first on a new GPU (see `NEW_MACHINE.md`). `DEFAULT_CONSTANTS=1` runs with the binary's RTX 4090 defaults instead.
- **Defaults are already on.** Our binary already defaults to passive OpenMP waiting and to keeping freed CUDA pool memory, so the scripts set no environment for either.

## What each script produces

| Script | Paper | What it measures |
|---|---|---|
| `calibrate.sh` | Sec. sec:calibration | machine constants c', d', b1 (used by the code) and e (paper only), written to `machine/<gpu>.sh` |
| `overview.sh` | Table tab:overview (ours) | build / warm query / insert / delete; Tissue, MICrONS, HuBMAP; default vs. one GAS per object vs. one GAS per dataset |
| `ksweep.sh` | Fig. fig:k-sweep, Sec. 3 fits | the same four costs vs. batch capacity K, with and without partitioning |
| `partition_ablation.sh` | Table tab:partition, Sec. 4.4 | no partitioning, no culling, piece size, threshold; edge dedup on/off |
| `updates.sh` | Figs. fig:updates, fig:neurons | Tissue insertion stream, batched insert/delete vs. one at a time; MICrONS neuron stream |
| `spheres.sh` | Table tab:spheres (ours) | sphere tessellation stages 1-5 |
| `case_study.sh` | Sec. 4.7 | tissue-block registration against the HuBMAP corpus; 1,000 blocks |
| `atlas.sh` | Figs. fig:atlas-revision, fig:atlas-k | revising one organ of the corpus (batched vs. one at a time vs. rebuild) |
| `baseline_cpu.sh` | Table tab:overview (CPU rows) | CGAL cpu_join, 24 threads and 1 thread, insert/delete |
| `baseline_pierce.sh` | Tables tab:overview, tab:spheres (Pierce) | Pierce preprocess, exact and estimate-sized queries |

## From logs to numbers

The parsers still live in the untracked `paper_experiments/` campaign folders. Most of them take the log folder as an argument; a few have their input folder hard-coded near the top. The log file names here match the originals.

| Experiment | Parser |
|---|---|
| overview, partition_ablation | `paper_experiments/2026-10-12_poolkeep_campaign/e1_three_cost/parse_e1.py <logs>`, then `table3.py` / `table5.py` in the same campaign |
| ksweep | `.../2026-10-12_poolkeep_campaign/ksweep/{part,nopart}/parse_sweep.py`; fits: `.../fit/model_fit/fit_joint.py`, `fit_large.py` |
| updates | `paper_draft/figures/scripts/fig_updates_data.py`, `fig_neurons_data.py`; stream statistics `.../e7_updates/parse_e7.py` |
| spheres | `.../e6_spheres/parse_e6.py` (after `parse_e2.py` for the Pierce side) |
| case_study | `paper_experiments/2026-10-14_omp_passive/e8/parse_e8.py`; 1,000 blocks: section (B) of `paper_experiments/2026-10-13_atlas/parse.py` |
| atlas | `paper_draft/figures/scripts/fig_atlas_data.py`, `fig_atlas_k_data.py` |
| baseline_pierce | `paper_experiments/2026-10-05/e2_pierce/parse_e2.py`, `.../e9_vasc_liver/parse_e9_baselines.py` |
| baseline_cpu | medians of the `build:`, `query:` and `update:` lines |

## Inputs

`prepare_data.sh` creates the derived inputs under `$DATA`. They are symlink folders into `$MODELS` plus converted files:

| Input | Contents |
|---|---|
| `nuclei_minus1`, `vessel_minus1`, `neurons1_minus1`, `vasc_minus1` | one object held out, for the update experiments |
| `nuclei_minus1000` / `nuclei_last1000`, `nuclei_first72400` | Tissue insertion stream and its mid-stream reference |
| `neurons1_first10` / `neurons1_last10` | MICrONS neuron stream |
| `atlas/{only,minus,first}_<organ>` | per-organ folders of `hubmap_full_corpus_female`. In `first_`, the organ's files are renamed `0000_*` so they are removed first |
| `spheres/stage<s>_{a,b}` | Pierce's sphere OBJs split into OFF folders (`tools/obj_to_off_folder.py`) |
| `generated-tissue-block-1000` | generated with `tools/gen_blocks.py`, seed 20261013, but only if `models/` does not already have it |
| `pierce/*.obj` | OFF folders merged for `pierce_preprocess` (`tools/off_folder_to_obj.py`) |

These inputs are not generated here:
- The `models/` folders themselves.
- The 100-block sets `generated-tissue-block` and `generated-tissue-block_uniform_placement`. Their generator was not kept.
- Pierce's MICrONS and sphere `.pre` / OBJ files, which come from Pierce's benchmark harness.
