# Running the experiments on another GPU

These steps reproduce all of the paper's experiments on a new machine (for example the RTX 5090 box). The original numbers come from an RTX 4090 with driver 580, CUDA 12.8 and OptiX 8.0. The one machine-specific input to our system is the set of machine constants of the capacity model (paper Sec. *Calibrating the Machine Constants*). They are calibrated once per GPU by `calibrate.sh` and are not compiled into the binary.

## 1. Prerequisites on the new machine

| Component | Version / note |
|---|---|
| NVIDIA driver | ≥ 570 for Blackwell (RTX 50xx) |
| CUDA toolkit | ≥ 12.8 (first release with `sm_120`) |
| OptiX SDK | 8.0, as on the 4090 (`~/optix` there). Copy the SDK folder and `export OptiX_INSTALL_DIR=<path>` before running `cmake` |
| Boost (filesystem), OpenMP, CMake | as on the 4090 |
| CGAL ≥ 5.4 (`libcgal-dev`) | only for the CPU baseline `cpu_join` |
| python3 + numpy, `bc`, GNU `time` (`/usr/bin/time`) | used by the scripts |
| Pierce | checkout and build at `~/research/Pierce`, or set `PIERCE=` (see `config.sh`) |

## 2. Copy the code and data

The code is in git, but several things the experiments need are untracked.

1. **Code.** Commit the working tree on the 4090 (`git status` should be clean apart from untracked data), then `git clone` or `git pull` on the new machine. Uncommitted source changes would otherwise be lost, and the logs would no longer match a commit.
2. **Input meshes:** `models/`, about 35 GB, untracked:
   ```bash
   rsync -a --info=progress2 4090host:~/research/RTSpatialJoin/models/ ~/research/RTSpatialJoin/models/
   ```
   Some inputs cannot be regenerated, so they must be copied: the 100-block sets `generated-tissue-block*`, and Pierce's MICrONS and sphere `.pre`/OBJ files from Pierce's benchmark harness (see `README.md`, *Inputs*).
3. **Parsers.** These live in the untracked `paper_experiments/` (see `README.md`, *From logs to numbers*). Copy at least the folders listed there, or parse the logs on the 4090 machine instead.
4. **Not needed:** `build/`, `experiment_data/` and `results/` (regenerated), and `heldout_data/calib_*` (`calibrate.sh` regenerates the identical scenes).

## 3. Build

```bash
cd ~/research/RTSpatialJoin && mkdir -p build && cd build
cmake ..                       # prints "rtsjCullGpu: sm_120" on an RTX 5090
make -j mainPaperBatchGAS cpu_join
```

The culling kernel is compiled for the compute capability of the first GPU, as reported by `nvidia-smi`. If detection fails (for example when building without a GPU), pass it explicitly: `cmake -DRTSJ_CUDA_ARCH=120 ..`. If the arch is wrong, the binary fails at the first culled query with "no kernel image is available". The OptiX programs are embedded as PTX and need no arch setting.

Smoke test (after step 4): `REPS=1 RESULTS=/tmp/try CFGS=default ../spatialJoinPaperBatchGAS/scripts/overview.sh`.

## 4. Calibrate the machine constants (first, about 5 minutes)

```bash
cd ~/research/RTSpatialJoin/spatialJoinPaperBatchGAS/scripts
./calibrate.sh
```

What it does:
- Generates the two synthetic scenes into `$DATA/calib/{u1,u3}`.
- Sweeps the batch capacity (u1: 60,000 small spheres; u3: 200+200 large partitioned spheres), 5 repeats.
- Fits `c'`, `d'`, `b1` and `e` with `tools/fit_constants.py`.
- Writes `machine/<gpu>.sh`, e.g. `machine/rtx5090.sh`. The fit output is in `$RESULTS/calibration/fit.out`.

Check `fit.out` before going on:
- R² ≈ 0.97 for the update fit, ≈ 0.99 for the build fit, ≈ 0.98 for `e`.
- All constants positive. The 4090 values are c′ 4.6e-9 s/tri, d′ 2.3e-8 s/batch, b1 23 µs, e 0.19 ms.
- Running it a second time (delete `$RESULTS/calibration/logs`) should give constants within a few percent of each other.

Commit `machine/<gpu>.sh`. From then on every experiment script loads it (`lib.sh`), and every log's `#CMD` line records the `RTSJ_KSTAR_*` values used. A script refuses to start when the file for the current GPU is missing, so that it never silently runs with the 4090 constants. To bypass that check deliberately, set `DEFAULT_CONSTANTS=1`.

The binary itself reads `RTSJ_KSTAR_C`, `RTSJ_KSTAR_D` and `RTSJ_KSTAR_B1` (s/triangle, s/batch, s/GAS). Unset values fall back to the 4090 defaults, and the binary prints the constants it uses at startup (`#spatial join: machine constants ...`). To run the binary by hand, first `source machine/rtx5090.sh`.

## 5. Run everything

```bash
./prepare_data.sh                                   # derived inputs, once
RESULTS=~/research/RTSpatialJoin/results/rtx5090_$(date +%F) ./run_all.sh
```

This takes most of a day with `REPS=3`. It is resumable: rerun with the same `RESULTS` to finish an interrupted run. Keep the machine otherwise idle; the scripts wait for an idle GPU and a load average ≤ 2.

## 6. Differences from the 4090 to watch for

- **GPU memory:** 32 GB vs 24 GB. Runs that ran out of memory on the 4090 (MICrONS large; Pierce on full neurons) may now complete, and memory-feasibility caps on inserts (`RTSJ_MEM_CAP`) allow larger batches. Report such changes rather than assuming the 4090 outcome.
- **CPU baseline threads:** "24T" means all hardware threads (libgomp default); the 4090 box is an i9-12900K with 24 threads. On a different CPU, record `nproc` and the CPU model, and label the row accordingly.
- **K\* and batch counts** change with the new constants. Compare the `capacities: shared K*=.., owned K*=..` lines with the 4090 logs.
- **Sanity checks before using numbers:** pair counts must equal the 4090 runs exactly (they do not depend on the GPU), and medians across repeats should agree within a few percent.

## 7. From logs to numbers

Use the parsers listed in `README.md`, pointed at the new `RESULTS` folder. Several parsers have their input folder hard-coded near the top, so edit those paths. Keep the 4090 and 5090 result folders separate.
