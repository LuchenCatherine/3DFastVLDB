# 3D-RTSJ

GPU spatial join for 3D triangle meshes on NVIDIA RT cores (OptiX). Both inputs are kept as dynamic indexes, so objects can be inserted and deleted on either side without rebuilding the whole index.

## Repository layout

| Path | Contents |
|---|---|
| `spatialJoinPaperBatchGAS/` | The system (`mainPaperBatchGAS`): batched GAS grouping, large-object partitioning and culling, edge dedup, incremental insert/delete. `STRUCTURES.md` describes the main data structures. |
| `spatialJoinPaperBatchGAS/scripts/` | Experiment scripts, machine calibration, data preparation. See `scripts/README.md` and `scripts/NEW_MACHINE.md`. |
| `baseline/` | CPU baseline (`cpu_join`, CGAL + OpenMP) and `partition_pieces`. |
| `baselines_ext/librts_bench/` | Update-cost benchmark for LibRTS, with two bug fixes to its headers (see its README). |
| `heldout_data/scripts/` | Generators for the held-out calibration and test scenes. |
| `common/` | `gdt` helper library and third-party headers (from Ingo Wald's OptiX 7 course, Apache-2.0). |
| `models/kidney_female_left/` | Small sample dataset (HuBMAP reference organ, 26 meshes) for a smoke test. |

## Requirements

- NVIDIA GPU with RT cores (tested on RTX 3090 Ti, 4090, 5090)
- CUDA 12.x (tested with 12.8), OptiX SDK 8.0
- CMake >= 3.5, a C++14 compiler, GLFW 3
- For the CPU baseline: CGAL, Boost (filesystem), Eigen 3, OpenMP

## Build

```bash
export OptiX_INSTALL_DIR=/path/to/optix      # the OptiX SDK root
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release          # add -DRTSJ_CUDA_ARCH=89 to pick the GPU arch by hand
make -j mainPaperBatchGAS cpu_join
```

## Quick test

```bash
cd build
./mainPaperBatchGAS ../models/kidney_female_left/ ../models/kidney_female_left/ 65536 0 5 1
```

Arguments: dataset A folder, dataset B folder (one `.off` mesh per object), launch dimension, then mode flags as used in `scripts/overview.sh`. The expected output on the sample data is `found 122 intersecting pairs out of 676 candidate pairs`. Result pairs are written to `our_pairs.csv` in the current directory.

## Datasets

The full datasets are too large for this repository. They come from public sources:

- **HuBMAP** reference organs: Human Reference Atlas, https://humanatlas.io (CC BY 4.0)
- **MICrONS** neurons and nuclei: https://www.microns-explorer.org
- **FlyWire** neurons (held-out test): https://flywire.ai, fetched with `heldout_data/scripts/flywire_fetch.py`
- **Thingi10K** (held-out test): https://ten-thousand-models.appspot.com

`spatialJoinPaperBatchGAS/scripts/prepare_data.sh` derives the experiment inputs from these.

## Reproducing the experiments

```bash
cd spatialJoinPaperBatchGAS/scripts
./calibrate.sh        # machine constants, once per GPU
./prepare_data.sh     # derived inputs, once
./run_all.sh          # every experiment, or run one script such as ./overview.sh
```

Machine constants for RTX 3090 Ti, 4090 and 5090 are included in `scripts/machine/`.

## License

See `LICENSE`. Code under `common/` keeps its original Apache-2.0 license; `baselines_ext/librts_bench/include_patched/` is derived from LibRTS (MIT, The Ohio State University).
