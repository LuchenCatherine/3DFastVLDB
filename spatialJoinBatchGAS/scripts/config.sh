# Paths and defaults shared by every experiment script. Each variable can be
# overridden from the environment, e.g.  BIN=/path/to/binary REPS=1 ./e1_three_costs.sh

SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${ROOT:-$(cd "$SCRIPTS/../.." && pwd)}            # repository root

BIN=${BIN:-$ROOT/build/mainPaperBatchGAS}              # our system
CPU_JOIN=${CPU_JOIN:-$ROOT/build/cpu_join}             # CGAL CPU baseline
PIERCE=${PIERCE:-$HOME/research/Pierce}                # Pierce checkout (baseline)
PIERCE_BIN=${PIERCE_BIN:-$PIERCE/pierce/query/build/bin}
PIERCE_PREP=${PIERCE_PREP:-$PIERCE/pierce/preprocess/build/bin/pierce_preprocess}

MODELS=${MODELS:-$ROOT/models}                         # input meshes (.off folders)
DATA=${DATA:-$ROOT/experiment_data}                    # derived inputs (prepare_data.sh)
RESULTS=${RESULTS:-$ROOT/results/$(date +%F)}          # logs, one subfolder per experiment

# Machine constants of the capacity model (RTSJ_KSTAR_*), one file per GPU,
# written by calibrate.sh; lib.sh loads it. GPU=rtx5090 etc. picks the file.
GPU=${GPU:-$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 \
             | tr 'A-Z' 'a-z' | sed 's/nvidia //; s/geforce //; s/[^a-z0-9]//g')}
MACHINE_CONSTANTS=${MACHINE_CONSTANTS:-$SCRIPTS/machine/$GPU.sh}

LAUNCH_DIM=${LAUNCH_DIM:-65536}
REPS=${REPS:-3}                                        # repetitions per configuration
