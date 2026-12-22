#!/bin/bash
# Step 4. Run TRACE-NN and the statistical baselines, which need no language model.
# Submit it to Slurm:
#
#   sbatch scripts/4_run_statistical.sh               all their runs, one after another
#   sbatch --export=ALL,EXPERIMENTS=main-ml scripts/4_run_statistical.sh
#
# scripts/pipeline.sh instead submits it as an array, whose tasks each run one line of the
# file COMMANDS, so that the runs go in parallel. Finished runs are kept, so submitting again
# continues.
#SBATCH --job-name=4-statistical
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                    # optional; makes the networks faster
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/logs/%x-%A_%a.out
##SBATCH --account=YOUR_ACCOUNT          # remove one "#" where your cluster needs these
##SBATCH --partition=YOUR_PARTITION

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
EXPERIMENTS="${EXPERIMENTS:-all}"       # names from `python -m experiments list`, or paper, all
MODELS="${MODELS:-deepseek_v4 gpt_oss_120b qwen36_27b gemma4_12b gpt_oss_20b qwen3_4b}"
                                        # whose hidden states to use (Table 6)
COMMANDS="${COMMANDS:-}"                # for a Slurm array: file with one command per line
# ------------------------------------------------------------------------------
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
. scripts/lib.sh
activate_env
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    command=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$COMMANDS")
    echo "$command"
    eval "$command"
else
    # shellcheck disable=SC2086
    python -m experiments reproduce $EXPERIMENTS --kind statistical --model $MODELS
fi
