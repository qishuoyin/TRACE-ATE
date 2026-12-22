#!/bin/bash
# Step 5. Serve one language model with vLLM and run the LLM methods with it: TRACE-Agent,
# direct estimation, KIR and Plan-and-execute. Submit it to Slurm, once per model:
#
#   sbatch scripts/5_run_llm.sh
#   sbatch --export=ALL,MODEL=gemma4_12b scripts/5_run_llm.sh
#   sbatch --gres=gpu:2 --export=ALL,MODEL=deepseek_v4 scripts/5_run_llm.sh
#
# Runs what the chosen experiments need from this model. Finished runs are kept, so
# submitting again continues.
#SBATCH --job-name=5-llm
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                    # DeepSeek-V4-Flash needs gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/logs/%x-%j.out
##SBATCH --account=YOUR_ACCOUNT          # remove one "#" where your cluster needs these
##SBATCH --partition=YOUR_PARTITION

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
MODEL="${MODEL:-qwen3_4b}"              # a file in experiments/configs/models
EXPERIMENTS="${EXPERIMENTS:-all}"       # names from `python -m experiments list`, or paper, all
CHECKPOINT="${CHECKPOINT:-}"            # the model on disk; empty: from Hugging Face
# ------------------------------------------------------------------------------
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
. scripts/lib.sh
activate_env
export OMP_NUM_THREADS=1

serve "$MODEL"
# shellcheck disable=SC2086
python -m experiments reproduce $EXPERIMENTS --kind llm --model "$MODEL" --base-url "$BASE_URL"
