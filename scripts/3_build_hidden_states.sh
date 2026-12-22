#!/bin/bash
# Step 3. Extract the hidden states of one language model for all posts of TRACE-Bench, which
# Table 6 uses as covariates. Needs TRACE-Bench. Submit it to Slurm, once per model:
#
#   sbatch scripts/3_build_hidden_states.sh
#   sbatch --export=ALL,MODEL=gemma4_12b scripts/3_build_hidden_states.sh
#   sbatch --gres=gpu:2 --export=ALL,MODEL=deepseek_v4 scripts/3_build_hidden_states.sh
#
# Writes data/tracebench/features/<model>_prompt_eol_std.npy. Submitting again continues.
#SBATCH --job-name=3-hidden-states
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                    # DeepSeek-V4-Flash needs gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/%x-%j.out
##SBATCH --account=YOUR_ACCOUNT          # remove one "#" where your cluster needs these
##SBATCH --partition=YOUR_PARTITION

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
MODEL="${MODEL:-qwen3_4b}"              # a file in experiments/configs/models
CHECKPOINT="${CHECKPOINT:-}"            # the model on disk; empty: from Hugging Face
# ------------------------------------------------------------------------------
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
. scripts/lib.sh
activate_env

if [ -z "$CHECKPOINT" ]; then           # vLLM needs a folder; find the downloaded copy
    CHECKPOINT=$(python -c 'import sys; from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1]))' "$(model_field "$MODEL" checkpoint)")
fi
python -m experiments data hidden-states --model "$CHECKPOINT" \
    --family "$(model_field "$MODEL" hidden_states_family)" --name "${MODEL}_prompt_eol"
