#!/bin/bash
# Step 3. Build TRACE-Bench from the posts downloaded in step 2: embed the posts, label their
# topics with Qwen3.6-27B, group the topics, create the tasks and count the words.
# Submit it to Slurm:
#
#   sbatch scripts/3_build_tracebench.sh
#
# Needs a GPU large enough for Qwen3.6-27B. Submitting it again continues where it stopped.
#SBATCH --job-name=3-tracebench
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/logs/%x-%j.out
##SBATCH --account=YOUR_ACCOUNT          # remove one "#" where your cluster needs these
##SBATCH --partition=YOUR_PARTITION

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
CHECKPOINT="${CHECKPOINT:-}"            # Qwen3.6-27B on disk; empty: from Hugging Face
# ------------------------------------------------------------------------------
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
. scripts/lib.sh
activate_env

step "Embedding the posts"
python -m experiments data tracebench --stages embed

step "Labelling the topics"
# The labelling requests name the model as in the benchmark's settings.
label_model=$(python -c 'import json; print(json.load(open(
    "experiments/configs/tracebench/benchmark.json"))["labeling"]["model"])')
serve qwen36_27b -- --served-model-name "$label_model"
python -m experiments data tracebench --stages label --base-url "$BASE_URL"
stop_server

step "Grouping the topics, creating the tasks, counting the words"
python -m experiments data tracebench --stages cluster,tasks,bow
