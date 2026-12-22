#!/bin/sh
# Step 1. Create the Python environment and install everything. Run it once, directly in the
# shell (it needs internet access but no GPU):
#
#   sh scripts/1_setup.sh
#
# Creates the conda environment ENV, or a virtualenv if ENV is a path, installs this
# repository with all its extras and vLLM, and downloads and patches the code of the two
# external baselines (README.md, section External baselines).

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
VLLM="${VLLM:-vllm}"                    # pip requirement for vLLM; empty to skip it
# ------------------------------------------------------------------------------
set -eu
cd "$(dirname "$0")/.."
. scripts/lib.sh

step "Creating $ENV"
if [ -n "$MODULES" ]; then
    # shellcheck disable=SC2086
    module load $MODULES
fi
case "$ENV" in
    */*) [ -f "$ENV/bin/activate" ] || "python$PYTHON_VERSION" -m venv "$ENV" ;;
    *)   eval "$(conda shell.posix hook)"
         conda env list | grep -q "^$ENV " || conda create --yes --name "$ENV" "python=$PYTHON_VERSION" ;;
esac
activate_env

step "Installing the repository"
python -m pip install --upgrade pip
python -m pip install -e ".[all,bench]"
if [ -n "$VLLM" ]; then
    step "Installing vLLM, which brings its own version of PyTorch"
    python -m pip install "$VLLM"
    python -m pip install experiments/hidden_states/vllm_plugin    # for DeepSeek-V4 hidden states
fi

step "Downloading the external baselines"
bash baseline_external/setup.sh

mkdir -p outputs/logs           # where Slurm writes the logs
step "Done. Next: sh scripts/2_download.sh"
