#!/bin/sh
# Step 6. Print the tables and draw the figures from the finished runs. Run it directly in
# the shell:
#
#   sh scripts/6_report.sh                          all experiments
#   EXPERIMENTS="main-llm main-ml" sh scripts/6_report.sh
#
# Writes outputs/report.md, one CSV file per table in outputs/tables/, and the figures in
# outputs/figures/. Each table says how many of its numbers agree with the paper. Results that
# are still missing appear as "-", so this can run at any time.

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
EXPERIMENTS="${EXPERIMENTS:-all}"       # names from `python -m experiments list`, or paper, all
# ------------------------------------------------------------------------------
set -eu
cd "$(dirname "$0")/.."
. scripts/lib.sh
activate_env

mkdir -p outputs
# shellcheck disable=SC2086
python -m experiments report $EXPERIMENTS --save outputs/tables | tee outputs/report.md
