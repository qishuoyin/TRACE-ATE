#!/bin/bash
# Submit steps 3, 4 and 5 to Slurm in one go. Each part waits only for the data it reads:
# the statistical runs for all data of step 3, the language models for the text benchmarks.
# Run it directly in the shell, after steps 1 and 2:
#
#   bash scripts/pipeline.sh                          steps 3, 4 and 5
#   bash scripts/pipeline.sh data                     only step 3, the data still missing
#   bash scripts/pipeline.sh statistical llm          only steps 4 and 5; the data are ready
#   EXPERIMENTS="peerread-llm peerread-ml" bash scripts/pipeline.sh
#   MODELS=qwen3_4b bash scripts/pipeline.sh          only one language model
#   bash scripts/pipeline.sh --dry-run                print the sbatch commands, submit nothing
#
# Then follow the progress with squeue, and run step 6, sh scripts/6_report.sh, at the end.
# Running it again is safe: data that are ready are not built again, and finished runs are
# skipped.

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
EXPERIMENTS="${EXPERIMENTS:-all}"       # names from `python -m experiments list`, or paper, all
MODELS="${MODELS:-deepseek_v4 gpt_oss_120b qwen36_27b gemma4_12b gpt_oss_20b qwen3_4b}"
ARRAY_LIMIT="${ARRAY_LIMIT:-20}"        # statistical runs at the same time
DRY_RUN="${DRY_RUN:-0}"                 # 1, or the option --dry-run: only print the commands
# ------------------------------------------------------------------------------
set -eo pipefail
cd "$(dirname "$0")/.."
. scripts/lib.sh

parts=""
for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=1 ;;
        data | statistical | llm) parts="$parts $argument" ;;
        *) echo "error: unknown part $argument; the parts are data, statistical and llm" >&2
           exit 1 ;;
    esac
done
parts="${parts:- data statistical llm}"
activate_env > /dev/null
export ENV MODULES EXPERIMENTS MODELS
if [ "$DRY_RUN" != 1 ]; then mkdir -p outputs/logs; fi

DATA_IDS=""
TEXT_IDS=""
case "$parts" in *data*)
    step "Step 3: data"
    submit_data ;;
esac
case "$parts" in *statistical*)
    step "Step 4: statistical methods"
    AFTER="$DATA_IDS" submit_statistical ;;
esac
case "$parts" in *llm*)
    step "Step 5: language models"
    AFTER="$TEXT_IDS" submit_llm ;;
esac
if [ "$DRY_RUN" = 1 ]; then
    step "Nothing submitted (dry run)"
else
    step "Submitted. Follow them with squeue -u $USER; at the end: sh scripts/6_report.sh"
fi
