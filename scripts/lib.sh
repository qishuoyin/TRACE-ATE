# shellcheck shell=sh
# Helpers shared by the scripts in this folder, which source it. Not meant to be run.
# Written for any POSIX shell, so that the scripts run with `sh` can use it too.

# Stop if this is not the root of the repository. Each script changes to the root first:
# under Slurm the folder it was submitted from, otherwise the folder above its own.
if [ ! -f pyproject.toml ] || [ ! -d experiments ]; then
    echo "error: start the script from the root of the repository" >&2
    exit 1
fi

# Print a heading.
step() { printf '\n== %s\n' "$*"; }

# Load modules and activate ENV, a conda environment or the folder of a virtualenv.
activate_env() {
    if [ -n "${MODULES:-}" ]; then
        # shellcheck disable=SC2086
        module load $MODULES
    fi
    if [ -f "$ENV/bin/activate" ]; then
        # shellcheck source=/dev/null
        . "$ENV/bin/activate"
    elif command -v conda > /dev/null 2>&1; then
        eval "$(conda shell.posix hook)"
        conda activate "$ENV"
    else
        echo "error: $ENV is no virtualenv folder, and conda is not available" >&2
        exit 1
    fi
    echo "environment: $ENV ($(command -v python))"
}

# A field of a model's settings file, e.g. `model_field qwen3_4b checkpoint`.
model_field() {
    python -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' \
        "experiments/configs/models/$1.json" "$2"
}

# Start vLLM for a model in the background and wait until it answers. The checkpoint is
# CHECKPOINT if set, else the Hugging Face name in the model's settings file. Further arguments
# go to vLLM. Sets BASE_URL; the server stops with stop_server or when the script ends.
serve() {
    model="$1"
    shift
    if [ -n "${SLURM_JOB_ID:-}" ]; then          # models served on one node need different ports
        port=$((20000 + SLURM_JOB_ID % 20000))
    else
        port="${PORT:-8000}"
    fi
    BASE_URL="http://127.0.0.1:$port/v1"
    export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
    checkpoint="${CHECKPOINT:-$(model_field "$model" checkpoint)}"
    log="outputs/logs/vllm_${model}_$port.log"
    mkdir -p outputs/logs
    echo "serving $checkpoint on port $port; log: $log"
    python -m experiments serve "experiments/configs/models/$model.json" "$checkpoint" \
        --port "$port" "$@" > "$log" 2>&1 &
    SERVER=$!
    trap stop_server EXIT
    until curl --silent --fail "$BASE_URL/models" > /dev/null; do
        if ! kill -0 "$SERVER" 2> /dev/null; then
            echo "error: vLLM stopped; see $log" >&2
            exit 1
        fi
        sleep 10
    done
}

stop_server() {
    if [ -n "${SERVER:-}" ]; then
        kill "$SERVER" 2> /dev/null || true
        wait "$SERVER" 2> /dev/null || true
        SERVER=""
    fi
}

# ---------------------------------------------------------------------- for pipeline.sh
# These read EXPERIMENTS, MODELS, ARRAY_LIMIT and DRY_RUN, and pass ENV, MODULES, EXPERIMENTS
# and MODELS on to what they submit.

# Submit a script to Slurm, to start after the Slurm ids in AFTER (colon-separated), and set
# ID to its id. With DRY_RUN=1, only print the command, with <1>, <2>, ... as ids.
submit() {
    if [ -n "${AFTER:-}" ]; then
        set -- "--dependency=afterok:$AFTER" "$@"
    fi
    shown=""
    for word in "$@"; do        # the command as it could be typed
        case "$word" in *" "*) shown="$shown \"$word\"" ;; *) shown="$shown $word" ;; esac
    done
    if [ "${DRY_RUN:-0}" = 1 ]; then
        SUBMITTED=$((${SUBMITTED:-0} + 1))
        ID="<$SUBMITTED>"
    else
        ID=$(sbatch --parsable "$@")
    fi
    echo "$ID  sbatch$shown"
}

# Extra sbatch options for a model: DeepSeek-V4-Flash needs two GPUs.
gpus_for() {
    case "$1" in deepseek_v4) echo "--gres=gpu:2" ;; esac
}

# Step 3: submit what builds the data that the experiments need and that is still missing.
# The Slurm ids go to DATA_IDS, and those of the text benchmarks, all that the LLM methods
# read, also to TEXT_IDS.
submit_data() {
    DATA_IDS=""
    TEXT_IDS=""
    # shellcheck disable=SC2086
    needed=$(python -m experiments list $EXPERIMENTS --benchmarks | tr '\n' ' ')
    tracebench_id=""
    case " $needed " in *" tracebench "*)
        if [ -d data/tracebench/benchmark ]; then
            echo "TRACE-Bench is ready"
        else
            submit scripts/3_build_tracebench.sh
            tracebench_id=$ID
            DATA_IDS="$DATA_IDS:$ID"
            TEXT_IDS="$TEXT_IDS:$ID"
        fi ;;
    esac
    case " $needed " in *" hidden-states "*)
        for model in $MODELS; do
            if [ -f "data/tracebench/features/${model}_prompt_eol_std.npy" ]; then
                echo "hidden states of $model are ready"
                continue
            fi
            # shellcheck disable=SC2046
            AFTER="$tracebench_id" submit $(gpus_for "$model") --export="ALL,MODEL=$model" \
                scripts/3_build_hidden_states.sh
            DATA_IDS="$DATA_IDS:$ID"
        done ;;
    esac
    cpu=""
    for benchmark in peerread news simulation; do
        case " $needed " in *" $benchmark "*)
            if [ -f "data/$benchmark/COMPLETE" ]; then
                echo "$benchmark is ready"
            else
                cpu="$cpu $benchmark"
            fi ;;
        esac
    done
    if [ -n "$cpu" ]; then
        submit --export="ALL,BENCHMARKS=${cpu# }" scripts/3_build_benchmarks.sh
        DATA_IDS="$DATA_IDS:$ID"
        TEXT_IDS="$TEXT_IDS:$ID"
    fi
    DATA_IDS="${DATA_IDS#:}"
    TEXT_IDS="${TEXT_IDS#:}"
}

# Step 4: submit one Slurm array with a task per run of the statistical methods.
submit_statistical() {
    if [ "${DRY_RUN:-0}" = 1 ]; then
        commands=$(mktemp)
    else
        mkdir -p outputs/logs
        commands="outputs/logs/statistical_commands_$(date +%Y%m%d-%H%M%S).txt"
    fi
    # shellcheck disable=SC2086
    python -m experiments reproduce $EXPERIMENTS --kind statistical --model $MODELS \
        --dry-run > "$commands" 2> /dev/null || true
    n=$(wc -l < "$commands" | tr -d ' ')
    if [ "$n" = 0 ]; then
        echo "no statistical runs needed"
        rm -f "$commands"
        return
    fi
    if [ "${DRY_RUN:-0}" = 1 ]; then
        rm -f "$commands"
        echo "$n statistical runs"
    else
        echo "$n statistical runs, listed in $commands"
    fi
    submit --array="1-$n%${ARRAY_LIMIT:-20}" --output="outputs/logs/%x-%A_%a.out" \
        --export="ALL,COMMANDS=$commands" scripts/4_run_statistical.sh
}

# Step 5: submit 5_run_llm.sh once for each model that the experiments need.
submit_llm() {
    for model in $MODELS; do
        # shellcheck disable=SC2086
        if [ -z "$(python -m experiments reproduce $EXPERIMENTS --kind llm --model "$model" \
                   --dry-run 2> /dev/null)" ]; then
            continue
        fi
        # shellcheck disable=SC2046
        submit $(gpus_for "$model") --export="ALL,MODEL=$model" scripts/5_run_llm.sh
    done
}
