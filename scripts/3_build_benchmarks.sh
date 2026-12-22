#!/bin/bash
# Step 3. Build the benchmarks that need no GPU from the files downloaded in step 2:
# PeerRead (Tables 13 and 14), News (Table 15) and the simulation (Figure 5).
# Submit it to Slurm:
#
#   sbatch scripts/3_build_benchmarks.sh
#   sbatch --export=ALL,BENCHMARKS=peerread scripts/3_build_benchmarks.sh
#
# A benchmark that is complete already is skipped; delete its folder to build it again.
#SBATCH --job-name=3-benchmarks
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/logs/%x-%j.out
##SBATCH --account=YOUR_ACCOUNT          # remove one "#" where your cluster needs these
##SBATCH --partition=YOUR_PARTITION

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
BENCHMARKS="${BENCHMARKS:-peerread news simulation}"
# ------------------------------------------------------------------------------
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
. scripts/lib.sh
activate_env

for benchmark in $BENCHMARKS; do
    if [ -f "data/$benchmark/COMPLETE" ]; then
        echo "data/$benchmark is complete; skipped"
        continue
    fi
    step "$benchmark"
    case "$benchmark" in
        peerread)   python -m experiments data peerread data/raw/PeerRead ;;
        news)       python -m experiments data news data/raw/news ;;
        simulation) python -m experiments data simulation ;;
        *)          echo "error: unknown benchmark $benchmark" >&2; exit 1 ;;
    esac
    touch "data/$benchmark/COMPLETE"    # so that an interrupted build is not taken as finished
done
