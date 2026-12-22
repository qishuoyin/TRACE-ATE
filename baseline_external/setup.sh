#!/usr/bin/env bash
# Clone the l1-TCL and CausalBERT reference implementations at pinned commits and
# apply our small patches. Neither repository states a license, so we do not
# redistribute them; see README.md, section External baselines. Needs git and internet access.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
target="${TRACE_ATE_BASELINE_EXTERNAL:-$here}"
mkdir -p "$target"

fetch() {  # name url commit patch
    local dir="$target/$1"
    if [[ -e "$dir" ]]; then
        echo "$1: already present, left unchanged (delete $dir to download it again)"
        return
    fi
    git clone --quiet "$2" "$dir"
    git -C "$dir" checkout --quiet "$3"
    git -C "$dir" apply "$here/patches/$4"
    echo "$1: ready at $3"
}

fetch L1-TCL https://github.com/SongWei-GT/L1-TCL \
    c441dc235e4975c7fca49c455c5113695652d13a l1tcl-seed.patch
fetch causal-bert-pytorch https://github.com/rpryzant/causal-bert-pytorch \
    9153df4 causalbert.patch
