#!/bin/sh
# Step 2. Download the raw data, and if asked the language models, so that the computations
# submitted to Slurm need no internet. Run it directly in the shell:
#
#   sh scripts/2_download.sh               the raw data of all benchmarks
#   sh scripts/2_download.sh models        also the language models (hundreds of GB)
#
# Data go to data/; models to the Hugging Face cache (set HF_HOME to choose where).
# Files that are already there are not downloaded again.

# ------------------------------------------------------------------------------ settings
ENV="${ENV:-trace-ate}"                 # conda environment, or folder of a virtualenv
MODULES="${MODULES:-}"                  # modules to load first, e.g. "anaconda3/2024.6"
MODELS="${MODELS:-deepseek_v4 gpt_oss_120b qwen36_27b gemma4_12b gpt_oss_20b qwen3_4b}"
# ------------------------------------------------------------------------------
set -eu
cd "$(dirname "$0")/.."
. scripts/lib.sh

step "TRACE-Bench: the posts and verdicts of CausalDANN"
mkdir -p data/tracebench data/raw
if [ ! -f data/tracebench/fiona-aita-verdicts.csv ]; then
    curl -L --fail -o data/raw/fiona-aita-verdicts.csv.zip \
        https://raw.githubusercontent.com/fionasguo/CausalDANN/main/data/fiona-aita-verdicts.csv.zip
    unzip -o -j data/raw/fiona-aita-verdicts.csv.zip fiona-aita-verdicts.csv -d data/tracebench
fi

step "PeerRead"
[ -d data/raw/PeerRead ] || git clone --quiet https://github.com/allenai/PeerRead data/raw/PeerRead

step "News"
if [ ! -d data/raw/news ]; then
    curl -L --fail -o data/raw/NEWS_csv.zip https://www.fredjo.com/files/NEWS_csv.zip
    unzip -q data/raw/NEWS_csv.zip -d data/raw/news
fi

if [ "${1:-}" = models ]; then
    activate_env
    step "Helper models: embeddings, topic labels, sentence splitting, CausalBERT"
    python - <<'EOF'
import nltk
from huggingface_hub import snapshot_download

for name in ("Qwen/Qwen3-Embedding-8B", "sentence-transformers/all-MiniLM-L6-v2",
             "distilbert-base-uncased"):
    print(snapshot_download(name))
nltk.download("punkt_tab")
EOF
    for model in $MODELS; do
        step "Language model $model"
        python -c 'import sys; from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1]))' "$(model_field "$model" checkpoint)"
        case "$model" in
            gpt_oss_*)  # their vocabulary is downloaded by vLLM at start; keep it in the cache
                python -c "from openai_harmony import load_harmony_encoding as load
load('HarmonyGptOss')" ;;
        esac
    done
fi
step "Done. Next: bash scripts/pipeline.sh"
