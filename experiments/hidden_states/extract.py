"""Extract the last-layer hidden states of an LLM with vLLM.

Every post is passed through the model once. The states of its tokens are then reduced to
one vector, in one of three ways:

* ``mean``: the average over all tokens.
* ``late_chunk``: averages over groups of sentences, joined together.
* ``prompt_eol``: the state of the last token, with the post placed in a short prompt.

The result is ``features/<name>.npy``, with one row per post, and ``<name>_std.npy``, in
which every column has mean 0 and variance 1.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trace_ate.options import option

from .pooling import chunk_spans, late_chunk_pool, mean_pool, prompt_eol, standardize

log = logging.getLogger(__name__)

PART_ROWS = 1000                # saved after this many posts, so an interruption costs little
POOLINGS = ("mean", "late_chunk", "prompt_eol")

# vLLM settings. DeepSeek-V4 needs two GPUs and its own tokenizer.
_DEEPSEEK = dict(trust_remote_code=True, tokenizer_mode="deepseek_v4", tensor_parallel_size=2,
                 enable_expert_parallel=True, enable_ep_weight_filter=True, kv_cache_dtype="fp8",
                 block_size=256, gpu_memory_utilization=0.92, max_model_len=8192)
_DEFAULT = dict(tensor_parallel_size=1, gpu_memory_utilization=0.90, max_model_len=16384)

# "bos" is the token that starts a text in each model's format: a token number, "bos" for
# the one named by the tokenizer, or None if the format has none.
FAMILIES: dict[str, dict[str, Any]] = {
    "deepseek-v4": {"bos": 0, "engine": _DEEPSEEK},
    "gemma-4": {"bos": "bos", "engine": _DEFAULT},
    "qwen3": {"bos": None, "engine": _DEFAULT},
    "gpt-oss": {"bos": None, "engine": _DEFAULT},
}


@dataclass
class HiddenStateOptions:
    """Hidden-state extraction."""

    model: str = option("", "checkpoint directory or Hugging Face id")
    family: str = option("qwen3", "model family", choices=tuple(FAMILIES))
    pooling: str = option("prompt_eol", "how to pool token states", choices=POOLINGS)
    name: str = option("", "output name, e.g. gemma4_prompt_eol")


def load_stories(root: Path, raw_csv: Path | None = None) -> list[str]:
    """All stories, in the order of ``posts.csv``."""
    from experiments.tracebench.build import RAW_CSV
    from experiments.tracebench.materialize import aligned_stories

    posts = pd.read_csv(root / "posts.csv", keep_default_na=False)
    if "story" in posts:
        return posts["story"].tolist()
    return aligned_stories(raw_csv or root / RAW_CSV, posts)


class TokenStates:
    """Runs the model. Returns each text's token states and the tokens' positions in it."""

    def __init__(self, model: str, family: str):
        if family == "deepseek-v4":     # activates vllm_plugin/
            os.environ["TRACE_ATE_DEEPSEEK_EMBED"] = "1"
        from vllm import LLM
        from vllm.config import PoolerConfig

        spec = FAMILIES[family]
        self.encode, self.bos = _tokenizer(model, family, spec["bos"])
        self.llm = LLM(model=model, runner="pooling", convert="embed", seed=0,
                       pooler_config=PoolerConfig(task="token_embed", tok_pooling_type="ALL",
                                                  use_activation=False),
                       enable_prefix_caching=False, **spec["engine"])

    def __call__(self, texts: list[str]) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
        from vllm import PoolingParams

        ids, offsets = self.encode(texts)
        lead = [] if self.bos is None else [self.bos]
        ids = [lead + x for x in ids]
        offsets = [[(0, 0)] * len(lead) + [tuple(o) for o in x] for x in offsets]
        outputs = self.llm.encode([{"prompt_token_ids": x} for x in ids],
                                  pooling_task="token_embed", use_tqdm=False,
                                  pooling_params=PoolingParams(use_activation=False))
        states = [np.asarray(o.outputs.data, dtype=np.float32) for o in outputs]
        for x, state in zip(ids, states, strict=True):
            if len(state) != len(x):
                raise ValueError(f"{len(state)} token states for {len(x)} prompt tokens")
        return list(zip(states, offsets, strict=True))


def _tokenizer(model: str, family: str, bos: int | str | None):
    """A function that tokenizes texts, and the token to put in front, if any."""
    if family == "deepseek-v4":
        from tokenizers import Tokenizer

        fast = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))

        def encode(texts):
            encoded = fast.encode_batch(texts)
            return [e.ids for e in encoded], [e.offsets for e in encoded]
        return encode, bos

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)

    def encode(texts):
        encoded = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        return encoded["input_ids"], encoded["offset_mapping"]
    return encode, tokenizer.bos_token_id if bos == "bos" else bos


def pool_batch(token_states, texts: list[str], pooling: str) -> np.ndarray:
    """Reduce each text to one vector."""
    if pooling == "prompt_eol":
        return np.stack([states[-1] for states, _ in
                         token_states([prompt_eol(text) for text in texts])])
    if pooling == "mean":
        return np.stack([mean_pool(*item) for item in token_states(texts)])
    return np.stack([late_chunk_pool(states, offsets, chunk_spans(text))
                     for text, (states, offsets) in zip(texts, token_states(texts),
                                                        strict=True)])


def extract(options: HiddenStateOptions, root: Path, *, raw_csv: Path | None = None,
            token_states=None) -> Path:
    """Extract, standardize and save the states of all posts; return the standardized file.

    ``token_states`` replaces the model in tests.
    """
    if not options.name:
        raise ValueError("choose an output name")
    folder = root / "features"
    destination, parts = folder / f"{options.name}.npy", folder / f"{options.name}.parts"
    texts = load_stories(root, raw_csv)
    if not destination.exists():
        parts.mkdir(parents=True, exist_ok=True)
        token_states = token_states or TokenStates(options.model, options.family)
        files = [parts / f"{start:07d}.npy" for start in range(0, len(texts), PART_ROWS)]
        for i, file in enumerate(files):
            if file.exists():
                continue
            begin, start = time.time(), i * PART_ROWS
            block = pool_batch(token_states, texts[start:start + PART_ROWS], options.pooling)
            partial = file.with_suffix(".tmp.npy")
            np.save(partial, block)
            os.replace(partial, file)
            log.info("%s: rows %d-%d (%.0fs)", options.name, start, start + len(block) - 1,
                     time.time() - begin)
        full = np.concatenate([np.load(file) for file in files])
        if len(full) != len(texts) or not np.isfinite(full).all():
            raise ValueError("incomplete or non-finite hidden states")
        partial = destination.with_suffix(".tmp.npy")
        np.save(partial, full)
        os.replace(partial, destination)
        shutil.rmtree(parts)
    standardized = folder / f"{options.name}_std.npy"
    standardize(destination, standardized)
    log.info("wrote %s and %s", destination, standardized.name)
    return standardized
