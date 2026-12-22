"""KIR (keyword-in-row): shorten every story, then ask once for the effect.

First, one call per post extracts a few key phrases; the model does not see treatment or
outcome. Then all rows, as ``phrases|T=.|Y=.``, go into a single prompt, and the model
answers with a number.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trace_ate.agent.compaction import approx_prompt_tokens
from trace_ate.agent.jsonio import parse_json_block
from trace_ate.agent.llm import LLM
from trace_ate.agent.method import LLMMethod, TextTask, finite_float
from trace_ate.agent.prediction import row_seed
from trace_ate.agent.sampling import cheapest_preset
from trace_ate.agent.wordings import TREATMENT_FRAMING
from trace_ate.core.io import atomic_write_csv, atomic_write_text
from trace_ate.options import option

from .direct_reading import parse_answer

log = logging.getLogger(__name__)

PHRASE_MAX_WORDS = 4
EXTRACT_BATCH = 512             # posts per batch; phrases are saved after each one
# Phrases with these words are removed, since they would reveal a post's label.
_LEAK = re.compile(r"\b(?:yta|nta|esh|nah)\b|[ty]\s*=")
_CORPUS = {"reddit": 'Reddit "Am I The Asshole" (AITA) posts',
           "neutral": "posts describing social dilemmas"}

ESTIMATOR_SYSTEM = """\
You are estimating the average treatment effect (ATE).

The entire dataset is given in this one message. There are no tools and no
second turn. Each line is one row:
    <text>|T=<0 or 1>|Y=<0 or 1>

When finished, reply exactly:
{"ate": <finite number>}
Write nothing else."""


@dataclass
class KIROptions:
    """KIR."""

    keyword_max_phrases: int = option(3, "key phrases kept per post")
    keyword_char_cap: int = option(50, "characters of key phrases per row")
    keyword_max_tokens: int = option(4096, "output budget of one extraction")
    keyword_seed: int = option(0, "salt of the extraction seeds")
    ate_max_tokens: int = option(32768, "output budget of the estimator call")
    input_token_cap: int = option(227328, "refuse prompts longer than this")
    prompt_wording: str = option("reddit", "how prompts name the corpus",
                                 choices=("reddit", "neutral"))


def extraction_system(max_phrases: int, wording: str = "reddit") -> str:
    """The system prompt that asks for key phrases."""
    return f"""\
You extract key information from {_CORPUS[wording]} for an
observational causal study. You see ONE post's story and never its labels.

Study context: for each post, {TREATMENT_FRAMING}. The outcome is the
reviewer's verdict: fault (YTA/ESH, Y=1) or no fault (NTA/NAH, Y=0).

Distill the story into {max(2, max_phrases - 3)}-{max_phrases} short key phrases \
(each at most 4 words) capturing
the concrete facts a causal analysis would need: the situation, the people
involved, what the poster did, and anything treatment assignment or a
reviewer's moral judgment could turn on (tone, severity, relationships,
stakes, repeated behavior).

Rules:
- Describe the story text only. Never predict or name T, Y, a verdict
  (YTA/NTA/ESH/NAH), or a population segment.
- Each phrase: at most 4 words, lowercase, no punctuation, never "|".
- Answer strict JSON only: {{"phrases": ["<phrase>", ...]}}"""


def normalize_phrases(reply: str | None, *, char_cap: int, max_phrases: int) -> tuple[str, bool]:
    """Clean one extraction reply.

    Phrases that mention a verdict or a label are removed. Returns the remaining phrases as
    one string, and whether the reply could not be parsed.
    """
    obj = parse_json_block(reply)
    raw = obj.get("phrases") if isinstance(obj, dict) else None
    if not isinstance(raw, (list, tuple)):
        return "unknown", True
    kept: list[str] = []
    for item in raw:
        text = re.sub(r"[\x00-\x1f|]+", " ", str(item)).strip().lower()
        text = " ".join(text.split()[:PHRASE_MAX_WORDS])
        if text and text not in kept and not _LEAK.search(text):
            kept.append(text)
        if len(kept) >= max_phrases:
            break
    while kept and len("; ".join(kept)) > char_cap:
        kept.pop()
    return "; ".join(kept) or "unknown", False


def estimator_user(target: list[str], source: list[str] | None, estimand: str) -> str:
    """The user prompt that holds all rows and asks for the effect."""
    blocks = ([("source", source)] if source is not None else []) + [(estimand, target)]
    contents = "\n".join(f"- {name.upper()} DATA: the {name} dataset." for name, _ in blocks)
    parts = [f"The message contains:\n{contents}\n\n"
             f"Estimate the average treatment effect (ATE) for the {estimand} dataset."]
    for name, lines in blocks:
        parts.append(f"=== {name.upper()} DATA: {len(lines)} rows ===\n" + "\n".join(lines)
                     + f"\n=== END {name.upper()} DATA ===")
    return "\n\n".join(parts)


def parse_estimate(text: str) -> dict | None:
    """Read the effect from the reply; None if there is none."""
    obj = parse_json_block(text)
    ate = finite_float(obj.get("ate")) if isinstance(obj, dict) else None
    return parse_answer(text) if ate is None else {"ate": ate, "answer_source": "json_object"}


class KIR(LLMMethod):
    """Extracts the phrases once for all tasks, then estimates each task in one call."""

    name = "kir"
    Options = KIROptions

    def __init__(self, llm: LLM, options: KIROptions):
        super().__init__(llm, options)
        self.keywords: dict[str, str] = {}

    def prepare(self, tasks: list[TextTask], output: Path) -> None:
        """Extract key phrases for every post and save them in ``keywords.csv``."""
        stories: dict[str, str] = {}
        for task in tasks:
            for name in task.files:
                frame = task.frame(name)
                for post, story in zip(frame["post_id"].astype(str), frame["story"],
                                       strict=True):
                    if stories.setdefault(post, story) != story:
                        raise ValueError(f"post {post!r} has two different stories")
        path = output / "keywords.csv"
        cache: dict[str, tuple[str, bool]] = {}
        if path.is_file():
            frame = pd.read_csv(path, dtype={"post_id": str, "keywords": str},
                                keep_default_na=False)
            cache = {row.post_id: (row.keywords, bool(row.parse_failed))
                     for row in frame.itertuples(index=False)}
        opts = self.options
        _, preset = cheapest_preset(self.llm.profile, self.llm.sampling_mode)
        system = extraction_system(opts.keyword_max_phrases, opts.prompt_wording)
        missing = sorted(set(stories) - set(cache))
        log.info("extracting key phrases for %d of %d posts", len(missing), len(stories))
        for i in range(0, len(missing), EXTRACT_BATCH):
            chunk = missing[i:i + EXTRACT_BATCH]
            replies = self.llm.backend.run_batch(
                [(system, f"Story:\n{stories[post]}") for post in chunk],
                max_tokens=opts.keyword_max_tokens, json_mode=True, sampling=preset,
                seeds=[row_seed(post, opts.keyword_seed) for post in chunk])
            for post, reply in zip(chunk, replies, strict=True):
                cache[post] = normalize_phrases(reply, char_cap=opts.keyword_char_cap,
                                                max_phrases=opts.keyword_max_phrases)
            atomic_write_csv(path, pd.DataFrame(
                [(post, *cache[post]) for post in sorted(cache)],
                columns=["post_id", "keywords", "parse_failed"]))
            log.info("key phrases: %d/%d", i + len(chunk), len(missing))
        n_failed = sum(cache[post][1] for post in stories)
        if n_failed:
            log.warning("%d posts have no usable phrases and appear as 'unknown'", n_failed)
        self.keywords = {post: cache[post][0] for post in stories}

    def _serialize(self, frame: pd.DataFrame, rng: np.random.Generator) -> list[str]:
        """One line of the final prompt per row."""
        posts = frame["post_id"].astype(str).to_numpy()
        t, y = frame["T"].to_numpy(), frame["Y"].to_numpy()
        return [f"{self.keywords[posts[i]]}|T={int(t[i])}|Y={int(y[i])}"
                for i in rng.permutation(len(frame))]

    def run(self, task: TextTask, run_dir: Path, seed: int, llm: LLM) -> dict[str, Any]:
        opts = self.options
        target, source = task.frames()
        rng = np.random.default_rng(seed)       # shuffles the order of the rows
        source_lines = None if source is None else self._serialize(source, rng)
        user = estimator_user(self._serialize(target, rng), source_lines, task.estimand)
        messages = [{"role": "system", "content": ESTIMATOR_SYSTEM},
                    {"role": "user", "content": user}]
        atomic_write_text(run_dir / "prompt.txt", f"{ESTIMATOR_SYSTEM}\n\n{user}\n")
        n_tokens = (llm.count_tokens(messages, template_options=False)
                    or approx_prompt_tokens(messages))
        if n_tokens > opts.input_token_cap:
            raise ValueError(f"prompt has {n_tokens:,} tokens, over input_token_cap="
                             f"{opts.input_token_cap:,}; nothing was sent")
        response = llm.client.chat.completions.create(
            model=llm.model, messages=messages, max_tokens=opts.ate_max_tokens, seed=seed,
            response_format={"type": "json_object"}, **llm.sampling.as_create_kwargs())
        reply = response.choices[0].message
        text = reply.content or ""
        reasoning = str(getattr(reply, "reasoning_content", "") or "")
        atomic_write_text(run_dir / "reply.txt",
                          text or f"[no content; reasoning ends with]\n{reasoning[-8000:]}")
        answer = parse_estimate(text)
        if answer is None:
            raise ValueError(f"no usable answer; the reply begins {text[:300]!r}")
        return {**answer, "prompt_tokens": n_tokens, "n_target_rows": len(target),
                "n_source_rows": 0 if source is None else len(source)}
