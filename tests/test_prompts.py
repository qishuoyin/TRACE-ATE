"""The exact prompts are part of the method, so any change must be deliberate."""

import hashlib

import pytest

from trace_ate.agent.prompts import predictor_messages, seed_context
from trace_ate.baselines import direct_reading, kir, plan_execute


def digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]


PROMPTS = {
    "seed pi": lambda w: (seed_context("pi", transfer=False, wording=w),),
    "seed mu": lambda w: (seed_context("mu", transfer=False, wording=w),),
    "seed pi, transfer": lambda w: (seed_context("pi", transfer=True, wording=w),),
    "seed mu, transfer": lambda w: (seed_context("mu", transfer=True, wording=w),),
    "extraction": lambda w: (kir.extraction_system(3, w),),
    "planner": lambda w: plan_execute.planner_messages(["source.csv", "target.csv"], w),
}
EXPECTED = {
    ("seed pi", "reddit"): "2993abfb2c90",
    ("seed mu", "reddit"): "1146be9807b2",
    ("seed pi, transfer", "reddit"): "10ee91f12c30",
    ("seed mu, transfer", "reddit"): "3e33eebfd218",
    ("extraction", "reddit"): "d6b65869543c",
    ("planner", "reddit"): "d60cec95f0f0",
    ("seed pi", "neutral"): "44a4b5a8cab2",
    ("seed mu", "neutral"): "a4ddd3cd4f54",
    ("seed pi, transfer", "neutral"): "59125095f8b1",
    ("seed mu, transfer", "neutral"): "9ee644e3c592",
    ("extraction", "neutral"): "278bbcde9429",
    ("planner", "neutral"): "d5d3d2da221f",
    ("seed pi", "peerread"): "83ba62340e31",
    ("seed mu", "peerread"): "e36c6daf9985",
    ("seed pi, transfer", "peerread"): "dffd2ada22e0",
    ("seed mu, transfer", "peerread"): "f23529b6fce1",
    "direct": "009d7cd85c6e",
    "kir estimator": "c62feb8d011b",
}


@pytest.mark.parametrize("name, wording", [key for key in EXPECTED if isinstance(key, tuple)])
def test_prompt_is_unchanged(name, wording):
    assert digest(*PROMPTS[name](wording)) == EXPECTED[name, wording]


def test_wordings_differ_only_in_how_they_name_the_corpus():
    neutral = " ".join(PROMPTS["planner"]("neutral") + PROMPTS["extraction"]("neutral"))
    assert "Reddit" not in neutral and "AITA" not in neutral
    assert "Reddit" in PROMPTS["extraction"]("reddit")[0]


def test_predictor_prompt_contains_the_story_and_context():
    system, user = predictor_messages("mu", "THE CONTEXT", "THE STORY")
    assert "THE CONTEXT" in system and "THE STORY" in user and '"mu0"' in user


def test_static_prompts():
    assert digest(direct_reading.SYSTEM, direct_reading.NUDGE) == EXPECTED["direct"]
    assert digest(kir.ESTIMATOR_SYSTEM) == EXPECTED["kir estimator"]
