import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.sweeps.store import RunStore
from trace_ate.agent.chat import run_chat_loop
from trace_ate.agent.gate import posterior_gate
from trace_ate.agent.optimization import EvalResult, optimize_context
from trace_ate.agent.splits import make_folds, reserved_size, split_learn_val
from trace_ate.agent.tools import Sandbox
from trace_ate.agent.trace_agent import TraceAgent
from trace_ate.core import aipw

ARMS = TraceAgent.Options.__dataclass_fields__["transfer_arm"].metadata["choices"]


def nuisances(output, task=1, run=0):
    """The nuisances that one run of a sweep predicted."""
    return pd.read_csv(RunStore(output).run_dir(task, run) / "nuisances.csv")


def test_folds_are_balanced_and_seeded():
    folds = make_folds(100, 3, seed=7)
    assert sorted(np.bincount(folds)) == [33, 33, 34]
    assert np.array_equal(folds, make_folds(100, 3, seed=7))


def test_gate_reuses_an_informative_signal_only():
    rng = np.random.default_rng(0)
    p = rng.uniform(.05, .95, 400)
    labels = pd.DataFrame({"T": (rng.random(400) < p).astype(float)})
    decisions = [posterior_gate(pd.DataFrame({"pi": signal}), labels, arm="pi", margin=.01)
                 for signal in (p, rng.permutation(p))]
    assert decisions[0]["src_loss"] < decisions[0]["base_loss"] - .01
    assert decisions[1]["src_loss"] > decisions[1]["base_loss"] - .01


def test_search_keeps_the_best_context(tmp_path):
    def score(ctx):
        loss = np.full(4, 1 / (1 + ctx.count("+")))
        return EvalResult(per_row_loss=loss, mean_loss=float(loss.mean()), n_calls=1)

    result = optimize_context("seed", score_fn=score, reflect_fn=lambda ctx, _: ctx + "+",
                              max_rounds=3, seed=0,
                              log_path=tmp_path / "log.jsonl")
    assert result.best_ctx == "seed+++"
    events = [json.loads(x)["event"] for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert events[0] == "seed_scored" and events[-1] == "stop"


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_estimates_by_cross_fitted_aipw(sweep, arm):
    output = sweep("trace_agent", transfer_arm=arm, opt_rounds=2)
    for result in RunStore(output).results():
        frame = nuisances(output, result["task"])
        assert frame[["pi", "mu0", "mu1"]].notna().all(axis=None)
        assert set(frame["fold"]) == {0, 1, 2}
        ate = aipw(frame["pi"], frame["mu0"], frame["mu1"], frame["T"], frame["Y"])["ate"]
        assert result["ate"] == pytest.approx(ate)


def test_target_only_never_calls_the_source(sweep):
    frame = nuisances(sweep("trace_agent", transfer_arm="target_only", opt_rounds=1,
                            sweep_options={"setting": "target_only"}))
    assert not {"reuse_source"} & set(frame["source_pi"])


def test_results_do_not_depend_on_concurrency_and_resume(sweep):
    one = sweep("trace_agent", "one", unit_workers=1, opt_rounds=2)
    many = sweep("trace_agent", "many", {"workers": 2}, unit_workers=4, opt_rounds=2)
    pd.testing.assert_frame_equal(nuisances(one), nuisances(many))

    before = nuisances(many)
    (many / "task_1_run_0" / "result.json").unlink()        # as if interrupted
    kept = (many / "task_2_run_0" / "result.json").stat().st_mtime_ns
    sweep("trace_agent", "many", {"workers": 1}, unit_workers=1, opt_rounds=2)
    pd.testing.assert_frame_equal(nuisances(many), before)
    assert (many / "task_2_run_0" / "result.json").stat().st_mtime_ns == kept


def test_source_stage_can_be_reused(sweep):
    gate = sweep("trace_agent", "gate", opt_rounds=2)
    again = sweep("trace_agent", "again", opt_rounds=2, reuse_source_from=str(gate))
    pd.testing.assert_frame_equal(nuisances(gate), nuisances(again))


def test_replay_ends_where_learning_ended(sweep):
    source_only = {"setting": "source_only"}
    learned = sweep("trace_agent", "learned", source_only, opt_rounds=4)
    replay = sweep("prompt_rounds", "replay", source_only, learned_from=str(learned),
                   budgets=[0, 2, 4])
    for a, b in zip(RunStore(learned).results(), RunStore(replay).results(), strict=True):
        assert a["ate"] == pytest.approx(b["ate"])
    budgets = pd.read_csv(replay / "task_1_run_0" / "budgets.csv")
    assert sorted(budgets["budget"].unique()) == [0, 2, 4]
    assert budgets.notna().all(axis=None)


def test_reserved_rows_are_left_out():
    rows = pd.DataFrame({"T": [0, 1] * 60, "Y": [0, 0, 1, 1] * 30})
    for arm in ("pi", "mu"):
        n = reserved_size(len(rows), cap=64)
        learn, val = split_learn_val(rows, np.arange(120), arm, 24, np.random.default_rng(0),
                                     n_reserve=n)
        assert (n, len(val), len(learn)) == (30, 24, 66)
        assert not set(learn) & set(val)
        # The validation rows are the same as without a reserve.
        full = split_learn_val(rows, np.arange(120), arm, 24, np.random.default_rng(0))
        assert np.array_equal(val, full[1]) and set(learn) < set(full[0])
    assert reserved_size(400, cap=64) == 64 and reserved_size(400, cap=0) == 0


class _Scripted:
    """An LLM client that gives prepared replies and records the requests."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return SimpleNamespace(choices=[SimpleNamespace(message=self.replies.pop(0))])


def _tool_call(name, arguments):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(content=None, reasoning="Let me see.",
                           tool_calls=[SimpleNamespace(id="1", function=function)])


@pytest.mark.parametrize(("arguments", "options", "result"), [
    ('{"path": "a.txt"}', {}, "[a.txt] lines 0-1 of 1\nhello"),
    ('{"path": "a.txt"}', {"repair_calls": False}, "ERROR: unknown tool read_file<|channel|>json"),
    ("{}", {}, "ERROR: tool read_file failed: 'path'\nTraceback"),
    ("{}", {"strict_arguments": True}, "ERROR: tool read_file requires the argument 'path'"),
    ('{"path', {"strict_arguments": True}, "ERROR: tool read_file: arguments were not valid"),
])
def test_tool_calls_in_a_conversation(tmp_path, arguments, options, result):
    (tmp_path / "a.txt").write_text("hello")
    done = SimpleNamespace(content="Done.", tool_calls=None)
    client = _Scripted(_tool_call("read_file<|channel|>json", arguments), done)
    text, _ = run_chat_loop(client, "m", "system", "user", Sandbox(tmp_path),
                            max_tool_calls=3, **options)
    assert text == "Done."
    assert client.requests[1]["messages"][-1]["content"].startswith(result)


@pytest.mark.parametrize("send", [True, False])
def test_reasoning_is_sent_back_on_request(tmp_path, send):
    client = _Scripted(_tool_call("grep", '{"pattern": "x"}'),
                       SimpleNamespace(content="Done.", tool_calls=None))
    run_chat_loop(client, "m", "system", "user", Sandbox(tmp_path), max_tool_calls=3,
                  send_reasoning=send)
    assert ("reasoning" in client.requests[1]["messages"][2]) is send
