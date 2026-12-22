import json
import math

import numpy as np
import pandas as pd
import pytest

from experiments.analysis import compare, load_ates, score
from experiments.analysis.diagnostics import (
    difference_in_means_ates,
    estimator_scores,
    interval_coverage,
    nuisance_errors,
    pehe,
)
from experiments.analysis.estimators import classify, framework_shares
from experiments.analysis.gate import delta_sweep, errors_by_decision, gate_statistics
from experiments.analysis.noise import noise_floor
from experiments.analysis.paper import PAPER_TABLES, compare_with_paper
from experiments.analysis.posterior_shift import dispersion, intercept_correction, posterior_shift
from experiments.analysis.reports import Context
from experiments.analysis.rounds import budget_grid
from experiments.analysis.scoring import bootstrap, delta_method, peerread_bootstrap
from experiments.analysis.selection import select_learning_rate, shift_threshold_curve
from experiments.registry import EXPERIMENTS


def write_run(root, task, **result):
    """Write the result file of run 0 of a task, as a finished sweep would."""
    folder = root / f"task_{task}_run_0"
    folder.mkdir(parents=True)
    (folder / "result.json").write_text(json.dumps({"task": task, "run": 0, **result}))


def test_score_uses_the_median_run():
    truth = {1: 0.0, 2: 0.0}
    result = score({1: [.1, .3, 9.0], 2: [-.4]}, truth)
    assert result.rmse == pytest.approx(math.sqrt((.09 + .16) / 2))
    assert result.mae == pytest.approx(.35)
    assert (result.n_tasks, result.n_runs) == (2, 4)


def test_standard_errors_agree():
    rng = np.random.default_rng(0)
    errors = rng.normal(size=400)
    expected = pytest.approx(delta_method(errors), rel=.05)
    assert bootstrap(errors) == expected
    assert peerread_bootstrap(errors) == expected


def test_comparison_is_paired():
    rng = np.random.default_rng(0)
    truth = dict.fromkeys(range(21), 0.0)
    hard = {k: abs(rng.normal()) + .5 for k in truth}
    better = {k: v - .1 for k, v in hard.items()}
    result = compare(better, hard, truth)
    assert result.high < 0 and result.closer == 21
    assert compare(hard, hard, truth).difference == 0


@pytest.mark.parametrize("text, framework", [
    ("AIPW with a logistic propensity", "AIPW (doubly robust)"),
    ("Doubly\u2010robust estimator", "AIPW (doubly robust)"),
    ("Stabilized IPW", "IPW"), ("1:1 propensity score matching", "Propensity-score matching"),
    ("G-computation", "Outcome regression"), ("", "Other / unreported"),
    ("Logistic regression on the text", "Other / unreported")])
def test_framework_classification(text, framework):
    assert classify(text) == framework


def test_the_code_decides_if_the_description_does_not():
    assert classify("method", "dr = mu1 - mu0 + T * (Y - mu1) / p") == "AIPW (doubly robust)"
    assert classify("method", "a = f(np.ones(n)) - f(np.zeros(n))") == "Outcome regression"
    assert classify("Stabilized IPW", "mu1 - mu0 + r") == "IPW"


def test_agent_diagnostics(sweep, bench):
    gate = sweep("trace_agent", "gate", opt_rounds=2)
    target = sweep("trace_agent", "target", opt_rounds=2, transfer_arm="target_only")
    topup = sweep("trace_agent", "topup", opt_rounds=2, transfer_arm="transfer",
                  reuse_source_from=str(gate))
    reuse = sweep("trace_agent", "reuse", opt_rounds=2, transfer_arm="reuse",
                  reuse_source_from=str(gate))
    truth = bench.truth
    assert set(gate_statistics(gate)["arm"]) == {"pi", "mu"}
    assert set(errors_by_decision([gate], [target], bench)["quantity"]) == {
        "factual", "counterfactual", "propensity"}

    # The offline sweep must agree with real runs at both extremes and at the run's delta.
    offline = delta_sweep(gate, truth, topup=topup).set_index("delta")["rmse"]
    for delta, output in ((-math.inf, reuse), (.01, gate), (math.inf, topup)):
        assert offline[delta] == pytest.approx(score(load_ates(output), truth).rmse)

    scores = estimator_scores(gate, truth)
    assert scores["AIPW"].rmse == pytest.approx(score(load_ates(gate), truth).rmse)
    assert 0 <= interval_coverage(gate, truth)["coverage"] <= 1
    assert pehe(gate, bench)["pehe_zero"] > 0
    assert nuisance_errors(gate, bench)["propensity"] < .1
    assert set(difference_in_means_ates(bench)) == set(truth)


def test_budget_grid_ends_at_the_learned_context(sweep, bench):
    options = {"setting": "source_only"}
    learned = sweep("trace_agent", "learned", options, opt_rounds=2)
    grid = budget_grid(sweep("prompt_rounds", "replay", options, learned_from=str(learned),
                             budgets=[0, 2]), bench)
    assert list(grid.index) == list(grid.columns) == [0, 2, "oracle"]
    assert grid.loc[2, 2] == pytest.approx(score(load_ates(learned), bench.source_truth).rmse)


def test_learning_rate_selection_uses_the_final_stage(tmp_path):
    losses = {1e-4: (0.1, 0.9), 1e-3: (5.0, 0.8)}
    for rate, (source, target) in losses.items():
        write_run(tmp_path / str(rate), 1, ate=0,
                  val_loss={"pi": {"source": source, "target": target}})
    paths = {rate: tmp_path / str(rate) for rate in losses}
    assert select_learning_rate(paths, preferred=1e-4) == 1e-3
    assert select_learning_rate({1e-4: paths[1e-3], 1e-3: paths[1e-3]}, preferred=1e-3) == 1e-3


def test_shift_threshold_curve(tmp_path):
    for task, shift in ((1, .2), (2, .1)):
        write_run(tmp_path / "pool", task, ate=1.0, shift_gate={"shift": shift})
        write_run(tmp_path / "separate", task, ate=0.0, shift_gate={"shift": shift})
    curve = shift_threshold_curve(tmp_path / "pool", tmp_path / "separate")
    assert [(t, n, ates[1], ates[2]) for t, n, ates in curve] == [
        (0.0, 0, 0.0, 0.0), (.1, 1, 0.0, 1.0), (.2, 2, 1.0, 1.0)]


def test_noise_floor_of_the_oracle_estimator(bench):
    frame = noise_floor(bench, draws=400).set_index("estimator")
    assert frame.loc["AIPW, true propensity and arm means", "rms_bias"] < .02


def test_a_run_without_a_result_counts_as_unreported(tmp_path):
    write_run(tmp_path, 1, ate=0, method="Stabilized IPW")
    (tmp_path / "task_2_run_0").mkdir()
    shares = framework_shares(tmp_path)
    assert (shares["IPW"], shares["Other / unreported"]) == (50, 50)


def test_comparison_with_the_paper():
    frame = pd.read_csv(PAPER_TABLES / "main-ml.csv")
    assert compare_with_paper(frame, "main-ml").startswith(
        "Compared with the paper: 14 of 14 numbers agree.")
    frame.iloc[0, 1] = "0.0626 (0.0088)"            # a standard error may differ by 1
    frame.iloc[1, 1] = "-"                          # not run yet
    text = compare_with_paper(frame, "main-ml")
    assert "11 of 12" in text and "0.0626, in the paper 0.0625" in text
    assert compare_with_paper(frame, "not in the paper") == ""


def test_paper_tables_have_the_rows_and_columns_of_the_reports(demo, tmp_path):
    """A wrong label would silently leave out numbers from the comparison."""
    context = Context(tmp_path / "outputs", demo)
    for path in sorted(PAPER_TABLES.glob("*.csv")):
        name, _, number = path.stem.partition("_")
        paper = pd.read_csv(path, dtype=str)
        if name in ("prompt-rounds", "estimator-choice", "gate-threshold", "shift-threshold",
                    "news", "peerread-llm", "peerread-ml", "estimators") or number:
            continue        # these tables are empty without runs or data
        frame = EXPERIMENTS[name].report(context)[0].frame
        assert set(paper.columns) <= set(frame.columns), name
        assert set(paper.iloc[:, 0]) <= set(frame.iloc[:, 0]), name


def test_calibration_of_a_source_model():
    rng = np.random.default_rng(0)
    p = rng.uniform(.2, .8, 20_000)
    shifted = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + .5)))
    y = (rng.uniform(size=len(p)) < shifted).astype(int)
    assert intercept_correction(y, p) == pytest.approx(.5, abs=.05)
    groups = rng.integers(0, 200, len(p))
    assert dispersion(y, shifted, groups) == pytest.approx(1, abs=.3)


def test_posterior_shift_report(tmp_path):
    rng = np.random.default_rng(0)
    topics = np.repeat(np.arange(12), 60)
    Z, offsets = rng.normal(size=(len(topics), 3)), np.linspace(-2, 2, 12)
    T = rng.uniform(size=len(topics)) < 1 / (1 + np.exp(-offsets[topics]))
    Y = rng.integers(0, 2, len(topics))
    (tmp_path / "clusters").mkdir()
    np.save(tmp_path / "clusters/pca_scores.npy", Z)
    np.savez(tmp_path / "clusters/assignments.npz", labels=topics)
    np.savez(tmp_path / "clusters/treatment_global.npz", T=T, mu0=Y, mu1=1 - Y)
    np.savez(tmp_path / "clusters/propensity_global.npz", cluster_constants=offsets)
    (tmp_path / "benchmark").mkdir()
    for task, topic in enumerate((0, 6, 11), 1):
        for name, rows in (("target", topics == topic), ("source", topics != topic)):
            np.save(tmp_path / f"benchmark/indices_{name}_sim_{task}.npy", np.flatnonzero(rows))
    by_task, by_topic = posterior_shift(tmp_path)
    treatment = by_task.iloc[0]
    assert treatment["Correction, target"] > 3 * treatment["Correction, source"]
    assert treatment["Correlation with design"] > .9
    assert by_topic.iloc[0]["By topic"] > 3 * by_topic.iloc[0]["Random groups"]
