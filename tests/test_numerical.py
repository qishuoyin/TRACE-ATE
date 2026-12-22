import numpy as np
import pytest

torch = pytest.importorskip("torch")

from baseline_external.checkouts import import_l1tcl  # noqa: E402
from experiments.datasets.simulation import Simulation, prepare_simulation  # noqa: E402
from experiments.sweeps.numerical import (  # noqa: E402
    NumericalSweepOptions,
    config_class,
    run_numerical_sweep,
)
from experiments.sweeps.store import RunStore  # noqa: E402
from trace_ate.core import Domain, Task  # noqa: E402
from trace_ate.neural import Fiddle, FiddleConfig, TraceNN, TraceNNConfig  # noqa: E402
from trace_ate.neural.projections import StartVectors, gated_projection  # noqa: E402

SMALL = dict(epochs=8, width=16, r_bar=4, sparsity=8, target_sparsity=4, m_source=40,
             m_target=15, m=40, depth=2, adam_epochs=2, sgd_epochs=2)


def small(method, **changes):
    fields = config_class(method).__dataclass_fields__
    return config_class(method)(**{k: v for k, v in {**SMALL, **changes}.items() if k in fields})


def run(method, demo, output, changes=None, **sweep):
    """Run a small version of a method on the demo benchmark; returns its results."""
    options = NumericalSweepOptions(**{"runs": 1, "device": "cpu", **sweep})
    config = small(method, **(changes or {}))
    assert run_numerical_sweep(method, config, options, data=demo, output=output) == 0
    return RunStore(output).results()


@pytest.mark.parametrize("method", ["trace_nn", "finetune_vanilla", "finetune_lasso",
                                    "fiddle_source", "fiddle_target", "fiddle_pooled",
                                    "fiddle_source_ate"])
def test_method_runs_and_is_reproducible(method, demo, tmp_path):
    first, second = (run(method, demo, tmp_path / name) for name in "ab")
    assert [r["ate"] for r in first] == [r["ate"] for r in second]
    assert all(np.isfinite(r["ate"]) and r["val_loss"] for r in first)


@pytest.mark.parametrize("method", ["l1tcl_tarnet", "l1tcl_dragonnet", "tarnet_pooled"])
def test_l1tcl_trims_like_its_authors(method, demo, tmp_path):
    try:
        import_l1tcl()
    except ImportError as exc:
        pytest.skip(str(exc))
    results = run(method, demo, tmp_path)
    # The default of the authors' estimator.
    assert results[0]["policy"] == {"clip": None, "trim": .05}


def test_tasks_and_runs_are_seeded_independently(demo, tmp_path):
    together = run("fiddle_target", demo, tmp_path / "a")
    alone = run("fiddle_target", demo, tmp_path / "b", tasks=[2])
    assert alone[0]["ate"] == together[1]["ate"]            # per_task: order is irrelevant
    seeds = run("fiddle_target", demo, tmp_path / "c", runs=2, seeds=[1, 2], tasks=[1])
    assert seeds[0]["ate"] != seeds[1]["ate"]


def test_projection_borrows_only_from_a_similar_source():
    rng = np.random.default_rng(0)
    source, near = rng.normal(size=(200, 10)), rng.normal(size=(200, 10))
    assert gated_projection(near, source, 3, 1.0).borrow
    assert not gated_projection(near * 5, source, 3, 1.0).borrow


def test_start_vectors_of_the_factor_estimation():
    fixed, arpack = StartVectors(), StartVectors("arpack")
    assert np.array_equal(fixed.next(5, np.float64), fixed.next(5, np.float64))
    first = arpack.next(3, np.float64)
    # LAPACK's dlarnv(2, [1, 3, 5, 7], 3), from which ARPACK starts.
    expected = [0.3957424639187579, 0.0008649603975001696, -0.9227205789982591]
    assert np.allclose(first, expected, atol=1e-15)
    assert not np.array_equal(first, arpack.next(3, np.float64))
    assert arpack.next(3, np.float32).dtype == np.float32


@pytest.mark.parametrize("changes", [{"row_generator": "torch"}, {"factor_start": "arpack"}])
def test_random_number_options_change_results_reproducibly(changes, demo, tmp_path):
    ates = [run("trace_nn", demo, tmp_path / name, extra, tasks=[1])[0]["ate"]
            for name, extra in (("a", {}), ("b", changes), ("c", changes))]
    assert ates[0] != ates[1] and ates[1] == ates[2]


def test_transfer_beats_source_only_after_an_outcome_shift():
    rng = np.random.default_rng(1)

    def domain(n, shift):
        X = rng.normal(size=(n, 20)).astype(np.float32)
        T = rng.binomial(1, .5, n)
        return Domain(X, T, X[:, 0] + T * (1 + shift) + .1 * rng.normal(size=n), np.arange(n))

    task = Task(1, domain(1500, 0), domain(400, 2), 3.0, 1.0)
    torch.manual_seed(0)
    np.random.seed(0)
    kwargs = dict(epochs=40, learning_rate=3e-3, r_bar=4, sparsity=20, width=32, depth=2)
    ours = TraceNN(TraceNNConfig(target_sparsity=20, **kwargs), device="cpu").fit(task)
    source = Fiddle(FiddleConfig(train="source", **kwargs), device="cpu").fit(task)
    assert abs(np.mean(ours.mu1 - ours.mu0) - 3) < .6
    assert abs(np.mean(source.mu1 - source.mu0) - 1) < .6


def test_simulation_design(tmp_path):
    prepare_simulation(tmp_path, p_values=[30], n_target_values=[400], n_source=400,
                       repetitions=3)
    bench = Simulation(tmp_path, p=30, n_target=400)
    assert bench.ids == [0, 1, 2] and bench.load(0).source.X.shape == (400, 30)
    assert np.mean([bench.oracle_ate(k) for k in bench.ids]) == pytest.approx(4, abs=.3)
