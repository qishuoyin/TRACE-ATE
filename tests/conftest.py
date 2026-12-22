from pathlib import Path

import pytest

from experiments.datasets import TraceBench
from experiments.demo.benchmark import make_demo_benchmark

REPO = Path(__file__).resolve().parents[1]
MOCK = "experiments.demo.mock_llm:MockLLM"


@pytest.fixture(scope="session")
def demo(tmp_path_factory) -> Path:
    return make_demo_benchmark(tmp_path_factory.mktemp("demo"), n_source=160, n_target=60)


@pytest.fixture(scope="session")
def bench(demo) -> TraceBench:
    return TraceBench(demo)


@pytest.fixture(autouse=True)
def _one_thread():
    """Tiny networks run far slower with many threads than with one."""
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)


@pytest.fixture
def sweep(demo, tmp_path):
    """Run an LLM method on the demo benchmark; returns its output directory."""
    from experiments.sweeps.llm import LLM_METHODS, LLMSweepOptions, run_llm_sweep
    from trace_ate.agent.llm import ServerOptions

    def run(method, name=None, sweep_options=None, **options) -> Path:
        output = tmp_path / (name or method)
        failures = run_llm_sweep(method, LLM_METHODS[method].Options(**options),
                                 ServerOptions(backend_factory=MOCK),
                                 LLMSweepOptions(**{"runs": 1, **(sweep_options or {})}),
                                 data=demo, output=output)
        assert failures == 0
        return output

    return run
