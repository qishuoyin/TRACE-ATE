"""The Python examples in the README run as printed."""

import re

import pandas as pd
import pytest
from conftest import REPO

from experiments.demo.benchmark import make_demo_benchmark
from trace_ate import ServerOptions

EXAMPLES = re.findall(r"```python\n(.*?)```", (REPO / "README.md").read_text(), re.S)


def test_text_example(tmp_path, monkeypatch):
    task = make_demo_benchmark(tmp_path / "demo") / "tasks" / "task_1"
    # The scripted model takes the place of the server.
    monkeypatch.setattr("trace_ate.ServerOptions", lambda **_: ServerOptions(
        model="demo", backend_factory="experiments.demo.mock_llm:MockLLM"), raising=False)
    monkeypatch.chdir(tmp_path)
    names = {"source": pd.read_csv(task / "source.csv"), "target": pd.read_csv(task / "target.csv")}
    exec(EXAMPLES[0], names)
    assert names["result"]["ci_low"] < names["result"]["ate"] < names["result"]["ci_high"]


def test_numerical_example():
    pytest.importorskip("torch")
    names = {}
    exec(EXAMPLES[1], names)
    assert names["result"]["ate"] == pytest.approx(2.0, abs=0.25)
