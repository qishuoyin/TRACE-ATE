"""Options, run directories, and every shipped configuration."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from conftest import REPO

from experiments.cli import _option_classes, main, model_settings
from experiments.config import add_flags, build, parse_int_list
from experiments.registry import EXPERIMENTS, MODELS
from experiments.sweeps.store import RunStore
from trace_ate.options import option


@dataclass
class ToyOptions:
    """Options of a made-up method, one of each kind."""

    rate: float = option(.1, "a rate")
    flag: bool = option(True, "a flag")
    tasks: list[int] | None = option(None, "tasks", scheduling=True)
    kind: str = option("a", "a kind", choices=("a", "b"))


def test_flags_and_config_values():
    assert parse_int_list("1,4-6") == [1, 4, 5, 6]
    parser = argparse.ArgumentParser()
    add_flags(parser, ToyOptions)
    values = vars(parser.parse_args(["--no-flag", "--tasks", "1-3"]))
    assert values == {"flag": False, "tasks": [1, 2, 3]}
    options, = build([ToyOptions], {**values, "rate": 1})
    assert (options.rate, options.flag) == (1.0, False)


@pytest.mark.parametrize("values", [{"typo": 1}, {"rate": "fast"}, {"kind": "c"}, {"flag": 1}])
def test_bad_values_are_refused(values):
    with pytest.raises(ValueError):
        build([ToyOptions], values)


def test_a_directory_holds_one_configuration(tmp_path):
    store = RunStore(tmp_path).open("m", {"rate": 1}, {"workers": 1})
    store.begin(1, 0)
    assert store.result(1, 0) is None                       # begun is not complete
    store.finish(1, 0, {"ate": .5})
    assert list(store.runs()) == [(1, 0)]
    RunStore(tmp_path).open("m", {"rate": 1}, {"workers": 8})     # speed may change
    with pytest.raises(SystemExit, match="rate: 1 -> 2"):
        RunStore(tmp_path).open("m", {"rate": 2})


@pytest.mark.parametrize("path", sorted((REPO / "experiments/configs").glob("*/*.json")),
                         ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_shipped_config_is_valid(path: Path):
    if path.parent.name == "models":
        for method in ("trace_agent", "direct_reading", "kir", "plan_execute", "prompt_rounds"):
            build(_option_classes(method), model_settings(path, method))
    elif path.stem != "benchmark":
        pytest.importorskip("torch")
        build(_option_classes(path.stem), json.loads(path.read_text()))


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_every_experiment_expands_to_valid_commands(name, capsys, monkeypatch):
    monkeypatch.chdir(REPO)
    if not EXPERIMENTS[name].runs:
        return
    assert main(["reproduce", name, "--dry-run"]) == 0
    commands = capsys.readouterr().out.splitlines()
    assert len(commands) == len(EXPERIMENTS[name].runs)
    assert len({c.split("--output ")[1].split()[0] for c in commands}) == len(commands)


def test_runs_shared_by_experiments_agree():
    seen = {}
    for experiment in EXPERIMENTS.values():
        for run in experiment.runs:
            assert seen.setdefault(run.output, run) == run


def test_every_model_has_a_settings_file():
    assert {p.stem for p in (REPO / "experiments/configs/models").glob("*.json")} == set(MODELS)
