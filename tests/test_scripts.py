"""The scripts in scripts/, and the choice of runs behind them."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import REPO

from experiments.cli import main
from experiments.registry import EXPERIMENTS, MODELS

SCRIPTS = REPO / "scripts"


def reproduce(capsys, *args: str) -> list[str]:
    """The commands that ``reproduce --dry-run`` prints."""
    assert main(["reproduce", *args, "--dry-run"]) == 0
    return capsys.readouterr().out.splitlines()


def output(command: str) -> str:
    return command.split("--output ")[1].split()[0]


def test_runs_shared_by_experiments_are_launched_once(capsys):
    both = reproduce(capsys, "main-ml", "estimators")
    expected = {r.output for name in ("main-ml", "estimators") for r in EXPERIMENTS[name].runs}
    assert len(both) == len(expected)
    assert len(reproduce(capsys, "all")) == len({r.output for e in EXPERIMENTS.values()
                                                 for r in e.runs})


def test_runs_can_be_chosen_by_kind_and_model(capsys):
    llm = reproduce(capsys, "all", "--kind", "llm")
    statistical = reproduce(capsys, "all", "--kind", "statistical")
    assert all("--model-config" in c for c in llm)
    assert not any("--model-config" in c for c in statistical)
    assert len(llm) + len(statistical) == len(reproduce(capsys, "all"))

    qwen = reproduce(capsys, "all", "--kind", "llm", "--model", "qwen3_4b")
    assert qwen and all("models/qwen3_4b.json" in c for c in qwen)
    # Statistical runs on another model's hidden states are skipped; the others are kept.
    kept = {output(c) for c in reproduce(capsys, "hidden-states", "--kind", "statistical",
                                         "--model", "qwen3_4b")}
    assert kept and all("/hidden/qwen3_4b/" in path for path in kept)


def test_experiments_name_the_benchmarks_they_need(capsys):
    def needs(*names):
        assert main(["list", *names, "--benchmarks"]) == 0
        return capsys.readouterr().out.split()

    assert needs("main-llm") == ["tracebench"]
    assert needs("hidden-states") == ["tracebench", "hidden-states"]
    assert needs("posterior-shift") == ["tracebench"]
    assert needs("news", "peerread-ml") == ["peerread", "news"]


def test_every_model_names_its_checkpoint():
    for model in MODELS:
        settings = json.loads((REPO / f"experiments/configs/models/{model}.json").read_text())
        assert settings["checkpoint"] and settings["hidden_states_family"]


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def script(tmp_path, command: list[str], **settings: str) -> subprocess.CompletedProcess:
    """Run a script from another folder, in an environment that is this Python."""
    env_folder = tmp_path / "env"
    (env_folder / "bin").mkdir(parents=True, exist_ok=True)
    (env_folder / "bin/activate").write_text(f'PATH="{Path(sys.executable).parent}:$PATH"\n')
    env = {name: value for name, value in os.environ.items() if not name.startswith("SLURM_")}
    env |= {"ENV": str(env_folder), "PYTHONDONTWRITEBYTECODE": "1", **settings}
    return subprocess.run([command[0], str(SCRIPTS / command[1]), *command[2:]],
                          capture_output=True, text=True, env=env, cwd=tmp_path, timeout=300)


@needs_bash
def test_pipeline_submits_each_part_after_the_data_it_needs(tmp_path):
    if (REPO / "data/peerread/COMPLETE").exists():
        pytest.skip("PeerRead is built in this checkout, so step 3 has nothing to do")
    result = script(tmp_path, ["bash", "pipeline.sh", "--dry-run"],
                    EXPERIMENTS="peerread-llm peerread-ml", MODELS="qwen3_4b deepseek_v4")
    assert result.returncode == 0, result.stderr
    submitted = [line for line in result.stdout.splitlines() if line.startswith("<")]
    statistical = len({r.output for name in ("peerread-llm", "peerread-ml")
                       for r in EXPERIMENTS[name].runs if r.model is None})
    assert len(submitted) == 4
    assert submitted[0] == (
        "<1>  sbatch --export=ALL,BENCHMARKS=peerread scripts/3_build_benchmarks.sh")
    assert submitted[1].startswith(
        f"<2>  sbatch --dependency=afterok:<1> --array=1-{statistical}%20")
    assert submitted[1].endswith("scripts/4_run_statistical.sh")
    assert submitted[2:] == [
        "<3>  sbatch --dependency=afterok:<1> --export=ALL,MODEL=qwen3_4b scripts/5_run_llm.sh",
        "<4>  sbatch --dependency=afterok:<1> --gres=gpu:2 --export=ALL,MODEL=deepseek_v4 "
        "scripts/5_run_llm.sh"]


@needs_bash
def test_pipeline_submits_only_the_parts_asked_for(tmp_path):
    result = script(tmp_path, ["bash", "pipeline.sh", "llm", "--dry-run"],
                    EXPERIMENTS="peerread-llm", MODELS="qwen3_4b")
    assert result.returncode == 0, result.stderr
    assert [line for line in result.stdout.splitlines() if line.startswith("<")] == [
        "<1>  sbatch --export=ALL,MODEL=qwen3_4b scripts/5_run_llm.sh"]
    result = script(tmp_path, ["bash", "pipeline.sh", "everything"])
    assert result.returncode != 0 and "unknown part" in result.stderr


@needs_bash
def test_array_task_runs_its_own_line(tmp_path):
    commands = tmp_path / "commands.txt"
    commands.write_text("echo first\necho second\n")
    result = script(tmp_path, ["bash", "4_run_statistical.sh"], COMMANDS=str(commands),
                    SLURM_ARRAY_TASK_ID="2")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "second"


@needs_bash
def test_scripts_reject_unknown_settings(tmp_path):
    result = script(tmp_path, ["bash", "3_build_benchmarks.sh"], BENCHMARKS="nonexistent")
    assert result.returncode != 0 and "unknown benchmark" in result.stderr


def test_steps_run_in_the_shell_are_plain_sh():
    for name in ("1_setup.sh", "2_download.sh", "6_report.sh"):
        path = SCRIPTS / name
        assert path.read_text().startswith("#!/bin/sh\n")
        assert subprocess.run(["sh", "-n", str(path)]).returncode == 0


def test_steps_submitted_to_slurm_say_what_they_request():
    for path in SCRIPTS.glob("[345]_*.sh"):
        text = path.read_text()
        assert text.startswith("#!/bin/bash\n") and "#SBATCH --output=outputs/logs/" in text
        assert f"sbatch scripts/{path.name}" in text or f"scripts/{path.name}" in text


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="needs shellcheck")
def test_scripts_pass_shellcheck():
    result = subprocess.run(["shellcheck", "-x", *map(str, sorted(SCRIPTS.glob("*.sh")))],
                            capture_output=True, text=True, cwd=REPO)
    assert result.returncode == 0, result.stdout
