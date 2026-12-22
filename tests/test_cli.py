import pytest
from conftest import MOCK, REPO

from experiments.cli import main


def test_demo(tmp_path, capsys):
    assert main(["demo", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "TRACE-Agent, target only" in out and "RMSE" in out


def test_flags_override_configs(demo, tmp_path):
    from experiments.sweeps.store import RunStore

    assert main(["run", "trace_agent", "--model-config",
                 str(REPO / "experiments/configs/models/qwen3_4b.json"),
                 "--opt-rounds", "1", "--runs", "1", "--tasks", "1", "--backend-factory", MOCK,
                 "--data", str(demo), "--output", str(tmp_path)]) == 0
    config = RunStore(tmp_path).config
    assert (config["model"], config["opt_rounds"]) == ("qwen3-4b-instruct", 1)


def test_reports_work_before_anything_ran(demo, tmp_path, capsys):
    assert main(["report", "main-llm", "gate", "estimator-choice", "news", "--outputs",
                 str(tmp_path), "--data", str(demo)]) == 0
    out = capsys.readouterr().out
    assert "Difference in means" in out and "no finished runs yet" in out
    assert "not available" in out


def test_list_and_errors(capsys):
    assert main(["list"]) == 0
    assert "Table 1, top" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no experiment"):
        main(["report", "nope"])
    with pytest.raises(SystemExit, match="not found"):
        main(["run", "trace_nn", "--data", "/nonexistent"])


def test_serve_command(capsys):
    main(["serve", str(REPO / "experiments/configs/models/gpt_oss_20b.json"), "/ckpt", "--dry-run"])
    out = capsys.readouterr().out
    assert out.startswith("vllm serve /ckpt --served-model-name gpt-oss-20b")
    assert "--reasoning-parser openai_gptoss" in out
