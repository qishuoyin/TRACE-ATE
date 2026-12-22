import pandas as pd
import pytest

from experiments.sweeps.store import RunStore
from trace_ate.agent.tools import Sandbox
from trace_ate.baselines import direct_reading, kir, plan_execute
from trace_ate.baselines.direct_reading import RowReader


@pytest.mark.parametrize("method", ["direct_reading", "kir", "plan_execute"])
def test_baseline_runs(sweep, method):
    results = RunStore(sweep(method)).results()
    assert [r["task"] for r in results] == [1, 2]
    assert all(isinstance(r["ate"], float) for r in results)


def test_plan_execute_leaves_no_copy_of_the_data(sweep):
    output = sweep("plan_execute")
    assert not list(output.rglob("target.csv"))
    assert (output / "task_1_run_0" / "plan.md").is_file()


@pytest.mark.parametrize("text, ate", [
    ('<answer>{"ate": -0.2}</answer>', -.2), ("FINAL_ATE: 1e-2", .01), ("no idea", None),
    ('<answer>{"ate": NaN}</answer>', None),
    ('<tool_call>{"name": "read"}</tool_call>', None)])
def test_answer_parsing(text, ate):
    answer = direct_reading.parse_answer(text)
    assert (answer and answer["ate"]) == ate


def test_row_reader_pages_and_records_coverage():
    frame = pd.DataFrame({"post_id": range(50), "story": ["x" * 300] * 50})
    reader = RowReader({"target.csv": frame}, limit=4000)
    text = reader.read(None, {"file": "target.csv", "start": 0, "n": 50})
    assert len(text) <= 4000 and "continue with start=" in text
    start = int(text.rsplit("start=", 1)[1].split("]")[0])
    assert reader.coverage()["target.csv"]["rows_seen"] == start
    assert "unknown file" in reader.read(None, {"file": "other.csv"})


def test_key_phrases_cannot_leak_labels():
    reply = '{"phrases": ["YTA obviously", "T=1", "Loud Dinner|Fight", "loud dinner fight"]}'
    assert kir.normalize_phrases(reply, char_cap=50, max_phrases=3) == ("loud dinner fight", False)
    assert kir.normalize_phrases("oops", char_cap=50, max_phrases=3) == ("unknown", True)


def test_result_file_beats_the_final_message(tmp_path):
    assert plan_execute.read_result(tmp_path, "FINAL_ATE: 0.3")["ate"] == .3
    (tmp_path / "result.json").write_text('{"ate": 0.1, "method": "AIPW"}')
    result = plan_execute.read_result(tmp_path, "FINAL_ATE: 0.3")
    assert (result["ate"], result["method"]) == (.1, "AIPW")


def test_sandbox_confines_files_and_time(tmp_path):
    (tmp_path / "box").mkdir()
    (tmp_path / "secret.txt").write_text("truth")
    box = Sandbox(tmp_path / "box", python_timeout=2)
    for reply in (box.read_file("../secret.txt"), box.grep("truth", "..")):
        assert "outside the sandbox" in reply
    assert "2" in box.python("print(1 + 1)")
    assert "timed out" in box.python("while True: pass", timeout=1).lower()
