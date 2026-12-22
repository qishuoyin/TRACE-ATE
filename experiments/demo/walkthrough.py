"""``python -m experiments demo``: three methods on the tiny benchmark."""

from __future__ import annotations

from pathlib import Path

from experiments.analysis import load_ates, score
from experiments.cli import main
from experiments.datasets import TraceBench

from .benchmark import make_demo_benchmark

MOCK = "experiments.demo.mock_llm:MockLLM"


def run_demo(folder: Path) -> int:
    """Run TRACE-Agent, its target-only variant and TRACE-NN, and print their estimates."""
    root = make_demo_benchmark(folder / "data")
    runs = {"TRACE-Agent": ["trace_agent", "--backend-factory", MOCK, "--runs", "1"],
            "TRACE-Agent, target only": ["trace_agent", "--backend-factory", MOCK, "--runs", "1",
                                         "--transfer-arm", "target_only"]}
    try:
        import torch
    except ImportError:
        print("(PyTorch is not installed; skipping TRACE-NN)")
    else:
        # These networks are tiny; more threads would only slow them down.
        torch.set_num_threads(min(2, torch.get_num_threads()))
        runs["TRACE-NN"] = ["trace_nn", "--width", "32", "--r-bar", "4", "--sparsity", "16",
                            "--target-sparsity", "8", "--m-source", "40", "--m-target", "20",
                            "--learning-rate", "1e-3"]
    truth, rows = TraceBench(root).truth, []
    for i, (label, command) in enumerate(runs.items(), 1):
        output = folder / "runs" / f"{i}_{command[0]}"
        if main(["run", *command, "--data", str(root), "--output", str(output)]):
            return 1
        rows.append((label, load_ates(output)))
    print(f"\n{'':<26}" + "".join(f"{f'task {k}':>10}" for k in truth) + f"{'RMSE':>10}")
    print(f"{'true ATE':<26}" + "".join(f"{v:>10.3f}" for v in truth.values()))
    for label, ates in rows:
        print(f"{label:<26}" + "".join(f"{ates[k][0]:>10.3f}" for k in truth)
              + f"{score(ates, truth).rmse:>10.3f}")
    print(f"\nThe model here is a scripted stand-in on synthetic stories, so these numbers show "
          f"that the\npipeline works, not how well. Look around in {folder / 'runs'}: learned "
          "contexts, gate\ndecisions, nuisances and transcripts are all plain files.")
    return 0
