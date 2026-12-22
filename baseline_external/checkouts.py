"""Find and import the code that ``setup.sh`` downloaded."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ENV_VAR = "TRACE_ATE_BASELINE_EXTERNAL"


def checkout_dir() -> Path:
    """The folder with the downloads: this one, unless the environment variable is set."""
    if os.environ.get(ENV_VAR):
        return Path(os.environ[ENV_VAR])
    return Path(__file__).resolve().parent


def _require(path: Path, name: str) -> Path:
    """Return ``path``, or explain how to download what is missing."""
    if not path.is_file():
        raise ImportError(
            f"{name} is not installed (looked for {path}). Run "
            f"`bash baseline_external/setup.sh`, or point {ENV_VAR} at the "
            "directory that holds the checkout. See the section External baselines of README.md.")
    return path


def import_l1tcl():
    """Import the networks of l1-TCL."""
    root = checkout_dir() / "L1-TCL" / "TCL"
    _require(root / "experiment" / "models.py", "l1-TCL")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))      # their files import each other by top-level name
    from experiment import models

    return models


def import_causalbert():
    """Import the ``CausalBert`` module."""
    # Recent versions of transformers replace some layers by compiled ones, which they download.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    path = _require(checkout_dir() / "causal-bert-pytorch" / "CausalBert.py", "CausalBERT")
    spec = importlib.util.spec_from_file_location("CausalBert", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["CausalBert"] = module      # transformers looks the class up by module name
    spec.loader.exec_module(module)
    return module
