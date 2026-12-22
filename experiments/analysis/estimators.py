"""Which causal estimator did a planning agent choose? (Table 4)"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from experiments.sweeps.store import RunStore

# The first match counts, so "AIPW with a logistic propensity" is AIPW and not IPW.
FRAMEWORKS = (
    ("AIPW (doubly robust)", r"\baipw\b|augmented|doubl[ey][- ]robust|\bdr\b|dr[- ]?learner|tmle"
                             r"|double (?:machine|ml)|\bdml\b"),
    ("Propensity-score matching", r"match"),
    ("IPW", r"\bs?ipt?w\b|inverse[- ](?:probability|propensity)|h[aá]jek|horvitz|"
            r"propensity[- ](?:score )?weight"),
    ("Outcome regression", r"outcome[- ](?:regression|model)|g[- ]?(?:computation|formula)|"
                           r"[stx][- ]learner|regression adjustment|plug[- ]?in"),
)
OTHER = "Other / unreported"
# If the description names no estimator, the agent's code may show it: a correction added to
# mu1 - mu0, or predictions for everyone treated and for everyone untreated.
CODE = (("AIPW (doubly robust)", r"mu_?1\s*-\s*mu_?0\s*\+"),
        ("Outcome regression", r"(?s)np\.zeros\(.*np\.ones\(|np\.ones\(.*np\.zeros\("))


def classify(method: str, code: str = "") -> str:
    """Name the estimator, given the agent's description of its method and its last program."""
    # Models often write other characters than the usual hyphen.
    text = re.sub(r"[\u2010-\u2015]", "-", (method or "").lower()).replace("_", " ")
    named = (name for name, pattern in FRAMEWORKS if re.search(pattern, text))
    seen = (name for name, pattern in CODE if re.search(pattern, code))
    return next(named, None) or next(seen, OTHER)


def last_program(run_dir: Path) -> str:
    """The last Python program that the executing agent ran, or an empty string."""
    path = run_dir / "transcript.json"
    calls = json.loads(path.read_text()).get("executor", []) if path.exists() else []
    programs = [call["args"].get("code") for call in calls
                if call.get("tool") == "python" and isinstance(call.get("args"), dict)]
    return next((str(code) for code in reversed(programs) if code), "")


def framework_shares(output: Path | str) -> pd.Series:
    """How often each estimator was chosen, in percent of the runs that were started."""
    chosen = pd.Series([
        classify(r.get("method", ""),
                 last_program(Path(output) / f"task_{r['task']}_run_{r['run']}"))
        for r in RunStore(output).results()])
    started = len(list(Path(output).glob("task_*_run_*")))
    counts = chosen.value_counts().reindex([name for name, _ in FRAMEWORKS] + [OTHER],
                                           fill_value=0)
    counts[OTHER] += started - len(chosen)      # runs that ended without a result
    return 100 * counts / started
