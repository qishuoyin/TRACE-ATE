"""Does an abstract say that the authors evaluated their work empirically?

This variable, ``E``, decides which papers have a different treatment effect in the
target. ``E = 1`` if some clause of the abstract states that the present work ran an
evaluation (experiments, simulations, benchmarks, user studies, measured performance) or
reports a finding from one. ``E = 0`` only means that the abstract makes no such claim.

The rules are regular expressions, applied clause by clause. They were fixed on abstracts
from 2016, which are not part of the target population, before any outcome was drawn.
Changing them changes the benchmark.
"""

from __future__ import annotations

import re
import unicodedata
from typing import NamedTuple

_PUNCT = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"}
)


def canonicalize(text: str) -> str:
    """Unify quotes, dashes and spaces. Everything else works on this text."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).translate(_PUNCT)).strip()


_ABBREV = re.compile(
    r"(?:\b(?:e\.g|i\.e|et al|etc|vs|cf|fig|figs|eq|eqs|resp|approx|sec|no|dr|mr|ms)"
    r"|\b[A-Z]|\d)\.$",
    re.I,
)
_SENT_END = re.compile(r'[.!?](?=\s+["(\[]?[A-Z0-9])')
_CLAUSE_END = re.compile(
    r";\s+|,\s+(?=(?:but|whereas|while|although|though|yet)\b)"
    r"|,\s+and\s+(?=(?:we|our|this|the proposed)\b)",
    re.I,
)


def clauses(text: str) -> list[tuple[int, int]]:
    """Start and end of every clause. Sentences are cut at semicolons and words like "but"."""
    cuts, start = [], 0
    for m in _SENT_END.finditer(text):
        if not _ABBREV.search(text[max(0, m.start() - 8) : m.end()]):
            cuts.append((start, m.end()))
            start = m.end()
    cuts.append((start, len(text)))
    out = []
    for s, e in cuts:
        pos = s
        for m in _CLAUSE_END.finditer(text, s, e):
            out.append((pos, m.start()))
            pos = m.end()
        out.append((pos, e))
    return [(s + len(text[s:e]) - len(text[s:e].lstrip()), e) for s, e in out if text[s:e].strip()]


def _rx(*alts: str) -> re.Pattern:
    """One pattern that matches any of the given ones, ignoring case."""
    return re.compile("|".join(f"(?:{a})" for a in alts), re.I)


RULES = {
    # Phrases that name a topic rather than an evaluation. They are blanked out first.
    "mask_topic": _rx(
        r"\b(?:optimal |bayesian |adaptive |sequential )?(?:experimental|experiment) designs?\b",
        r"\bdesign of experiments?\b",
        r"\bdesigning experiments?\b",
        r"\bthought experiments?\b",
        r"\bevaluation (?:metrics?|measures?|criteri(?:on|a)|scores?)\b",
        r"\b(?:hypothesis|statistical|significance|independence|two-sample|goodness-of-fit) test(?:s|ing)?\b",
        r"\bunit tests?\b",
        r"\btest(?:ing)? (?:for|whether)\b",
    ),
    # Words for an evaluation.
    "evidence": _rx(
        r"\b(?:experimental|empirical|numerical|simulation|computational|benchmark|evaluation)"
        r" (?:results?|evaluations?|stud(?:y|ies)|analys[ie]s|comparisons?|evidence|findings?|"
        r"experiments?|validations?|investigations?|demonstrations?|tests?|assessments?)\b",
        r"\b(?:numerical|computer|monte carlo) simulations?\b",
        r"\bsimulations\b",
        r"\bexperiments?\b",
        r"\bexperimentally\b",
        r"\bempirically\b",
        r"\buser stud(?:y|ies)\b",
        r"\bhuman (?:evaluations?|stud(?:y|ies)|judg(?:e)?ments?)\b",
        r"\bablations?\b",
        r"\bcase stud(?:y|ies)\b",
        r"\b(?:results|evaluations?|tests) (?:on|over|across|using)\b",
    ),
    # Verbs saying that something was done or found.
    "report": _rx(
        r"\b(?:show(?:s|ed|n|ing)?|demonstrat\w*|indicat\w*|confirm\w*|reveal\w*|suggest\w*|"
        r"illustrat\w*|validat\w*|verif\w*|support\w*|corroborat\w*|find|finds|found|achiev\w*|"
        r"outperform\w*|yield\w*|report\w*|present\w*|conduct\w*|perform(?:s|ed|ing)?|"
        r"carr(?:y|ies|ied) out|run|runs|ran|obtain\w*|highlight\w*|prove[sd]?|establish\w*|"
        r"exhibit\w*|attain\w*|improv\w*|surpass\w*|compar\w*|evaluat(?:e|es|ed|ing)|"
        r"test(?:s|ed|ing)?|provid\w*|give[sn]?|attest\w*|point\w* to|are encouraging|is effective|"
        r"assess\w*)\b"
    ),
    # A clause that begins like this reports a finding ("Empirically, our approach scales ...").
    "evidence_marker": _rx(
        r"^(?:empirically|experimentally|in (?:our |extensive |numerical |several )?"
        r"(?:experiments|simulations|evaluations?))\b"
    ),
    # The present work as the subject.
    "current": _rx(
        r"\b(?:we|our|us)\b",
        r"\bthis (?:paper|work|study|article|report|thesis|note)\b",
        r"\bthe (?:proposed|presented|new|resulting) \w+",
        r"\bhere\b",
    ),
    # Verbs for evaluating.
    "evaluate": _rx(
        r"\b(?:evaluat(?:e|es|ed|ing)|test(?:s|ed|ing)?|benchmark(?:ed|ing)|(?:we|to) benchmark|"
        r"validat(?:e|es|ed|ing)|compar(?:e|es|ed|ing)|assess(?:es|ed|ing)?|measur(?:e|es|ed|ing)|"
        r"experiment(?:s|ed|ing)? (?:with|on)|demonstrat\w*|illustrat\w*|verif(?:y|ies|ied|ying)|"
        r"comparisons? (?:on|over|across|against|with|to)|in comparison (?:to|with))\b",
        r"\b(?:show(?:s|ed|n|ing)?|demonstrat\w*|confirm\w*|verif\w*|illustrat\w*|establish\w*) "
        r"(?:\w+ ){0,3}(?:effectiveness|efficacy|performance|utility|usefulness|"
        r"advantages?|benefits?|superiority|competitiveness|scalability|efficiency)\b",
    ),
    "apply": _rx(r"\bappl(?:y|ies|ied|ying)\b"),
    # What an evaluation is done on. "Apply" counts only together with data.
    "data_ctx": _rx(
        r"\b(?:data[- ]?sets?|corpus|corpora|real[- ]world|real data|synthetic data|benchmark data|"
        r"images|videos|tweets|MNIST|CIFAR(?:-?10|-?100)?|ImageNet|Penn Treebank|WMT|SQuAD|UCI|"
        r"Atari|KITTI|COCO|Wikipedia|Twitter)\b"
    ),
    "ctx": _rx(
        r"\b(?:data[- ]?sets?|data|corpus|corpora|benchmarks?|tasks?|simulat\w*|participants|users|subjects|"
        r"annotators|crowd\w*|hardware|GPUs?|CPUs?|FPGAs?|chips?|testbeds?|real[- ]world|synthetic|"
        r"microcontrollers?|embedded|devices|sensors|leaderboards?|competitions?|challenges?|shared tasks?|"
        r"images|videos|texts|documents|sentences|tweets|games|robots?|instances|domains|"
        r"MNIST|CIFAR(?:-?10|-?100)?|ImageNet|Penn Treebank|WMT|SQuAD|UCI|Atari|KITTI|COCO|"
        r"Wikipedia|Twitter|languages)\b"
    ),
    # Performance measures.
    "perf": _rx(
        r"\b(?:accuracy|accuracies|F1|F-?(?:score|measure)|BLEU|ROUGE|METEOR|AUC|error rates?|"
        r"perplexity|speed-?ups?|throughput|latency|runtime|running time|frames per second|"
        r"state[- ]of[- ]the[- ]art (?:results|performance|accuracy)|best (?:performance|results?|accuracy|"
        r"scores?)|leaderboards?|ranked (?:first|\d+\w*)|orders? of magnitude (?:faster|speed-?ups?)|"
        r"(?:average|mean|median|test|classification|localization|prediction|reconstruction|word|character) "
        r"error(?:s| rates?)?)\b",
        r"\d+(?:\.\d+)?\s?(?:%|percent\b)",
        r"\b\d+(?:\.\d+)?x (?:faster|speed)",
    ),
    "finding_verb": _rx(
        r"\b(?:achiev\w*|obtain\w*|outperform\w*|improv\w*|reduc\w*|attain\w*|reach\w*|"
        r"surpass\w*|yield\w*|record\w*|deliver\w*|gain\w*|boost\w*)\b"
    ),
    # Statements about earlier work.
    "prior": _rx(
        r"\b(?:previous|prior|existing|earlier|past|recent|related|other) (?:work|works|stud(?:y|ies)|"
        r"research|literature|approaches|methods|papers|results|findings|experiments)\b",
        r"\b(?:has|have) been (?:shown|demonstrated|reported|observed)\b",
        r"\bit is (?:well )?known\b",
    ),
    # Plans, and evaluations that were not done.
    "future_scope": _rx(r"\bfuture (?:work|research|stud(?:y|ies)|directions?)\b"),
    "future": _rx(
        r"\bwill (?:be )?(?:\w+ )?(?:evaluat|test|validat|appl|compar|investigat|explor|conduct)\w*",
        r"\bwe (?:plan|intend|hope|aim) to\b",
        r"\bleft (?:for|to) future\b",
        r"\bremains? to be (?:seen|tested|evaluated|verified)\b",
        r"\b(?:could|can|may|might) (?:then )?be (?:evaluated|tested|validated|applied)\b",
    ),
    "negation": _rx(
        r"\b(?:(?:do|does|did|have|has) not|don't|doesn't|didn't|never|cannot|can't) (?:\w+ )?"
        r"(?:evaluat|test|validat|conduct|perform|run|provide|report|include|present)\w*",
        r"\bwithout (?:any )?(?:empirical |experimental |numerical )?(?:evaluation|validation|"
        r"experiments?|testing|verification|results)\b",
        r"\bno (?:empirical|experimental|numerical) (?:evaluation|validation|results|experiments?|evidence)\b",
        r"\b(?:is|are|was|were) not (?:\w+ )?(?:evaluated|tested|validated|conducted|performed)\b",
        r"\bnot (?:been )?(?:empirically )?(?:evaluated|tested|validated)\b",
        r"\bpurely theoretical\b",
    ),
}


class Evidence(NamedTuple):
    """The decision, the rule behind it, and the clause that it rests on.

    Only ``E`` enters the benchmark; the other fields are there to check a decision by hand.
    """

    E: int
    rule_id: str
    start: int
    end: int
    span: str


def _blank(text: str, rx: re.Pattern) -> str:
    """Replace matches by spaces, which keeps all positions."""
    return rx.sub(lambda m: " " * len(m.group(0)), text)


def _first(rx: re.Pattern, s: str) -> int | None:
    """Position of the first match."""
    m = rx.search(s)
    return m.start() if m else None


def _clause_rule(c: str) -> str | None:
    """The first rule that finds a claim in a clause, or None."""
    R = RULES
    if R["future"].search(c) or R["negation"].search(c):
        return None
    hits = []
    if R["evidence_marker"].search(c):
        hits.append(("evidence_phrase_report", 0))
    ev, rep = _first(R["evidence"], c), _first(R["report"], c)
    if ev is not None and rep is not None:
        hits.append(("evidence_phrase_report", min(ev, rep)))
    act = _first(R["evaluate"], c)
    if act is not None and R["ctx"].search(c):
        hits.append(("current_work_evaluation", act))
    app = _first(R["apply"], c)
    if app is not None and R["data_ctx"].search(c):
        hits.append(("current_work_evaluation", app))
    pf, fv = _first(R["perf"], c), _first(R["finding_verb"], c)
    if pf is not None and fv is not None and (R["current"].search(c) or R["ctx"].search(c)):
        hits.append(("performance_finding", min(pf, fv)))
    if not hits:
        return None
    rule, at = min(hits, key=lambda h: h[1])
    fs = _first(R["future_scope"], c)
    if fs is not None and fs <= at:
        return None
    pr = _first(R["prior"], c)
    if pr is not None and pr < at:  # the claim is about earlier work ...
        cur = _first(R["current"], c)
        if cur is None or cur > at:  # ... unless the present work is named before it
            return None
    return rule


def extract_empirical_evidence(abstract: str) -> Evidence:
    """Look for the first clause that claims an empirical evaluation."""
    text = canonicalize(abstract)
    masked = _blank(text, RULES["mask_topic"])
    for s, e in clauses(text):
        rule = _clause_rule(masked[s:e])
        if rule:
            return Evidence(1, rule, s, e, text[s:e])
    return Evidence(0, "no_explicit_evaluation", -1, -1, "")
