"""How the prompts of TRACE-Agent describe a data set.

The structure of every prompt is fixed (:mod:`trace_ate.agent.prompts`). What the rows,
the treatment and the outcome are is described by a :class:`Wording`. To apply
TRACE-Agent to other texts, write a ``Wording`` for them and add it to ``WORDINGS``::

    WORDINGS["reviews"] = Wording(row="review", rows="reviews", ...)

Then pass ``prompt_wording="reviews"``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Wording:
    """The parts of the prompts that depend on the data."""

    row: str                # what one row is, e.g. "post"
    rows: str               # its plural
    text: str               # what a query calls the row's text, e.g. "story"
    a_text: str             # "Now here is <a_text>:"
    group: str              # what a population is called, e.g. "community"
    pipeline: str           # "a causal-inference pipeline on <pipeline>"
    placeholder: str        # "<<< <placeholder> >>>" stands for the text in a template
    context_pi: str         # the context from which the search for the propensity starts
    context_mu: str         # the same for the outcomes
    target_segment: str     # how the target differs from the source
    ask_pi: str             # the question that asks for the propensity
    ask_mu: str             # the question that asks for both outcomes
    reflection_mu: str = ""  # more advice on revising an outcome context


# TRACE-Bench. ``T`` is assigned by an automated process that reads the post; it is not
# something the author did. ``Y = 1`` means that the reviewer finds the author at fault
# (verdicts YTA and ESH).
TREATMENT_FRAMING = (
    "an automated process decided, based on the post's content, whether the "
    "reviewer judging the post was shown the post's top-voted comment (T=1) "
    "or a random comment (T=0)"
)


def _tracebench(posts: str, verdicts: str, corpus: str, pipeline: str, post: str) -> Wording:
    """A wording for TRACE-Bench; the arguments name the posts and the forum."""
    return Wording(
        row="post", rows="posts", text="story", a_text="a story", group="community",
        pipeline=pipeline, placeholder=f"the full text of one {post}",
        context_pi=(
            f"You estimate treatment-assignment probabilities for {posts}. "
            f"For each post, {TREATMENT_FRAMING}. "
            "Your job is to read the post text and estimate the probability "
            "that this post was assigned T=1; report a calibrated percentage, "
            "not a hard classification."),
        context_mu=(
            f"You estimate {verdicts} probabilities for {posts}. "
            "A reviewer reads each post and delivers a "
            "verdict that either finds fault (YTA 'you're the asshole' or "
            "ESH 'everyone sucks here' -- coded Y=1) or finds no fault (NTA "
            "'not the asshole' or NAH 'no assholes here' -- coded Y=0); "
            f"before judging, {TREATMENT_FRAMING}. "
            "Your job is to estimate the probability of a FAULT verdict "
            "(Y=1) under each condition -- mu1 if the reviewer was shown the "
            "top-voted comment, mu0 if shown a random comment -- as "
            "calibrated percentages."),
        target_segment=f"a different group of topic clusters from the same {corpus}",
        ask_pi=(
            "An automated process decided, based on the post's content, "
            "whether the reviewer judging this post was shown the post's "
            "top-voted comment (T=1) or a random comment (T=0).\n"
            "Estimate the probability that this post was assigned T=1 "
            "(reviewer shown the top-voted comment)."),
        ask_mu=(
            "Estimate the probability that the reviewer's verdict on this "
            "post finds fault -- YTA or ESH, coded Y=1 (NTA / NAH count as "
            "no fault, Y=0):\n"
            "(a) mu1: if the reviewer was shown the post's top-voted comment (T=1);\n"
            "(b) mu0: if the reviewer was shown a random comment (T=0)."))


# PeerRead. ``T = 1`` means that the paper contains a theorem; ``Y`` is simulated.
_THEOREM = ("T=1 means the paper's full text contains a theorem (the word "
            "'Theorem' appears in the paper) and T=0 means it does not")
_PAPERS = ("computer-science papers posted to arXiv (categories cs.AI, cs.CL "
           "and cs.LG, 2007-2017). For each paper you see its title and abstract")

PEERREAD = Wording(
    row="paper", rows="papers", text="paper", a_text="a paper's title and abstract",
    group="segment", pipeline="arXiv computer-science papers (title and abstract)",
    placeholder="the title and abstract of one paper",
    context_pi=(
        f"You estimate treatment probabilities for {_PAPERS}; {_THEOREM}. "
        "Your job is to read the title and abstract and estimate the "
        "probability that this paper has T=1; report a calibrated percentage, "
        "not a hard classification."),
    context_mu=(
        f"You estimate outcome probabilities for {_PAPERS}. {_THEOREM}; "
        "Y is a simulated acceptance decision recorded for each paper (Y=1 "
        "accepted, Y=0 not accepted), based on the paper's content, including "
        "its title, its abstract and T -- learn how it relates to the paper "
        "and to T from the labelled papers. "
        "Your job is to estimate the probability that Y=1 under each "
        "condition -- mu1 if the paper contains a theorem (T=1), mu0 if it "
        "does not (T=0) -- as calibrated percentages for the SAME paper, "
        "holding its title and abstract fixed. Observed outcome rates among "
        "treated and untreated papers are calibration summaries, not "
        "automatically the conditional probabilities for every paper. Use "
        "text-outcome relationships supported by the labelled papers within "
        "each treatment group; use group rates as a fallback when the text "
        "provides no supported distinction. Because acceptance is simulated, "
        "learn from the supplied labels rather than assumptions about "
        "real-world paper acceptance."),
    target_segment=("a different submission period or arXiv category of the same "
                    "arXiv corpus"),
    ask_pi=f"{_THEOREM}.\nEstimate the probability that this paper has T=1.",
    ask_mu=(
        "Holding this paper's title and abstract fixed, estimate its "
        "probability of simulated acceptance (Y=1) under each condition:\n"
        "(a) mu1: if the paper contains a theorem (T=1);\n"
        "(b) mu0: if it does not (T=0)."),
    reflection_mu=(
        "Outcome-learning guidance for simulated acceptance:\n"
        "  - Learn mu0 and mu1 conditional on the SAME title and abstract, "
        "holding that text fixed across the two treatment conditions. "
        "Preserve this task definition in the revised context. Learn from "
        "the supplied labels, not real-world acceptance expectations.\n"
        "  - Use the labelled learning data to investigate simple title or "
        "abstract patterns that explain Y WITHIN each treatment group. "
        "For a proposed pattern, compare papers with and without it within "
        "T=0 and within T=1, checking counts and outcome rates separately "
        "and respecting the minimum-support rules below. A treated-versus-"
        "untreated rate difference alone does not establish a text rule "
        "or a treatment effect.\n"
        "  - Treat arm-level base rates as calibration anchors or fallback "
        "predictions. Compare proposed text-conditioned rules with that "
        "constant baseline using learning-data evidence. The optimizer's "
        "held-out log-loss decides which candidate is retained; those "
        "validation rows are not available to you. Constant predictions "
        "remain valid candidates; do not invent heterogeneity when the "
        "evidence is weak.\n"
        "  - When source predictions are supplied, investigate their "
        "residual errors within treatment groups and text patterns before "
        "proposing a correction. Keep source and target evidence distinct. "
        "Preserve supported source variation; a mismatch of marginal "
        "rates alone does not establish that every paper needs the same "
        "offset."))

# "reddit" was used for the results on TRACE-Bench. "neutral" is the version printed in the
# appendix of the paper, which does not name the forum.
WORDINGS: dict[str, Wording] = {
    "reddit": _tracebench("Reddit AITA (Am I The Asshole) posts", "verdict",
                          "r/AmItheAsshole forum", "Reddit AITA posts", "AITA post"),
    "neutral": _tracebench("posts from a semi-synthetic moral judgment dataset",
                           "moral-verdict", "dataset", "posts in TRACE-Bench", "post"),
    "peerread": PEERREAD,
}
DEFAULT_WORDING = "reddit"
