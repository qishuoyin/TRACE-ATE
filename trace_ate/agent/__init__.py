"""TRACE-Agent: a frozen LLM that learns instructions instead of weights.

Where to start reading:

=================  ==============================================================
Module             Contents
=================  ==============================================================
``trace_agent``    The method: its options and :meth:`TraceAgent.estimate`
``learning``       Its three steps: source learning, shift diagnosis, adaptation
``gate``           The shift diagnosis
``optimization``   The search for a better context
``scoring``        How a context is scored and revised during the search
``prompts``        Every prompt, and the parsers of the replies
``llm``            The connection to a served model
=================  ==============================================================

The other modules support these: one prediction per row (``prediction``), the words the
prompts use for a data set (``wordings``), tools and conversations for agents (``tools``,
``chat``, ``compaction``, ``reflection``, ``jsonio``), requests (``backends``, ``sampling``,
``usage``, ``parallel``), the interface shared by all LLM methods (``method``), and data
splits and random seeds (``splits``, ``seeds``).

Terms used throughout:

* **Nuisance.** The propensity ``pi``, or an expected outcome ``mu0`` or ``mu1``.
* **Arm.** ``"pi"`` or ``"mu"``. The ``mu`` arm predicts ``mu0`` and ``mu1`` in one reply.
* **Context.** The instructions, in plain language, under which the LLM predicts an arm.
  This is what TRACE-Agent learns.
* **Source signal**, ``s_hat``. The source contexts' predictions for the target rows.
"""
