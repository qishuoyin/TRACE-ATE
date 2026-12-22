<div align="center">

<h1>TRACE: Benchmarking Agentic Causal Estimation from Text under Covariate and Posterior Shift</h1>

<p><b>Jianqing Fan</b> &nbsp;·&nbsp; <b>Ruirong Feng</b> &nbsp;·&nbsp; <b>Qishuo Yin</b></p>

<p>
<b>ICLR 2027</b> &nbsp;—&nbsp; The Fifteenth International Conference on Learning Representations<br/>
<b>CALE-AI 2027</b> &nbsp;—&nbsp; AAAI-27 Workshop on Evaluating AI Interventions: Causal and Longitudinal Human Effects
</p>

[![Project page](https://img.shields.io/badge/project-page-24292f?style=flat-square)](https://qishuoyin.github.io/TRACE-ATE-web/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.06351-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.06351)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce?style=flat-square)](https://iclr.cc/Conferences/2027)
[![CALE-AI 2027](https://img.shields.io/badge/CALE--AI-AAAI--27-0a6ebd?style=flat-square)](https://caleai.github.io/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square)](LICENSE)

<p>
<a href="https://qishuoyin.github.io/TRACE-ATE-web/">Project page</a> &nbsp;·&nbsp;
<a href="https://arxiv.org/abs/2612.06351">Paper</a> &nbsp;·&nbsp;
<a href="#trace-bench">TRACE-Bench</a> &nbsp;·&nbsp;
<a href="#repository-structure">Repository</a> &nbsp;·&nbsp;
<a href="#installation">Installation</a> &nbsp;·&nbsp;
<a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
<a href="#reproducing-the-paper">Reproducing the paper</a> &nbsp;·&nbsp;
<a href="#citation">Citation</a>
</p>

</div>

---

## Overview

Causal questions about text often come with labelled data from the wrong population: many
documents from a **source**, only a few from the **target** that matters. The two can differ in
what people write about (covariate shift) and in who is treated and how the treatment works
(posterior shift). This repository is the official code of the paper, whose
[project page](https://qishuoyin.github.io/TRACE-ATE-web/) accompanies it. It contains:

- **TRACE-Bench**, a benchmark for this setting: 21 estimation tasks built from 60,738 online
  posts, with known true effects, together with the complete code that builds it from the raw
  posts (embedding, topic labelling, clustering and task generation).
- **TRACE-Agent**, the method on text, with any language model behind an OpenAI-compatible API.
  It changes no weights: it learns written instructions, *contexts*, under which the model
  predicts treatment and outcome, and refines them with a reflection agent.
- **TRACE-NN**, the same method on numerical covariates, with factor-augmented neural networks
  that handle far more covariates than rows.
- **The experiments of the paper**: every table and figure, all baselines, the scripts that run
  them on a Slurm cluster, and a report that compares each number with the paper.

### TRACE-Bench

The tasks come from posts of r/AmItheAsshole, where people describe a conflict and ask whether
they were at fault. The treatment is whether the reviewer of a post saw its top-voted comment
rather than a random one; the outcome is whether the reviewer finds the author at fault. A
language model gave its verdict under both treatments, so every true effect is known.
Treatment is assigned with a probability that depends on the text and its topic, which creates
confounding, and each task takes one topic as target and the most distant topics as source.

### The method

**TRACE**, *Text Reasoning and Adaptive Causal Estimation*, learns on the source, tests which
part of that knowledge still holds in the target, relearns the rest, and returns a doubly robust
estimate of the average treatment effect with a confidence interval.

```mermaid
flowchart LR
    S["Source<br/>many labelled rows"] --> L["① Learn the nuisances<br/>on the source"]
    L --> D{"② Diagnose the shift<br/>on target folds"}
    D -- "still holds" --> R["Reuse the<br/>source signal"]
    D -- "shifted" --> A["③ Relearn on<br/>the target"]
    R --> E["AIPW estimate<br/>with 95% interval"]
    A --> E
```

---

## Repository structure

To apply TRACE to your own data, the package `trace_ate/` is all you need. To build the
benchmarks and reproduce the paper, `experiments/` and `scripts/` add everything else.

```
TRACE-ATE/
├── trace_ate/                       # the Python package; it does not depend on the rest
│   ├── core/                        # data types (Domain, Task, Nuisances) and AIPW
│   ├── agent/                       # TRACE-Agent
│   │   ├── trace_agent.py           #   the method: learn contexts, predict, estimate
│   │   ├── learning.py              #   source learning, shift diagnosis, target adaptation
│   │   ├── gate.py                  #   the shift diagnosis
│   │   ├── optimization.py          #   the search for a better context
│   │   ├── reflection.py            #   the reflection agent that rewrites contexts
│   │   ├── prompts.py               #   every prompt, and the reading of the replies
│   │   ├── wordings.py              #   how the prompts describe a data set
│   │   └── llm.py, backends.py      #   the connection to an OpenAI-compatible server
│   ├── neural/                      # TRACE-NN and the statistical baselines
│   │   ├── trace_nn.py              #   TRACE-NN
│   │   ├── fiddle.py, lasso.py      #   FIDDLE and the linear models
│   │   ├── networks.py              #   FAST-NN and a plain ReLU network
│   │   └── projections.py           #   factor projections and the covariate-shift check
│   └── baselines/                   # LLM baselines: direct estimation, KIR, plan-and-execute
│
├── experiments/                     # everything specific to the paper: python -m experiments
│   ├── registry.py                  #   every experiment, and the runs behind each table
│   ├── cli.py                       #   demo, data, serve, run, list, reproduce, report
│   ├── configs/                     #   settings per benchmark and method, and per model
│   ├── datasets/                    #   loaders of TRACE-Bench, PeerRead, News, simulation
│   ├── tracebench/                  #   builds TRACE-Bench from the raw posts
│   ├── peerread/                    #   builds the PeerRead benchmark
│   ├── hidden_states/               #   LLM hidden states as covariates (Table 6)
│   ├── sweeps/                      #   a method on every task, resumable
│   ├── analysis/                    #   scoring, tables and figures
│   ├── paper_tables/                #   the numbers printed in the paper, for comparison
│   └── demo/                        #   a tiny benchmark and a scripted LLM, for the demo
│
├── scripts/                         # the reproduction pipeline on a Slurm cluster
│   ├── 1_setup.sh … 6_report.sh     #   one script per step
│   ├── pipeline.sh                  #   submits steps 3 to 5, with dependencies
│   └── lib.sh                       #   shared shell functions
│
├── baseline_external/               # ℓ1-TCL and CausalBERT, with their authors' code
│   ├── setup.sh                     #   downloads it at a fixed commit and patches it
│   ├── patches/                     #   the patches
│   └── l1tcl.py, causalbert.py      #   adapters to our data and estimator
│
├── tests/                           # pytest suite, including the examples of this page
├── data/                            # benchmarks (created by the scripts; not committed)
├── outputs/                         # runs, logs, tables, figures (created; not committed)
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

---

## Installation

Python 3.10 or newer. Clone the repository, then from its root:

```bash
pip install -e ".[all]"
python -m experiments demo      # the whole pipeline in seconds: no GPU, download or API key
```

| Extra | Adds |
|---|---|
| `llm` | The OpenAI client, for TRACE-Agent and the LLM baselines |
| `ml` | PyTorch, for TRACE-NN and the neural baselines |
| `text` | Transformers and NLTK, for CausalBERT and KIR |
| `figures` | Matplotlib, for the figures of the paper |
| `all` | All of the above |
| `bench` | Embedding and topic models, to build TRACE-Bench |
| `dev` | `all`, with pytest, ruff and shellcheck |

---

## Quick start

### TRACE-Agent on text

Serve a language model at an OpenAI-compatible address, for example with vLLM, and prepare two
data frames, `source` and `target`, with the columns `post_id`, `story`, `T` (treatment, 0 or 1)
and `Y` (outcome, 0 or 1).

```python
from trace_ate import LLM, ServerOptions, TraceAgent, TraceAgentOptions

llm = LLM.connect(ServerOptions(model="gpt-oss-20b", base_url="http://127.0.0.1:8000/v1"))
agent = TraceAgent(llm, TraceAgentOptions())
result = agent.estimate(target, source, run_dir="outputs/my_run")

print(result["ate"], result["ci_low"], result["ci_high"])
```

`outputs/my_run` keeps every learned context, every prediction and the reason for each decision
to reuse or relearn, as readable files. The prompts describe the treatment and outcome of
TRACE-Bench; for other data, add a `Wording` in
[`trace_ate/agent/wordings.py`](trace_ate/agent/wordings.py) and select it with
`TraceAgentOptions(prompt_wording="...")`.

> [!NOTE]
> TRACE-Agent executes Python code written by the model inside each run's folder.

### TRACE-NN on numerical covariates

The first covariate raises both the chance of treatment and the outcome. The true effect is 1 in
the source and 2 in the target.

```python
import numpy as np
import torch
from trace_ate import Domain, Task, TraceNN, TraceNNConfig, aipw

np.random.seed(0)
torch.manual_seed(0)

def draw(n, effect):
    X = np.random.normal(size=(n, 50))
    T = np.random.binomial(1, 1 / (1 + np.exp(-X[:, 0])))
    Y = X[:, 0] + effect * T + np.random.normal(size=n)
    return Domain(X, T, Y)

task = Task(1, source=draw(4000, effect=1.0), target=draw(2000, effect=2.0))
fit = TraceNN(TraceNNConfig(epochs=30, learning_rate=1e-3)).fit(task)

T, Y = task.target.T[fit.rows], task.target.Y[fit.rows]    # the rows with a prediction
result = aipw(fit.pi, fit.mu0, fit.mu1, T, Y)

print("difference in means:", Y[T == 1].mean() - Y[T == 0].mean())
print("TRACE-NN:           ", result["ate"], (result["ci_low"], result["ci_high"]))
```

### Any method, on many tasks

Arrange your tasks as below, and run any method of the paper from the command line.

```
my_benchmark/
├── tasks/task_1/source.csv                 # post_id, story, T, Y
├── tasks/task_1/target.csv                 # the same columns
├── benchmark/ground_truth_ATE_target.csv   # seed, ATE_true; one row per task (nan if unknown)
└── benchmark/ground_truth_ATE_source.csv   # the same columns
```

```bash
python -m experiments run trace_agent --data my_benchmark --output outputs/mine \
    --model my-model --base-url http://127.0.0.1:8000/v1
python -m experiments run trace_agent --help     # every option, with its default
```

<details>
<summary><b>All methods</b> and their names on the command line</summary>
<br/>

| Name | Method |
|---|---|
| `trace_agent` | TRACE-Agent; `--transfer-arm` swaps the diagnosis for a fixed rule: `reuse`, `transfer`, `target_only`, `pooled` or `base_rate` |
| `trace_nn` | TRACE-NN |
| `direct_reading` | Direct estimation: the model reads the rows and states an effect |
| `kir` | KIR: stories are reduced to key phrases, from which the model estimates |
| `plan_execute` | Plan-and-execute: one agent plans an analysis, another carries it out in Python |
| `prompt_rounds` | Scores the contexts of a TRACE-Agent run after each round (Figure 4) |
| `finetune_vanilla`, `finetune_lasso` | The two stages of TRACE-NN, with a plain network or a linear model |
| `fiddle_source`, `fiddle_target`, `fiddle_pooled`, `fiddle_source_ate` | FIDDLE, trained on the source, the target or both |
| `l1tcl_dragonnet`, `l1tcl_tarnet` | ℓ1-TCL: a source network with a penalized change for the target |
| `dragonnet_target`, `tarnet_target`, `dragonnet_pooled`, `tarnet_pooled` | The same networks without transfer |
| `causalbert_target`, `causalbert_pooled` | CausalBERT, trained on the text itself |

To add a method for numbers, write a class whose `fit(task)` returns `Nuisances`, like
[`fiddle.py`](trace_ate/neural/fiddle.py), and list it in
[`experiments/sweeps/numerical.py`](experiments/sweeps/numerical.py). For text, subclass
`LLMMethod` from [`method.py`](trace_ate/agent/method.py) and list it in
[`experiments/sweeps/llm.py`](experiments/sweeps/llm.py).

</details>

---

## Benchmarks and data

Every benchmark is built from public raw data by the code in this repository.

| Benchmark | Used in | Raw data | Built by |
|---|---|---|---|
| **TRACE-Bench** | Tables 1–12, Figure 4 | [CausalDANN](https://github.com/fionasguo/CausalDANN/tree/main/data) posts and verdicts | `3_build_tracebench.sh` |
| **Hidden states** | Table 6 | TRACE-Bench and each language model | `3_build_hidden_states.sh` |
| **PeerRead** | Tables 13–14 | [allenai/PeerRead](https://github.com/allenai/PeerRead) | `3_build_benchmarks.sh` |
| **News** | Table 15 | [NEWS_csv.zip](https://www.fredjo.com/files/NEWS_csv.zip) | `3_build_benchmarks.sh` |
| **Simulation** | Figure 5 | generated with fixed seeds | `3_build_benchmarks.sh` |

---

## Reproducing the paper

Four commands, run from the repository root, reproduce every table and figure on a Slurm
cluster:

```bash
sh scripts/1_setup.sh          # install the environment, vLLM and the external baselines
sh scripts/2_download.sh       # download the raw data
bash scripts/pipeline.sh       # submit the computation (steps 3–5) to Slurm
sh scripts/6_report.sh         # write the tables and figures to outputs/
```

`pipeline.sh` submits each step as soon as the data it needs are ready:

| Step | Script | What it does |
|---|---|---|
| 3 | `3_build_*.sh` | Build the benchmarks |
| 4 | `4_run_statistical.sh` | Run TRACE-NN and the statistical baselines |
| 5 | `5_run_llm.sh` | Serve each language model with vLLM and run the LLM methods |

Single parts, tables or models can be selected:

```bash
bash scripts/pipeline.sh llm                                     # step 5 only
EXPERIMENTS="peerread-llm peerread-ml" bash scripts/pipeline.sh  # Tables 13 and 14
MODELS=qwen3_4b bash scripts/pipeline.sh                         # one language model
```

Each script starts with its settings (environment, Slurm account, models), which can be edited
there or set from the shell.

<details>
<summary><b>Experiments</b>, by table of the paper</summary>
<br/>

| Name | Paper | Question |
|---|---|---|
| `main-llm` | Table 1, top | How accurate are the LLM methods, for six models? |
| `main-ml` | Table 1, bottom | How accurate are statistical methods on word counts? |
| `transfer-ablation` | Table 2 | Does the source help TRACE-Agent? |
| `prompt-rounds` | Figure 4 | How many rounds of context learning are needed? |
| `posterior-shift` | Appendix D.1 | Do treatment and outcomes in the target follow the source's model? |
| `estimator-choice` | Table 4 | Which estimator does a planning agent choose? |
| `late-chunk` | Table 5 | Do embeddings work better than word counts? |
| `hidden-states` | Table 6 | Do statistical methods improve with LLM hidden states? |
| `target-only` | Table 7 | How accurate are methods that use target data only? |
| `context-learning` | Table 8 | Is it enough to reuse the source, or to know average rates? |
| `pooled` | Table 9 | Is it enough to train on both populations together? |
| `estimators` | Table 10 | Is AIPW better than outcome regression or IPW? |
| `gate-threshold` | Table 11 | How sensitive is TRACE-Agent to its threshold δ? |
| `shift-threshold` | Table 12 | How sensitive is TRACE-NN to its threshold δₓ? |
| `peerread-llm` | Table 13 | Do the LLM results carry over to scientific papers? |
| `peerread-ml` | Table 14 | Do the statistical results carry over to scientific papers? |
| `simulation` | Figure 5 | How do error, sample size and dimension relate? |
| `news` | Table 15 | Do the results carry over to news articles? |

`paper` selects all of them. The settings of every method are in
[`experiments/configs`](experiments/configs).

</details>

---

## Results

Root mean squared error of the estimated effect over the 21 tasks of TRACE-Bench (Table 1),
with bootstrap standard errors. Lower is better.

| Model | Direct estimation | KIR | Plan-and-execute | **TRACE-Agent** |
|---|:---:|:---:|:---:|:---:|
| DeepSeek-V4-Flash | .0387 (.0051) | .0378 (.0041) | .0399 (.0047) | **.0246 (.0029)** |
| GPT-OSS-120B | .1046 (.0187) | .0357 (.0038) | .0460 (.0059) | **.0288 (.0034)** |
| Qwen3.6-27B | .0460 (.0042) | .0418 (.0063) | .0525 (.0091) | **.0272 (.0032)** |
| Gemma-4-12B | .1497 (.0209) | .1291 (.0292)<sup>†</sup> | .0909 (.0364) | **.0354 (.0047)** |
| GPT-OSS-20B | .0883 (.0122) | .0361 (.0037) | .0533 (.0079) | **.0332 (.0048)** |
| Qwen3-4B | .3653 (.0871) | .1079 (.0490) | .0720 (.0164) | **.0381 (.0036)** |

| Statistical method, on word counts | RMSE |
|---|:---:|
| **TRACE-NN** | **.0327 (.0036)** |
| ℓ1-TCL (TARNet) | .0342 (.0041) |
| FIDDLE (target only) | .0368 (.0042) |
| Finetune LASSO | .0440 (.0048) |
| FIDDLE (source only) | .0457 (.0056) |
| ℓ1-TCL (DragonNet) | .0625 (.0089) |
| Finetune Vanilla-NN | .0863 (.0152) |

<sup>†</sup> 16 of 21 tasks gave an estimate.

---

## External baselines

ℓ1-TCL ([SongWei-GT/L1-TCL](https://github.com/SongWei-GT/L1-TCL)) and CausalBERT
([rpryzant/causal-bert-pytorch](https://github.com/rpryzant/causal-bert-pytorch)) run with their
authors' code, which `baseline_external/setup.sh` downloads at a fixed commit and adapts with
the patches in [`baseline_external/patches`](baseline_external/patches).

---

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -n auto
```

---

## Citation

```bibtex
@inproceedings{fan2027trace,
  title     = {{TRACE}: Benchmarking Agentic Causal Estimation from Text under Covariate
               and Posterior Shift},
  author    = {Fan, Jianqing and Feng, Ruirong and Yin, Qishuo},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.06351}
}
```

## License

Released under the [MIT license](LICENSE). The data sets and the external baselines are not part
of this repository and are subject to their own terms.
