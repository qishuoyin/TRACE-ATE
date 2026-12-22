"""Command line of the experiments:

    python -m experiments demo                    try the pipeline offline, in seconds
    python -m experiments data ...                build or convert a benchmark
    python -m experiments serve MODEL CHECKPOINT  start vLLM with the right settings
    python -m experiments list                    show all experiments
    python -m experiments reproduce EXPERIMENT    launch the runs of an experiment
    python -m experiments report EXPERIMENT       print its tables and draw its figures
    python -m experiments run METHOD ...          run one method with your own settings

Add --help to any of them for its options.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import sys
from pathlib import Path

from experiments.config import add_flags, build, option_names, read_config
from trace_ate import __version__

# The names in experiments.sweeps.llm.LLM_METHODS, repeated so that the parser can be built
# without importing the methods.
LLM_METHODS = ("trace_agent", "direct_reading", "kir", "plan_execute", "prompt_rounds")
# Relative to the current folder, which keeps printed commands short.
CONFIGS = Path(os.path.relpath(Path(__file__).parent / "configs"))


# run
def _run_parser(sub, method: str) -> None:
    """Command-line flags of one method, generated from its options."""
    parser = sub.add_parser(method, help=f"sweep {method}", allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="JSON file with any of the options below")
    parser.add_argument("--data", type=Path, help="folder of the benchmark")
    parser.add_argument("--output", type=Path, help="default: outputs/<method>[/<model>]")
    parser.add_argument("--force", action="store_true",
                        help="accept an output directory that holds another configuration")
    if method in LLM_METHODS:
        parser.add_argument("--model-config", type=Path,
                            help="a file from experiments/configs/models: how to reach a model, "
                                 "and this method's settings for it")
    for cls in _option_classes(method):
        add_flags(parser, cls)
    parser.set_defaults(run=_run, method=method)


def _option_classes(method: str) -> list[type]:
    """The option dataclasses that a method's flags come from."""
    if method in LLM_METHODS:
        from experiments.sweeps import llm
        from trace_ate.agent.llm import ServerOptions

        return [llm.LLM_METHODS[method].Options, ServerOptions, llm.LLMSweepOptions]
    from experiments.sweeps import numerical

    return [numerical.config_class(method), numerical.NumericalSweepOptions]


def model_settings(path: Path, method: str) -> dict:
    """Read what a model file says about the server and about one method."""
    values = read_config(path)
    return {**values["server"], **values.get(method, {})}


def _run(args) -> int:
    """Run one method. Flags override ``--config``, which overrides ``--model-config``."""
    classes = _option_classes(args.method)
    values: dict = {}
    if getattr(args, "model_config", None):
        values |= model_settings(args.model_config, args.method)
    values |= read_config(args.config)
    values |= {k: v for k, v in vars(args).items() if k in option_names(classes)}
    try:
        options = build(classes, values, origin=args.method)
        if args.method in LLM_METHODS:
            from experiments.sweeps.llm import run_llm_sweep

            method_options, server, sweep = options
            output = args.output or Path("outputs") / args.method / server.model
            failures = run_llm_sweep(args.method, method_options, server, sweep,
                                     data=args.data or Path("data/tracebench"), output=output,
                                     force=args.force)
        else:
            from experiments.sweeps.numerical import run_numerical_sweep

            config, sweep = options
            output = args.output or Path("outputs") / sweep.benchmark / args.method
            failures = run_numerical_sweep(args.method, config, sweep, data=args.data,
                                           output=output, force=args.force)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    if failures:
        print(f"{failures} run(s) failed; the same command retries only those", file=sys.stderr)
    return 1 if failures else 0


# data and demo
def _data_parser(sub) -> None:
    """Command-line flags of the data preparation."""
    parser = sub.add_parser("data", help="build or prepare a benchmark (see README.md)")
    kinds = parser.add_subparsers(dest="kind", required=True)

    bench = kinds.add_parser("tracebench", help="construct TRACE-Bench from the raw AITA file")
    bench.add_argument("--root", type=Path, default=Path("data/tracebench"),
                       help="folder to write to")
    bench.add_argument("--raw-csv", type=Path, help="default: <root>/fiona-aita-verdicts.csv")
    bench.add_argument("--config", type=Path, default=CONFIGS / "tracebench/benchmark.json",
                       help="settings of the construction")
    bench.add_argument("--stages", default="embed,label,cluster,tasks,bow",
                       help="comma-separated subset, in this order")
    bench.add_argument("--base-url", help="endpoint of the labelling model (stage 'label')")
    bench.add_argument("--max-inflight", type=int, default=16, help="concurrent requests")
    bench.set_defaults(run=_data_tracebench)

    hidden = kinds.add_parser("hidden-states", help="LLM hidden states as covariates (needs vLLM)")
    hidden.add_argument("--root", type=Path, default=Path("data/tracebench"),
                        help="folder of TRACE-Bench")
    hidden.add_argument("--raw-csv", type=Path, help="default: <root>/fiona-aita-verdicts.csv")
    hidden.set_defaults(run=_data_hidden)
    from experiments.hidden_states.extract import HiddenStateOptions

    add_flags(hidden, HiddenStateOptions)

    news = kinds.add_parser("news", help="convert the News archive")
    news.add_argument("raw", type=Path, help="extracted NEWS_csv directory")
    news.add_argument("--root", type=Path, default=Path("data/news"), help="folder to write to")
    news.set_defaults(run=_data_news)

    peerread = kinds.add_parser("peerread", help="build the PeerRead tasks")
    peerread.add_argument("raw", type=Path, help="checkout of the PeerRead repository")
    peerread.add_argument("--root", type=Path, default=Path("data/peerread"),
                          help="folder to write to")
    peerread.add_argument("--shifts", type=float, nargs="+", default=[0.0, 1.0],
                          help="changes of the treatment effect in the target")
    peerread.add_argument("--tasks", type=int, default=5, help="draws of the outcomes")
    peerread.set_defaults(run=_data_peerread)

    simulation = kinds.add_parser("simulation", help="draw the simulated datasets")
    simulation.add_argument("--root", type=Path, default=Path("data/simulation"),
                            help="folder to write to")
    simulation.add_argument("--p", type=int, nargs="+", default=[1000, 2500, 5000, 10000],
                            help="numbers of covariates")
    simulation.add_argument("--repetitions", type=int, default=100, help="data sets per setting")
    simulation.set_defaults(run=_data_simulation)

    demo = kinds.add_parser("demo", help="write the miniature benchmark")
    demo.add_argument("--root", type=Path, default=Path("data/demo"), help="folder to write to")
    demo.set_defaults(run=_data_demo)


def _data_tracebench(args) -> int:
    """Build TRACE-Bench from the raw posts."""
    from experiments.tracebench.build import build as build_benchmark

    config, factory = json.loads(args.config.read_text()), None
    if args.base_url:
        from trace_ate.agent.backends import LLMGateway

        def factory():
            return LLMGateway(args.base_url, config["labeling"]["model"], args.max_inflight)
    try:
        build_benchmark(config, args.root, args.stages.split(","), raw_csv=args.raw_csv,
                        backend_factory=factory)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


def _data_hidden(args) -> int:
    """Extract hidden states."""
    from experiments.hidden_states.extract import HiddenStateOptions, extract

    values = {k: v for k, v in vars(args).items() if k in option_names([HiddenStateOptions])}
    options, = build([HiddenStateOptions], values)
    if not (options.model and options.name):
        raise SystemExit("error: --model and --name are required")
    extract(options, args.root, raw_csv=args.raw_csv)
    # Skip vLLM's shutdown, which can crash. All files are already written.
    sys.stdout.flush()
    os._exit(0)


def _data_news(args) -> int:
    """Convert the News data."""
    from experiments.datasets.news import prepare_news

    print(f"wrote {prepare_news(args.raw, args.root)} realizations to {args.root}")
    return 0


def _data_peerread(args) -> int:
    """Build the PeerRead tasks."""
    from experiments.peerread.build import build as build_peerread

    for shift, ate in build_peerread(args.raw, args.root, shifts=args.shifts,
                                     n_tasks=args.tasks).items():
        print(f"shift {shift:g}: true target ATE {ate:.4f}")
    return 0


def _data_simulation(args) -> int:
    """Draw the simulated data."""
    from experiments.datasets.simulation import prepare_simulation

    prepare_simulation(args.root, p_values=args.p, repetitions=args.repetitions)
    print(f"wrote {args.repetitions} repetitions for p = {args.p} to {args.root}")
    return 0


def _data_demo(args) -> int:
    """Write the demo benchmark."""
    from experiments.demo.benchmark import make_demo_benchmark

    print(f"wrote the demo benchmark to {make_demo_benchmark(args.root)}")
    return 0


def _demo(args) -> int:
    """Run the offline demo."""
    from experiments.demo.walkthrough import run_demo

    return run_demo(args.root)


# serve
def _serve(args) -> int:
    """Start vLLM with the arguments listed in a model file."""
    config = read_config(args.model_config)
    command = ["vllm", "serve", args.checkpoint, "--served-model-name",
               config["server"]["model"], "--host", args.host, "--port", str(args.port),
               *config["vllm_args"], *args.vllm_args]
    if args.dry_run:
        print(shlex.join(command))
        return 0
    try:
        os.execvp(command[0], command)
    except FileNotFoundError:
        raise SystemExit("error: vllm is not installed in this environment") from None


# list, reproduce and report
def _experiments_parser(sub) -> None:
    """Command-line flags of ``list``, ``reproduce`` and ``report``."""
    listing = sub.add_parser("list", help="show all experiments")
    listing.add_argument("experiment", nargs="*", help="only these experiments (default: all)")
    listing.add_argument("--benchmarks", action="store_true",
                         help="print only the benchmarks that they need, one per line")
    listing.set_defaults(run=_list)

    reproduce = sub.add_parser("reproduce", help="launch the runs of experiments")
    reproduce.add_argument("experiment", nargs="+",
                           help="names shown by `list`, 'paper' for all of the paper, or 'all'")
    reproduce.add_argument("--kind", choices=("llm", "statistical"),
                           help="only the runs of LLM methods, or only those of the others")
    reproduce.add_argument("--model", nargs="+", metavar="MODEL",
                           help="skip runs that use other models (files in configs/models): "
                                "LLM runs, and statistical runs on hidden states")
    reproduce.add_argument("--only", nargs="+", metavar="TEXT",
                           help="only runs whose output path contains one of these")
    reproduce.add_argument("--dry-run", action="store_true",
                           help="print one command per run instead, e.g. to submit as jobs")
    reproduce.add_argument("--base-url", help="endpoint of the served model (LLM runs)")
    reproduce.set_defaults(run=_reproduce)

    report = sub.add_parser("report", help="tables and figures from finished runs")
    report.add_argument("experiment", nargs="+",
                        help="names shown by `list`, 'paper' for all of the paper, or 'all'")
    report.add_argument("--save", type=Path, metavar="DIR", help="also write CSV files here")
    report.set_defaults(run=_report)
    for parser in (reproduce, report):
        parser.add_argument("--data", type=Path, default=Path("data"),
                            help="folder of all benchmarks")
        parser.add_argument("--outputs", type=Path, default=Path("outputs"),
                            help="folder of all runs")
    reproduce.add_argument("--configs", type=Path, default=CONFIGS, help="folder of settings")


def _find(name: str):
    """Look up an experiment by name."""
    from experiments.registry import EXPERIMENTS

    if name not in EXPERIMENTS:
        raise SystemExit(f"error: no experiment {name!r}; choose from {', '.join(EXPERIMENTS)}")
    return EXPERIMENTS[name]


def _select(names: list[str]) -> list:
    """The experiments with these names; 'paper' and 'all' stand for groups of them."""
    from experiments.registry import EXPERIMENTS, PAPER

    groups = {"all": list(EXPERIMENTS.values()), "paper": list(PAPER)}
    chosen = [e for name in names for e in groups.get(name) or [_find(name)]]
    return list({e.name: e for e in chosen}.values())     # without repeats, in order


def _list(args) -> int:
    """Print the experiments, or the benchmarks that they need."""
    experiments = _select(args.experiment or ["all"])
    if args.benchmarks:
        # Experiments without runs analyse TRACE-Bench itself.
        needed = {r.benchmark for e in experiments for r in e.runs}
        if "hidden-states" in needed or any(not e.runs for e in experiments):
            needed.add("tracebench")
        order = ("tracebench", "hidden-states", "peerread", "news", "simulation")
        print("\n".join(b for b in order if b in needed))
        return 0
    width = max(len(e.name) for e in experiments)
    for e in experiments:
        print(f"{e.name:<{width}}  {e.where:<15}  {len(e.runs):>3} sweeps  {e.title}")
    return 0


def _wanted(run, args) -> bool:
    """Whether a run passes the filters ``--kind``, ``--model`` and ``--only``."""
    if args.kind and (run.model is not None) != (args.kind == "llm"):
        return False
    if args.model and run.language_model not in (None, *args.model):
        return False
    return not args.only or any(text in run.output for text in args.only)


def _reproduce(args) -> int:
    """Launch the runs of experiments, or print their commands.

    A run that several experiments share is launched once.
    """
    experiments = _select(args.experiment)
    runs = list({r.output: r for e in experiments for r in e.runs if _wanted(r, args)}.values())
    if not runs:
        if args.kind or args.model or args.only:
            print("nothing to run: no run passes the filters", file=sys.stderr)
            return 0
        raise SystemExit("error: nothing to run; use `python -m experiments report`")
    failed = 0
    for run in runs:
        extra = []
        if run.model and args.base_url:
            extra += ["--base-url", args.base_url]
        extra += ["--data", str(args.data / run.data)]
        if args.dry_run:
            print(run.command(args.configs, args.outputs), *extra)
            continue
        print(f"== {run.output}", flush=True)
        failed += main(["run", *run.arguments(args.configs, args.outputs), *extra]) != 0
    if not args.dry_run:
        print(f"{len(runs) - failed}/{len(runs)} sweeps complete; next: python -m experiments "
              f"report {' '.join(args.experiment)}")
    return 1 if failed else 0


def _report(args) -> int:
    """Print the tables of the named experiments and draw their figures."""
    from experiments.analysis.paper import compare_with_paper
    from experiments.analysis.reports import Context

    context = Context(args.outputs, args.data, args.outputs / "figures")
    for experiment in _select(args.experiment):
        name = experiment.name
        print(f"## {experiment.title} ({experiment.where})\n")
        try:
            tables = experiment.report(context)
        except FileNotFoundError as exc:
            print(f"not available: {exc}\n")
            continue
        if not tables or all(table.frame.empty for table in tables):
            print(f"no finished runs yet: python -m experiments reproduce {name}\n")
            continue
        for i, table in enumerate(tables, 1):
            print(table.markdown())
            file_name = name if i == 1 else f"{name}_{i}"
            comparison = compare_with_paper(table.frame, file_name)
            if comparison:
                print(comparison + "\n")
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                table.frame.to_csv(args.save / f"{file_name}.csv", index=False)
    for file in context.files:
        print(f"wrote {file}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code."""
    try:
        return _main(argv)
    except ModuleNotFoundError as exc:
        if (exc.name or "trace_ate").startswith("trace_ate"):
            raise
        raise SystemExit(f"error: this command needs the package {exc.name!r}; optional "
                         "dependencies come with `pip install -e '.[all]'`") from None


def _main(argv: list[str] | None) -> int:
    """Build the parser and call the function behind the chosen command."""
    argv = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="python -m experiments", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    demo = sub.add_parser("demo", help="run the pipeline offline on a miniature benchmark")
    demo.add_argument("--root", type=Path, default=Path("outputs/demo"),
                      help="folder to write to")
    demo.set_defaults(run=_demo)
    _data_parser(sub)

    serve = sub.add_parser("serve", help="start vLLM with the settings a model needs")
    serve.add_argument("model_config", type=Path, help="a file from experiments/configs/models")
    serve.add_argument("checkpoint", help="checkpoint directory or Hugging Face id")
    serve.add_argument("--host", default="127.0.0.1", help="address to listen on")
    serve.add_argument("--port", type=int, default=8000, help="port to listen on")
    serve.add_argument("--dry-run", action="store_true", help="print the command only")
    serve.add_argument("vllm_args", nargs="*", metavar="-- ARG", help="more vLLM arguments")
    serve.set_defaults(run=_serve)

    from experiments.sweeps.numerical import NUMERICAL_METHODS

    run = sub.add_parser("run", help="sweep one method over a benchmark")
    methods = run.add_subparsers(dest="method", required=True, metavar="METHOD")
    known = (*LLM_METHODS, *NUMERICAL_METHODS)
    wanted = argv[1] if len(argv) > 1 and argv[0] == "run" and argv[1] in known else None
    for method in known:
        # Only the chosen method is imported, so that LLM methods work without PyTorch.
        if method == wanted:
            _run_parser(methods, method)
        else:
            methods.add_parser(method, help="LLM" if method in LLM_METHODS else "numerical")
    _experiments_parser(sub)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
