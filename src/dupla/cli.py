"""The local DUPLA command-line entry point."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from . import __version__
from ._io import DATA_ERRORS, integer, read_json, require
from .benchmark import BENCHMARK_SCHEMAS, Benchmark
from .dataset import DATA_SCHEMAS, Dupla
from .shards import assemble_shards, shard_records
from .verify import verify_release


def _training_summary(dataset):
    return {
        "schema": dataset.manifest["schema"],
        "info": dataset.manifest["info"],
        "episodes": len(dataset),
        "families": len(dataset.families),
        "pairs": len(dataset.pairs),
        "by_split": dict(Counter(row["split"] for row in dataset.episodes.values())),
        "by_suite": dict(Counter(row["scene"]["suite"] for row in dataset.episodes.values() if "suite" in row["scene"])),
        "by_source_kind": dict(Counter(row["source_kind"] for row in dataset.episodes.values())),
        "by_paradigm": dict(Counter(paradigm for row in dataset.episodes.values() for paradigm in row.get("paradigms", []))),
        "windows_index": dataset.has_window_index,
    }


def _info(path):
    path = Path(path).resolve()
    manifest = path if path.is_file() else path / "manifest.json"
    if manifest.is_file():
        schema = read_json(manifest).get("schema")
        if schema in DATA_SCHEMAS:
            return _training_summary(Dupla(manifest))
        if schema in BENCHMARK_SCHEMAS:
            return Benchmark(manifest).summary()
    result = {}
    demonstrations = path / "demonstrations"
    benchmark = path / "benchmark"
    if (demonstrations / "manifest.json").is_file():
        result["demonstrations"] = _training_summary(Dupla(demonstrations))
    if (benchmark / "manifest.json").is_file():
        result["benchmark"] = Benchmark(benchmark).summary()
    index = next((k for k in (path / "shards.json", demonstrations / "shards.json") if k.is_file()), None)
    if index is not None:
        rows = shard_records(index)
        result["shards"] = {
            "count": len(rows),
            "bytes": sum(row["bytes"] for row in rows),
            "episodes": sum(len(row["episode_ids"]) for row in rows),
            "families": sum(len(row["family_ids"]) for row in rows),
        }
    require(result, f"No DUPLA data found at {path}")
    return result


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__, prog="dupla")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("conformance")
    commands.add_parser("info").add_argument("path", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("path", type=Path)
    verify.add_argument("--partial", action="store_true", help="Skip missing shards or SHA256SUMS entries while verifying present files")
    verify.add_argument("--tmp-dir", type=Path, help="Directory for temporary per-shard unpacking during verification")
    assemble = commands.add_parser("assemble")
    assemble.add_argument("shards_dir", type=Path)
    assemble.add_argument("--out", type=Path, required=True)
    assemble.add_argument("--shards", nargs="+")
    export = commands.add_parser("export-eval")
    export.add_argument("benchmark_dir", type=Path)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--format-version", choices=("0.1",))
    export.add_argument("--paradigm")
    export.add_argument("--suite")
    export.add_argument("--limit", type=int)
    for axis in ("voice", "wording", "script"):
        export.add_argument(f"--{axis}", choices=("seen", "unseen"))
    return parser


def _cmd_conformance():
    from .conformance import run_conformance
    return run_conformance()


def _cmd_assemble(args):
    path = assemble_shards(args.shards_dir, args.out, shards=args.shards)
    return {"assembled": str(path), **_training_summary(Dupla(path))}


def _cmd_export_eval(args):
    benchmark = Benchmark(args.benchmark_dir)
    ids = benchmark.get_case_ids(
        paradigm=args.paradigm, suite=args.suite, voice=args.voice, wording=args.wording, script=args.script
    )
    if args.limit is not None:
        ids = ids[:integer(args.limit, "limit", minimum=1)]
    path = benchmark.export_subset(ids, args.out, format_version=args.format_version)
    return {"exported": str(path), **Benchmark(path).summary()}


def _run(args):
    if args.command == "conformance":
        return _cmd_conformance()
    if args.command == "info":
        return _info(args.path)
    if args.command == "verify":
        return verify_release(args.path, partial=args.partial, tmp_dir=args.tmp_dir)
    if args.command == "assemble":
        return _cmd_assemble(args)
    return _cmd_export_eval(args)


def main(argv=None):
    """Run the `dupla` CLI and return a process exit status."""
    args = _build_parser().parse_args(argv)
    try:
        output = _run(args)
    except DATA_ERRORS as error:
        print(f"dupla: {error}", file=sys.stderr)
        return 1
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))
    return int(args.command == "verify" and not output["ok"])
