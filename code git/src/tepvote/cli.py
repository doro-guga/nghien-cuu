"""Command-line entry points. Parsing --help never imports ML dependencies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parser():
    result = argparse.ArgumentParser(prog="tepvote", description="TEP-VOTE reproducible analysis workflows")
    sub = result.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("check-inputs", "Check raw counts, labels, identity manifest and input fingerprints without fitting"),
        ("nested-v6", "Fresh nested-only final-paper evaluation; expensive"),
        ("primary-v4", "Historical full primary workflow, including historical v4 nested outputs; expensive"),
        ("site", "Refit institution13 protocol and export the final433 evaluation; expensive"),
        ("clinical", "Score333 source controls with a previously fitted frozen primary bundle"),
    ]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path, required=True)
        if name == "nested-v6":
            command.add_argument("--seeds", type=int, nargs="+", help="Default:42 1 2; first seed must be42")
        if name == "clinical":
            command.add_argument("--bundle", type=Path, required=True)
    stats = sub.add_parser("frozen-stats", help="Recompute final revision tables from saved v4 scores, without fitting")
    stats.add_argument("--input-root", type=Path, required=True)
    stats.add_argument("--output", type=Path, required=True)
    summary = sub.add_parser("summarize-nested", help="Summarize a saved v6 run, without fitting")
    summary.add_argument("--run-dir", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify-reference", help="Verify checksums of bundled aggregate reference tables")
    verify.add_argument("--reference-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "results/reference")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "verify-reference":
        from .reporting import verify_reference
        value = verify_reference(args.reference_dir)
    elif args.command == "summarize-nested":
        from .reporting import summarize_nested
        value = summarize_nested(args.run_dir, args.output)
    elif args.command == "frozen-stats":
        from .workflows import run_frozen_stats
        value = run_frozen_stats(args.input_root, args.output)
    else:
        from .config import load_config
        values = load_config(args.config)
        if args.command == "check-inputs":
            from .io import validate_nested_inputs
            value = validate_nested_inputs(values["data_dir"], values["input_run_root"])
        elif args.command == "nested-v6":
            from .nested import run_nested
            result = run_nested(values, seeds=args.seeds)
            value = {"workflow": args.command, "output": str(result["run_dir"])}
        else:
            from .workflows import run_clinical, run_primary_v4, run_site
            if args.command == "primary-v4":
                value = run_primary_v4(values)
            elif args.command == "site":
                value = run_site(values)
            else:
                value = run_clinical(values, args.bundle.resolve())
    print(json.dumps(value, indent=2, default=str))
    return 0
