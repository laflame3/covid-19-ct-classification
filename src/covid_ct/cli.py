"""Command-line entry point."""

import argparse
from pathlib import Path

from covid_ct.manifest import read_manifest
from covid_ct.train import run_synthetic


def main() -> None:
    parser = argparse.ArgumentParser(description="Safety-first CT research utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-manifest")
    validate.add_argument("manifest")
    smoke = subparsers.add_parser("synthetic-smoke")
    smoke.add_argument("--config", default="configs/synthetic_smoke.json")
    smoke.add_argument("--output", default="artifacts/synthetic-smoke")
    args = parser.parse_args()
    if args.command == "validate-manifest":
        rows = read_manifest(args.manifest)
        print(f"valid manifest: {len(rows)} rows")
    else:
        evidence = run_synthetic(Path(args.config), Path(args.output))
        print(f"synthetic smoke complete: {evidence['n_test']} held-out rows")
