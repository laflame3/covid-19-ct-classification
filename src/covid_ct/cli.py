"""Command-line entry point."""

import argparse

from covid_ct.manifest import read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a patient-level CT research manifest")
    parser.add_argument("manifest")
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    print(f"valid manifest: {len(rows)} rows")
