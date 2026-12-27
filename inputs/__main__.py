"""Command-line entry point for deterministic input preparation."""
import argparse
from pathlib import Path

from . import __doc__ as overview
from .bundle import check_disjoint, load, prepare, training_indices
from .contracts import CONTRACTS
from .sources import fetch, file_hash


def main():
    parser = argparse.ArgumentParser(description=overview, formatter_class=argparse.RawDescriptionHelpFormatter)
    operations = parser.add_subparsers(dest="action", required=True)
    for action in ("fetch", "prepare", "verify"):
        sub = operations.add_parser(action)
        sub.add_argument("--only", nargs="+", choices=tuple(CONTRACTS), default=list(CONTRACTS))
        if action != "verify":
            sub.add_argument("--source", required=True, type=Path)
        if action != "fetch":
            sub.add_argument("--output", required=True, type=Path)
            sub.add_argument("--strict-npz", action="store_true")
    args = parser.parse_args()
    if len(set(args.only)) != len(args.only):
        parser.error("Each collection may be specified only once")
    checked = {}
    for name in args.only:
        if args.action == "fetch":
            fetch(name, args.source)
            print(name, "source verified", flush=True)
            continue
        if args.action == "prepare":
            doc = prepare(args.source, args.output, name, strict_npz=args.strict_npz)
            rows, digest = doc["rows"], doc["sha256"]
        else:
            rows = load(args.output, name, strict_npz=args.strict_npz)[1]
            digest = file_hash(args.output / name / "patches.npz")
        checked[name] = rows
        print(name, len(rows), "verified windows, compressed reference match",
              digest == CONTRACTS[name].compressed, flush=True)
        if name == "DAVIS-train":
            print(len(training_indices(rows)), "eligible training windows", flush=True)
    check_disjoint(checked)


if __name__ == "__main__":
    main()
