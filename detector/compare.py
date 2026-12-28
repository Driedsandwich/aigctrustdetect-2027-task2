"""Compare two prediction files row by row."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from .common import read_records


def main(argv: Sequence[str] | None = None) -> None:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("reference", type=Path)
    command.add_argument("candidate", type=Path)
    args = command.parse_args(argv)
    reference, candidate = read_records(args.reference), read_records(args.candidate)
    if [str(row["id"]) for row in reference] != [str(row["id"]) for row in candidate]:
        raise SystemExit("the two files do not list the same ids in the same order")
    pairs = Counter((a["label"], b["label"]) for a, b in zip(reference, candidate))
    same = sum(count for (a, b), count in pairs.items() if a == b)
    print(f"rows {len(reference)}, same label {same} ({same / len(reference):.4%}), different {len(reference) - same}")
    for (a, b), count in sorted(pairs.items()):
        print(f"  reference {a}, candidate {b}: {count}")


if __name__ == "__main__":
    main()
