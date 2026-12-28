"""Validation scores from saved probabilities: plain argmax, and argmax after a fixed log(5) shift.

The labels are rebuilt from the official training file, so no label or text is stored with the logs.
The shift is the correction for class priors that we tested and rejected (see TECHNICAL_OVERVIEW.md).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .common import LABELS, load_train, split_fold

LOG_PRIOR = float(np.log(5))  # training pairs 1 human text with 1 generated text; the official file has 5


def macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    scores = []
    for label in LABELS:
        hits = ((truth == label) & (predicted == label)).sum()
        size = (truth == label).sum() + (predicted == label).sum()
        scores.append(float(2 * hits / size) if size else 0.0)
    return float(np.mean(scores))


def predict(probabilities: np.ndarray, shift: float = 0.0) -> np.ndarray:
    logs = np.log(probabilities.astype(float) + 1e-12)
    return (logs[:, 1] - logs[:, 0] + shift > 0).astype(int)


def main(argv: Sequence[str] | None = None) -> None:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--train", type=Path, required=True, help="official Task 2 training JSON")
    command.add_argument("runs", type=Path, nargs="+", help="directories with run.json and valid_probabilities.npy")
    args = command.parse_args(argv)
    rows = load_train(args.train)
    print(f"{'run':<34}{'validated on':<20}{'texts':>6}{'human':>7}{'argmax':>9}{'+log(5)':>9}")
    for directory in args.runs:
        with (directory / "run.json").open(encoding="utf-8") as stream:
            options = json.load(stream)["arguments"]
        _, valid = split_fold(rows, options["fold"], holdout_lang=options["holdout_lang"])
        probabilities = np.load(directory / "valid_probabilities.npy")
        if probabilities.shape != (len(valid), len(LABELS)) or not np.isfinite(probabilities).all():
            raise ValueError(f"{directory}: probabilities do not match the validation split")
        truth = np.array([row.label for row in valid])
        language = np.array([row.language for row in valid])
        parts = [("all", np.ones(len(valid), dtype=bool))] if options["holdout_lang"] is None else []
        for name, mask in parts + [(name, language == name) for name in sorted(set(language))]:
            scores = [macro_f1(truth[mask], predict(probabilities[mask], shift)) for shift in (0.0, LOG_PRIOR)]
            print(f"{'/'.join(directory.parts[-2:]):<34}{name:<20}{mask.sum():>6}{(truth[mask] == 0).sum():>7}"
                  f"{scores[0]:>9.4f}{scores[1]:>9.4f}")


if __name__ == "__main__":
    main()
