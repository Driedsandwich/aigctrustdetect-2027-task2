"""Checks on synthetic text. No official data and no model download."""

import json
import random

import numpy as np
import pytest

from detector import common, compare, evaluate
from detector.predict import read_test_texts
from detector.train_encoder import TRAIN_PERTURBATIONS, TokenWindows, learning_rate_factor, training_indices


class StubTokenizer:
    model_max_length = 100000

    def num_special_tokens_to_add(self, pair):
        return 0


@pytest.fixture
def train_file(tmp_path):
    records = [{
        "id": f"latin-{i * 5 + k}", "split": "train", "language": "Latin",
        "HWT": f"Flumen {i} per vallem fluit. Homines ad pontem ambulant.",
        "LGT": f"Vallis {i} quieta est; flumen lente fluit, versio {k}.",
    } for i in range(60) for k in range(5)]
    path = tmp_path / "train.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_human_texts_are_kept_once_and_groups_never_cross_the_split(train_file):
    rows = common.load_train(train_file)
    assert [sum(row.label == label for row in rows) for label in common.LABELS] == [60, 300]
    train, valid = common.split_fold(rows, 0)
    assert len(train) + len(valid) == 360
    assert not {row.group_id for row in train} & {row.group_id for row in valid}
    with pytest.raises(ValueError):
        common.split_fold(rows, 0, holdout_lang="Latin")


def test_balanced_epoch_pairs_each_human_text_with_one_generated_text(train_file):
    rows = common.load_train(train_file)
    picked = [rows[index] for index in training_indices(rows, True, random.Random(0))]
    assert sorted(row.group_id for row in picked if row.label == 0) == sorted(
        row.group_id for row in picked if row.label == 1)
    assert len(picked) == 120


@pytest.mark.parametrize("kind", TRAIN_PERTURBATIONS)
def test_perturbations_are_seeded_and_change_text(kind):
    text = "One small stone, two rivers. Three hills; four roads! Five birds sing: again and again. " * 3
    first = common.perturbed_text(text, kind, 1, "row")
    assert first == common.perturbed_text(text, kind, 1, "row") != text


def test_windows():
    windows = TokenWindows(StubTokenizer(), 512)
    ids = list(range(1000))
    assert [w[0] for w in windows.inference_windows(ids)] == [0, 244, 488]
    assert windows.inference_windows(ids[:512]) == [ids[:512]]
    rng = random.Random(0)
    lengths = [len(windows.training_window(ids, rng)) for _ in range(500)]
    assert min(lengths) >= 128 and max(lengths) <= 512


def test_learning_rate_schedule():
    factors = [learning_rate_factor(step, 100, 0.06, True) for step in range(100)]
    assert factors[5] == 1.0 and factors[0] == pytest.approx(1 / 6)
    assert factors[6] == 1.0 and factors[-1] == pytest.approx(1 / 94)


def test_macro_f1_and_prior_shift():
    truth, predicted = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    assert evaluate.macro_f1(truth, predicted) == pytest.approx((2 / 3 + 0.8) / 2)
    probabilities = np.array([[0.6, 0.4], [0.9, 0.1]])
    assert evaluate.predict(probabilities).tolist() == [0, 0]
    assert evaluate.predict(probabilities, evaluate.LOG_PRIOR).tolist() == [1, 0]


def test_compare_counts_rows(tmp_path, capsys):
    for name, labels in {"a": [0, 1, 1], "b": [0, 1, 0]}.items():
        rows = [{"id": str(i), "label": label} for i, label in enumerate(labels)]
        (tmp_path / name).write_text(json.dumps(rows), encoding="utf-8")
    compare.main([str(tmp_path / "a"), str(tmp_path / "b")])
    assert "same label 2" in capsys.readouterr().out


def test_duplicate_test_ids_are_rejected(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps([{"id": 1, "text": "a"}, {"id": "1", "text": "b"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_test_texts(path))
