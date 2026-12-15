import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from privacy_eval import (QuantileBinner, binned_similarity, membership_attack, random_split,  # noqa: E402
                          three_way_split)

COLS = ["a", "b", "c"]


@pytest.fixture
def folds():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(1500, 3)), columns=COLS)
    df["y"] = rng.integers(0, 2, 1500)
    return three_way_split(df, "y")


def test_folds_are_disjoint_and_complete(folds):
    rows = [set(map(tuple, f.to_numpy())) for f in folds]
    assert not (rows[0] & rows[1] or rows[0] & rows[2] or rows[1] & rows[2])
    assert sum(map(len, rows)) == 1500


def test_random_split_sizes():
    parts = random_split(pd.DataFrame({"a": range(100)}), (0.6, 0.2, 0.2))
    assert [len(p) for p in parts] == [60, 20, 20]


def test_attack_detects_copied_records(folds):
    ref, members, unseen = folds
    assert membership_attack(members, unseen, members, ref, COLS, n_boot=20)["auc"] > 0.99


def test_attack_is_a_coin_flip_on_independent_data(folds):
    ref, members, unseen = folds
    assert abs(membership_attack(members, unseen, ref, ref, COLS, n_boot=20)["auc"] - 0.5) < 0.06


def test_bin_edges_come_from_the_reference_fold_only(folds):
    ref, members, _ = folds
    binner = QuantileBinner(5).fit(ref, ["a"])
    before = {k: v.copy() for k, v in binner.edges.items()}
    out = binner.transform(members * 1000)
    assert out["a"].between(0, 4).all()
    np.testing.assert_array_equal(before["a"], binner.edges["a"])


def test_similarity_limits():
    a = pd.DataFrame({"x": [0, 0, 1, 1]})
    assert binned_similarity(a, a, ["x"]) == pytest.approx(1)
    assert binned_similarity(a, pd.DataFrame({"x": [2, 2, 3, 3]}), ["x"]) == pytest.approx(0)
