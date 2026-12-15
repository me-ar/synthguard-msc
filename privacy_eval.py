"""Membership inference evaluation with a real hold-out set.

Question: given only the synthetic data, can an attacker tell which real records were used to
train the generator? Records used in training are *members*; records the generator never saw are
*non-members*. The attacker scores each record by how close it is to its nearest synthetic row.

AUC = 0.5 means the attacker does no better than guessing; 1.0 means total leakage.

This replaces the first version of the attack, which put its threshold at the 5th percentile of the
distances it was testing. That flags about 5% of records whatever the data looks like, so it did
not measure leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors


def three_way_split(df: pd.DataFrame, label: str, seed: int = 0):
    """Disjoint, label-stratified (reference, members, non_members); exact duplicates are removed."""
    df = df.drop_duplicates().sample(frac=1, random_state=seed)
    fold = df.groupby(label).cumcount() % 3
    return tuple(df[fold == i].reset_index(drop=True) for i in range(3))


def random_split(df: pd.DataFrame, fractions, seed: int = 0):
    """Disjoint random parts; exact duplicates are removed first."""
    df = df.drop_duplicates().sample(frac=1, random_state=seed)
    cuts = (np.cumsum(fractions)[:-1] * len(df)).round().astype(int)
    return [df.iloc[i].reset_index(drop=True) for i in np.split(np.arange(len(df)), cuts)]


class QuantileBinner:
    """Bins columns using edges from a reference fold, so edges never depend on member records."""

    def __init__(self, bins: int = 10):
        self.bins = bins

    def fit(self, reference: pd.DataFrame, cols: list[str]) -> "QuantileBinner":
        q = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = {c: np.unique(np.quantile(reference[c], q)) for c in cols}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c, edges in self.edges.items():
            out[c] = np.searchsorted(edges, df[c].to_numpy(), side="right")
        return out


def membership_attack(members, non_members, synthetic, reference, cols, n_boot=500, seed=0) -> dict:
    """Distance-to-closest-record attack. Features are scaled with the reference fold only."""
    mu = reference[cols].mean().to_numpy(float)
    sd = reference[cols].std().replace(0, 1).to_numpy(float)

    def scaled(df):
        return (df[cols].to_numpy(float) - mu) / sd

    nn = NearestNeighbors(n_neighbors=1).fit(scaled(synthetic))
    d_in = nn.kneighbors(scaled(members))[0].ravel()
    d_out = nn.kneighbors(scaled(non_members))[0].ravel()
    y = np.r_[np.ones(len(d_in)), np.zeros(len(d_out))]
    score = -np.r_[d_in, d_out]
    fpr, tpr, _ = roc_curve(y, score)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        a, b = rng.choice(d_in, len(d_in)), rng.choice(d_out, len(d_out))
        boot.append(roc_auc_score(y, -np.r_[a, b]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"auc": float(roc_auc_score(y, score)), "ci_low": float(lo), "ci_high": float(hi),
            "tpr_at_1pct_fpr": float(tpr[fpr <= 0.01].max()), "d_members": d_in, "d_non_members": d_out}


def binned_similarity(real: pd.DataFrame, synthetic: pd.DataFrame, cols: list[str]) -> float:
    """Mean (1 - Jensen-Shannon distance) over columns that were binned in the same way."""
    scores = []
    for c in cols:
        values = np.union1d(real[c].unique(), synthetic[c].unique())
        p = real[c].value_counts(normalize=True).reindex(values, fill_value=0)
        q = synthetic[c].value_counts(normalize=True).reindex(values, fill_value=0)
        scores.append(1 - jensenshannon(p, q, base=2))
    return float(np.mean(scores))
