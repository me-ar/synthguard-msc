"""Compare generators with a hold-out membership attack and like-for-like quality.

Every generator is trained on the same member records and compared on the same eight binned columns.

    python 10_holdout_mia.py --data Dissertation/data/creditcard.csv
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from privacy_eval import QuantileBinner, binned_similarity, membership_attack, three_way_split

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
CONTINUOUS = ["V1", "V2", "V3", "V4", "V14", "V17", "Amount"]
LABEL = "Class"
COLS = CONTINUOUS + [LABEL]
EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]


def load_sample(path):
    df = pd.read_csv(path)
    df[LABEL] = df[LABEL].astype(str).str.strip("'\"").astype(int)
    legit = df[df[LABEL] == 0].sample(n=5000, random_state=42)   # same sample as 02_train_ctgan.py
    return pd.concat([df[df[LABEL] == 1], legit])[COLS].reset_index(drop=True)


def sdv_sample(name, members, epochs):
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(members)
    for c in CONTINUOUS:
        meta.update_column(column_name=c, sdtype="numerical")
    meta.update_column(column_name=LABEL, sdtype="categorical")
    model = CTGANSynthesizer(meta, epochs=epochs) if name == "CTGAN" else GaussianCopulaSynthesizer(meta)
    model.fit(members)
    return model.sample(len(members))


def mwem_sample(members_binned, epsilon):
    from snsynth import Synthesizer
    synth = Synthesizer.create("mwem", epsilon=epsilon, split_factor=4)
    synth.fit(members_binned, categorical_columns=COLS, preprocessor_eps=0.0)
    out = synth.sample(len(members_binned))
    return pd.DataFrame(out, columns=COLS).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=HERE / "Dissertation/data/creditcard.csv")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    sample = load_sample(args.data)
    rows = []
    for seed in range(args.seeds):
        import torch
        np.random.seed(seed); torch.manual_seed(seed)
        ref, members, non_members = three_way_split(sample, LABEL, seed)
        binner = QuantileBinner().fit(ref, CONTINUOUS)
        ref_b, mem_b, non_b = (binner.transform(d) for d in (ref, members, non_members))

        def record(name, synth_b, raw=None):
            attack = (membership_attack(members, non_members, raw, ref, COLS) if raw is not None
                      else membership_attack(mem_b, non_b, synth_b, ref_b, COLS))
            attack = {k: v for k, v in attack.items() if not k.startswith("d_")}
            rows.append({"generator": name, "seed": seed, "attack_space": "raw" if raw is not None else "binned",
                         "quality": binned_similarity(mem_b, synth_b, COLS), **attack})
            print(rows[-1], flush=True)

        record("Control: exact copy of members (raw)", mem_b, members)
        record("Control: exact copy of members (binned)", mem_b)
        record("Control: unseen real records", ref_b, ref)
        for name in ("GaussianCopula", "CTGAN"):
            s = sdv_sample(name, members, args.epochs)
            record(name, binner.transform(s), s)
        for eps in EPSILONS:
            record(f"MWEM (epsilon={eps})", mwem_sample(mem_b, eps))

    runs = pd.DataFrame(rows)
    out = HERE / "Dissertation/results"
    runs.round(4).to_json(out / "holdout_mia_runs.json", orient="records", indent=1)
    g = runs.groupby("generator", sort=False)
    summary = g[["quality", "auc"]].mean()
    summary["auc_min"], summary["auc_max"] = g["auc"].min(), g["auc"].max()
    lines = ["| Generator | Quality | Attack AUC (range over seeds) |", "|---|---|---|"]
    for n, r in summary.iterrows():
        lines.append(f"| {n} | {r.quality:.1%} | {r.auc:.3f} ({r.auc_min:.3f}-{r.auc_max:.3f}) |")
    (out / "holdout_mia.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
