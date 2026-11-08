"""Sequence-conditional LEACE: erase dataset identity *within* each sequence class.

Plain LEACE erases every linear direction that predicts the source dataset. Because the
datasets differ in which sequences they contain (seven are single-sequence), part of what
predicts the dataset is the sequence mix itself, so erasing the dataset must also remove
sequence information. Conditional LEACE removes only the directions along which datasets
differ given the sequence: the cross-covariance between features and dataset one-hot is
computed after centring both within each sequence class. If sequence decodability still
falls after this erasure, the dataset and sequence directions are shared beyond the
composition confound.

Inside every leave-one-dataset-out split (feature space and erasure fitted on the 16
training datasets, exactly as removal_lodo.py), conditions:
  before            benchmark probe
  leace             plain LEACE (rank 15), as in removal_lodo.py
  cond_full         conditional LEACE, full rank
  cond_full_ctrl    random projection of the same rank
  cond15            conditional LEACE, top 15 directions (rank-matched to plain LEACE)
  cond15_ctrl       random projection of rank 15 (identical to the LEACE control)

Reported per split: transfer to the held-out dataset, and inside the training datasets the
sequence decodability, dataset decodability, and dataset decodability among T1 scans only
(dataset identity that does not come from the sequence mix).

Writes results/tables/conditional_erasure.csv and conditional_erasure_summary.csv.
Usage: python conditional_erasure.py [--reps 3dino ...]
"""
from __future__ import annotations
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import OUT, SEED  # noqa: E402
from analyze_representations import add_qc_factors, load_rep  # noqa: E402
from cross_dataset_transfer import MODS, clf, fit_tr  # noqa: E402
from debias import factor_frame  # noqa: E402
from leace import leace_projection  # noqa: E402
from removal_eval import random_projection  # noqa: E402
from removal_lodo import decode  # noqa: E402
from results_lib import save_table  # noqa: E402

REPS = ["handcrafted", "untrained", "medical", "selfsup", "brainiac", "brainfm", "3dino", "sammed3d"]


def conditional_leace(X, ds, seq, rank=None, eps=1e-6):
    """LEACE with the feature/dataset cross-covariance taken within each sequence class."""
    datasets = np.unique(ds)
    Z = np.stack([(ds == c).astype(float) for c in datasets], axis=1)
    Xw, Zw = X.astype(float).copy(), Z.copy()
    for m in np.unique(seq):
        k = seq == m
        Xw[k] -= X[k].mean(0)
        Zw[k] -= Z[k].mean(0)
    n = len(X)
    Xc = X - X.mean(0)
    vals, vecs = np.linalg.eigh(Xc.T @ Xc / n)
    vals = np.clip(vals, eps, None)
    W = vecs @ np.diag(vals ** -0.5) @ vecs.T
    Winv = vecs @ np.diag(vals ** 0.5) @ vecs.T
    U, S, _ = np.linalg.svd(W @ (Xw.T @ Zw / n), full_matrices=False)
    r = int((S > eps * max(S.max(), eps)).sum())
    if rank is not None:
        r = min(r, rank)
    Ur = U[:, :r]
    return Winv @ (np.eye(X.shape[1]) - Ur @ Ur.T) @ W, r


def run(rep):
    idx = add_qc_factors(pd.read_parquet(OUT / "file_index.parquet").reset_index(drop=True))
    ff = factor_frame(idx)
    emb, cols = load_rep(rep)
    X = idx[["image_id"]].merge(emb, on="image_id", how="left")[cols].to_numpy(float)
    keep = ff["modality"].isin(MODS).to_numpy()
    ff, X = ff[keep].reset_index(drop=True), X[keep]
    y, ds, pat = ff["modality"].to_numpy(), ff["dataset"].to_numpy(), ff["patient"].to_numpy()

    rows = []
    for held in sorted(set(ds)):
        tr, te = ds != held, ds == held
        Ftr, Fte = fit_tr(X[tr], X[te])
        F = np.empty((len(X), Ftr.shape[1]))
        F[tr], F[te] = Ftr, Fte
        sc = StandardScaler().fit(F[tr])
        Zs = sc.transform(F)
        d = Zs.shape[1]
        k = len(set(y[te]))
        t1 = tr & (y == "T1")

        P_l, r_l = leace_projection(Zs[tr], ds[tr])
        P_cf, r_cf = conditional_leace(Zs[tr], ds[tr], y[tr])
        P_c15, r_c15 = conditional_leace(Zs[tr], ds[tr], y[tr], rank=15)
        conds = {
            "before": (np.eye(d), 0),
            "leace": (P_l, r_l),
            "cond_full": (P_cf, r_cf),
            "cond_full_ctrl": (random_projection(d, r_cf, SEED), r_cf),
            "cond15": (P_c15, r_c15),
            "cond15_ctrl": (random_projection(d, r_c15, SEED), r_c15),
        }
        for name, (P, r) in conds.items():
            Fx = sc.inverse_transform(Zs @ P)
            pred = clf().fit(Fx[tr], y[tr]).predict(Fx[te])
            rows.append(dict(
                representation=rep, dataset=held, n_modalities=k, condition=name, dims_removed=r,
                accuracy=accuracy_score(y[te], pred),
                balanced_acc=balanced_accuracy_score(y[te], pred) if k > 1 else np.nan,
                sequence_bacc=decode(Fx[tr], y[tr], pat[tr]),
                dataset_bacc=decode(Fx[tr], ds[tr], pat[tr]),
                dataset_bacc_t1=decode(Fx[t1], ds[t1], pat[t1]),
            ))
        b = {r["condition"]: r for r in rows if r["dataset"] == held}
        print(f"[{rep}] {held:14s} rank cond={r_cf} " + " ".join(
            f"{c}={v['accuracy']:.2f}/seq{v['sequence_bacc']:.2f}" for c, v in b.items()), flush=True)
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    for rep, g in df.groupby("representation", sort=False):
        multi = g[g.n_modalities > 1]
        base = multi[multi.condition == "before"].set_index("dataset").balanced_acc
        for cond, h in g.groupby("condition", sort=False):
            a = multi[multi.condition == cond].set_index("dataset").balanced_acc.loc[base.index]
            diff = a - base
            row = dict(representation=rep, condition=cond, dims_removed=h.dims_removed.mean(),
                       transfer_multi=a.mean(), delta_mean=diff.mean(), delta_min=diff.min(),
                       delta_max=diff.max(), n_better=int((diff > 0).sum()),
                       p_vs_before=wilcoxon(a, base).pvalue if (diff != 0).any() else 1.0,
                       single_accuracy=h[h.n_modalities == 1].accuracy.mean(),
                       sequence_bacc=h.sequence_bacc.mean(), dataset_bacc=h.dataset_bacc.mean(),
                       dataset_bacc_t1=h.dataset_bacc_t1.mean())
            out.append(row)
    return pd.DataFrame(out)


def main():
    reps = REPS
    if "--reps" in sys.argv:
        reps = [a for a in sys.argv[sys.argv.index("--reps") + 1:] if not a.startswith("--")]
    df = pd.concat([run(r) for r in reps], ignore_index=True)
    tag = "" if reps == REPS else "_" + "_".join(reps)
    save_table(df.round(4), f"conditional_erasure{tag}")
    s = summarize(df)
    save_table(s.round(4), f"conditional_erasure_summary{tag}")
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
