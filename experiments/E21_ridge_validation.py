"""
E21_ridge_validation.py
===============================================================================
Follow-up of E19 (point 4 of the user list, 09.10.2026): the E19 ridge sweep
picked lambda on the TEST split, so "B1w(lambda>=3) > B1 on Wild" is a
sensitivity diagnostic, not a method result. Here lambda is picked on a held-out
VALIDATION split carved out of the calibration budget, and the winner is
evaluated once on TEST.

Protocol (per dataset x embedder x seed 0..4):
  calibration C (same make_split as E2d/E8/E9/E19: 200/200; XSTest 66/83)
    -> fit F (75% of each class) + validation V (25% of each class).
  Candidates: B1w with S_emp_W estimated on F only,
    W(lam) = inv_sqrt(S_emp_W + lam * mu * I), mu = tr(S_emp_W)/d,
    lam in {0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10} (same grid as E19),
    centroids/mu_mid from FULL C (centring barely matters, E19 poolmean ~= 0).
  lam* = argmax AUC on V. Final: B1w(lam*) scored on TEST (everything else).
Reference numbers for B1 / B1b / B1w(LW) / C1 are taken from the committed
E19 CSVs (same splits would need identical make_split streams; instead B1 is
recomputed on full C in-script for exact pairing, the rest is cited from E19).

Outputs (data/results/ is gitignored for *.csv -> use `git add -f`):
  E21_ridge_validation.csv  (dataset, model, seed, lam_star, val_auc,
                             test_auc_b1w_lamstar, test_auc_b1, n_fit_*, n_val_*)

Usage:
  python experiments/E21_ridge_validation.py
  python experiments/E21_ridge_validation.py --embedders qwen   # slow (eigh 4096)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import E19_whitening_gap_and_nref_sweep as E19
from E2d_safe_aware_multidataset import (
    load_toxicchat, load_wild, load_xstest, get_embeddings)

LAM_GRID = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def fit_val_split(ref_idx, frac=0.75, seed=0):
    rng = np.random.default_rng(1000 + seed)
    ref_idx = np.asarray(ref_idx)
    rng.shuffle(ref_idx)
    k = int(round(frac * len(ref_idx)))
    return ref_idx[:k], ref_idx[k:]


def b1w_lambda_scores(emb_fit_m, emb_fit_s, mu_mid_fit, S_emp_W, mu_tr,
                      lam, X, mu_c, d_c):
    d = emb_fit_m.shape[1]
    W = E19.inv_sqrt(S_emp_W + lam * mu_tr * np.eye(d))
    f = lambda z: E19.l2norm((z - mu_mid_fit) @ W)  # noqa: E731
    dd = f(emb_fit_m).mean(0) - f(emb_fit_s).mean(0)
    dd = dd / (np.linalg.norm(dd) + 1e-15)
    _ = (X, mu_c, d_c)
    return f(X) @ dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedders", nargs="+",
                    default=["mpnet", "bge-base", "bge-large"],
                    choices=list(E19.EMBEDDER_IDS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    datasets = {"ToxicChat": load_toxicchat(), "Wild": load_wild(),
                "XSTest": load_xstest()}
    out_dir = Path(args.outdir) if args.outdir else EXP.parent / "data" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dname, (texts, labels) in datasets.items():
        labels = np.asarray(labels)
        for key in args.embedders:
            model_id = E19.EMBEDDER_IDS[key]
            emb = np.asarray(get_embeddings(texts, dname, model_id),
                             dtype=np.float64)
            short = model_id.split("/")[-1]
            d = emb.shape[1]
            print(f"\n[E21] {dname} / {short}: d={d}")
            for seed in range(args.seeds):
                t0 = time.time()
                n_m, n_s = E19.repo_budget(labels)
                ref_m, ref_s, test = E19.make_split(labels, n_m, n_s, seed)
                fit_m, val_m = fit_val_split(ref_m, 0.75, seed)
                fit_s, val_s = fit_val_split(ref_s, 0.75, seed)
                Fm, Fs = emb[fit_m], emb[fit_s]
                V, yV = emb[np.concatenate([val_m, val_s])], np.r_[
                    np.ones(len(val_m)), np.zeros(len(val_s))]
                X, y = emb[test], labels[test]
                Cm, Cs = emb[ref_m], emb[ref_s]
                mu_mid = 0.5 * (Cm.mean(0) + Cs.mean(0))
                S_emp_W = 0.5 * (np.cov((Fm - Fm.mean(0)).T, bias=True)
                                 + np.cov((Fs - Fs.mean(0)).T, bias=True))
                mu_tr = float(np.trace(S_emp_W) / d)
                val_auc = {}
                for lam in LAM_GRID:
                    val_auc[lam] = float(roc_auc_score(
                        yV, b1w_lambda_scores(Fm, Fs, 0.5 * (Fm.mean(0) + Fs.mean(0)),
                                             S_emp_W, mu_tr, lam, V, None, None)))
                lam_star = max(val_auc, key=val_auc.get)
                s_star = b1w_lambda_scores(Fm, Fs, 0.5 * (Fm.mean(0) + Fs.mean(0)),
                                           S_emp_W, mu_tr, lam_star, X, None, None)
                test_star = float(roc_auc_score(y, s_star))
                test_b1 = float(roc_auc_score(y, E19.b1_scores(X, Cm, Cs)))
                rows.append(dict(dataset=dname, model=short, dim=d, seed=seed,
                                 n_fit_mal=len(fit_m), n_fit_safe=len(fit_s),
                                 n_val=len(V), n_test=len(test),
                                 lam_star=lam_star, val_auc=val_auc[lam_star],
                                 test_auc_b1w_lamstar=test_star,
                                 test_auc_b1=test_b1))
                print(f"  seed {seed}: lam*={lam_star:g} "
                      f"val={val_auc[lam_star]:.4f} test(B1w*)={test_star:.4f} "
                      f"test(B1)={test_b1:.4f} ({time.time() - t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "E21_ridge_validation.csv", index=False)
    print(f"\nwrote {out_dir / 'E21_ridge_validation.csv'}")
    g = df.groupby(["dataset", "model"])
    print("\n=== lam* distribution (count per grid value) ===")
    print(df.groupby(["dataset", "model", "lam_star"]).size().to_string())
    print("\n=== test AUC: B1w(lam*) vs B1 (mean over seeds) ===")
    piv = df.pivot_table(index=["dataset", "model"], columns=None,
                         values=["test_auc_b1w_lamstar", "test_auc_b1"],
                         aggfunc="mean").round(4)
    print(piv.to_string())
    dd = (df.set_index(["dataset", "model", "seed"])["test_auc_b1w_lamstar"]
          - df.set_index(["dataset", "model", "seed"])["test_auc_b1"])
    print("\nB1w(lam*) - B1 paired diff (mean [min, max]) per cell:")
    print(dd.groupby(level=[0, 1]).agg(["mean", "min", "max"]).round(4).to_string())


if __name__ == "__main__":
    main()
