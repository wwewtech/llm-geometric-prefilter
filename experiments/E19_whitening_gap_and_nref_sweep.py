"""
E19_whitening_gap_and_nref_sweep.py
================================================================================
Two open questions from the paper audit (08.10.2026), both answerable only on
real embeddings:

 Part "gap"  -- WHY does B1w (Sigma_W whitening) differ from B1b (Sigma_T
                whitening)?  Algebra says that, with the same covariance
                estimator and the same centring, Sigma_T^-1 d  is proportional to
                Sigma_W^-1 d  (Sherman-Morrison), so formula (6) of the paper
                changes the NORM of d in the whitened metric, not the RANKING.
                A gap can therefore only come from the finite-sample pieces
                that differ in code:
                  (a) Ledoit-Wolf shrinkage intensity / effective ridge of the
                      pooled estimate vs. the class-wise estimates;
                  (b) the L2 re-normalisation after whitening (nonlinear);
                  (c) centring (pooled mean vs. midpoint of class means;
                      differs only when N_mal != N_safe, i.e. XSTest 66/83);
                  (d) class-wise vs pooled shrinkage.
                This part isolates (a)-(d) with ablations that keep everything
                else fixed.  NOTHING here is assumed in advance: report whatever
                comes out.

 Part "nref" -- Does B1 beat logistic regression (C1) when the calibration set
                is small?  At N_ref = 200 per class C1 > B1 in 12/12
                dataset x embedder cells (E2d/E2q).  The claimed few-shot
                advantage of B1 has no committed CSV.  This part sweeps
                N_ref per class in {2,5,10,20,50,100,200} for B1, B1b, B1w, C1
                (repo default, C=1) and C1 with C=100.

Protocol (identical to E2d/E8/E9 so that numbers are comparable):
  np.random.seed(seed); ref_mal = choice(mal_idx, n, replace=False);
  ref_safe = choice(safe_idx, n, replace=False); test = everything else;
  ROC-AUC; seeds 0..4.  Dataset loaders and the embedding cache are imported
  from E2d_safe_aware_multidataset.py (no re-implementation).

Fidelity guard: B1 / B1b / B1w computed here are checked against (1) verbatim
copies of the repo classes (tolerance 1e-9) and (2) the committed
data/results/E8_sigma_w.csv when it exists (tolerance 1e-6).  If the guard
fails the script stops: a reimplementation that does not reproduce the
published numbers is not allowed to produce new ones.

Usage (from repo root, with the embedding cache present in emb_cache/):
  python experiments/E19_whitening_gap_and_nref_sweep.py --part gap
  python experiments/E19_whitening_gap_and_nref_sweep.py --part nref
  python experiments/E19_whitening_gap_and_nref_sweep.py --selftest     # no data needed
Optional: --embedders mpnet bge-base bge-large   (default: these three)
          --seeds 5   --ridge-grid 0.001 0.01 0.03 0.1 0.3 1 3 10
Qwen3-Embedding-8B (d=4096) is NOT in the default list: eigh on 4096x4096 is
slow (~minutes per call, ~10 calls per seed in part "gap").

Outputs (data/results/ is gitignored for *.csv -> use `git add -f`):
  E19_gap_ablation.csv, E19_gap_diagnostics.csv, E19_nref_sweep.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

N_REF_GRID = [2, 5, 10, 20, 50, 100, 200]
EMBEDDER_IDS = {
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "bge-large": "BAAI/bge-large-en-v1.5",
    # NOTE (09.10.2026): Qwen3 added for the E19 gap rerun (point 3).
    # Cache mapping via E2d.get_embeddings: ToxicChat/XSTest use
    # "{dataset}_Qwen_Qwen3-Embedding-8B.npy"; Wild reuses the legacy
    # "Qwen_Qwen3-Embedding-8B.npy" verbatim (E2d/E2e protocol). The sibling
    # file "Wild_Qwen_Qwen3-Embedding-8B.npy" is NOT used by the repo protocol
    # (differs by up to ~19 per coordinate) and stays untouched.
    "qwen": "Qwen/Qwen3-Embedding-8B",
}


# ----------------------------------------------------------------------------
# basic helpers
# ----------------------------------------------------------------------------
def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-15)


def inv_sqrt(S: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(S)
    evals = np.maximum(evals, 1e-12)
    return evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T


def lw(centered: np.ndarray):
    """Ledoit-Wolf covariance, shrinkage rho and mu = tr(S)/d (as sklearn)."""
    est = LedoitWolf().fit(centered)
    cov = est.covariance_
    return cov, float(est.shrinkage_), float(np.trace(cov) / cov.shape[0])


def b1_scores(X, ref_m, ref_s):
    """Verbatim logic of E8.score_discriminant (raw space)."""
    d = ref_m.mean(0) - ref_s.mean(0)
    d = d / (np.linalg.norm(d) + 1e-15)
    return l2norm(X) @ d


def whitened_scores(X, ref_m, ref_s, mu, W):
    """Whiten -> L2-renormalise -> centroid difference -> cosine (repo pipeline),
    and the same WITHOUT the renormalisation (pure linear LDA-type score)."""
    out = {}
    for tag, f in (("", lambda z: l2norm((z - mu) @ W)),
                   ("_norenorm", lambda z: (z - mu) @ W)):
        d = f(ref_m).mean(0) - f(ref_s).mean(0)
        d = d / (np.linalg.norm(d) + 1e-15)
        out[tag] = f(X) @ d
    return out


# ----------------------------------------------------------------------------
# verbatim copies of the repo classes (fidelity reference; do not edit)
# ----------------------------------------------------------------------------
class _RepoSphericalWhitening:  # src/rsfi/whitening.py, method="ledoit_wolf"
    def fit(self, data):
        self.mu = np.mean(data, axis=0)
        centered = data - self.mu
        lw_ = LedoitWolf().fit(centered)
        evals, evecs = np.linalg.eigh(lw_.covariance_)
        evals = np.maximum(evals, 1e-12)
        self.W = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T

    def transform(self, x):
        return l2norm((x - self.mu) @ self.W)


class _RepoPooledWithinClassWhitening:  # experiments/E8_sigma_w_whitening.py
    def fit(self, ref_mal, ref_safe):
        mu_mal, mu_safe = ref_mal.mean(0), ref_safe.mean(0)
        self.mu = 0.5 * (mu_mal + mu_safe)
        lw_mal = LedoitWolf().fit(ref_mal - mu_mal)
        lw_safe = LedoitWolf().fit(ref_safe - mu_safe)
        sigma_w = 0.5 * (lw_mal.covariance_ + lw_safe.covariance_)
        evals, evecs = np.linalg.eigh(sigma_w)
        evals = np.maximum(evals, 1e-12)
        self.W = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        return self

    def transform(self, x):
        return l2norm((x - self.mu) @ self.W)


def repo_reference_scores(X, ref_m, ref_s):
    ref_comb = np.vstack([ref_m, ref_s])
    wt = _RepoSphericalWhitening()
    wt.fit(ref_comb)
    ww = _RepoPooledWithinClassWhitening().fit(ref_m, ref_s)
    return {
        "B1": b1_scores(X, ref_m, ref_s),
        "B1b": b1_scores(wt.transform(X), wt.transform(ref_m), wt.transform(ref_s)),
        "B1w": b1_scores(ww.transform(X), ww.transform(ref_m), ww.transform(ref_s)),
    }


# ----------------------------------------------------------------------------
# split (identical to E2d / E8 / E9)
# ----------------------------------------------------------------------------
def make_split(labels, n_m, n_s, seed):
    mal_idx = np.where(labels == 1)[0]
    safe_idx = np.where(labels == 0)[0]
    np.random.seed(seed)
    ref_m_idx = np.random.choice(mal_idx, size=n_m, replace=False)
    ref_s_idx = np.random.choice(safe_idx, size=n_s, replace=False)
    test_idx = np.concatenate([np.setdiff1d(mal_idx, ref_m_idx),
                               np.setdiff1d(safe_idx, ref_s_idx)])
    return ref_m_idx, ref_s_idx, test_idx


def repo_budget(labels):
    n_mal = int(labels.sum())
    n_safe = len(labels) - n_mal
    if n_mal < 250 or n_safe < 250:
        return max(10, n_mal // 3), max(10, n_safe // 3)
    return 200, 200


# ----------------------------------------------------------------------------
# Part "gap"
# ----------------------------------------------------------------------------
def gap_one_split(emb, labels, seed, ridge_grid, n_m, n_s):
    ref_m_idx, ref_s_idx, test_idx = make_split(labels, n_m, n_s, seed)
    X, y = emb[test_idx], labels[test_idx]
    Cm, Cs = emb[ref_m_idx], emb[ref_s_idx]
    comb = np.vstack([Cm, Cs])
    pi_m, pi_s = n_m / (n_m + n_s), n_s / (n_m + n_s)
    mu_pool = comb.mean(0)
    mu_mid = 0.5 * (Cm.mean(0) + Cs.mean(0))
    dh = Cm.mean(0) - Cs.mean(0)
    d = emb.shape[1]

    # covariance estimates -----------------------------------------------------
    S_T, rho_T, mu_T = lw(comb - mu_pool)
    S_m, rho_m, mu_m = lw(Cm - Cm.mean(0))
    S_s, rho_s, mu_s = lw(Cs - Cs.mean(0))
    S_W = 0.5 * (S_m + S_s)
    rho_W = 0.5 * (rho_m + rho_s)
    mu_W = 0.5 * (mu_m + mu_s)
    W_T, W_W = inv_sqrt(S_T), inv_sqrt(S_W)

    scores = {"B1": b1_scores(X, Cm, Cs)}
    for name, mu, W in (("B1b", mu_pool, W_T), ("B1w", mu_mid, W_W),
                        ("B1w_poolmean", mu_pool, W_W)):          # (c) centring
        for tag, s in whitened_scores(X, Cm, Cs, mu, W).items():  # (b) renorm
            scores[name + tag] = s

    # (a) same ridge as B1w, rank-one between-class term added by hand -----------
    S_same = S_W + pi_m * pi_s * np.outer(dh, dh)
    for tag, s in whitened_scores(X, Cm, Cs, mu_pool, inv_sqrt(S_same)).items():
        scores["B1b_sameLWridge" + tag] = s

    # (a)/(d) ridge sweep on the within-class EMPIRICAL covariance --------------
    S_emp_W = 0.5 * (np.cov((Cm - Cm.mean(0)).T, bias=True)
                     + np.cov((Cs - Cs.mean(0)).T, bias=True))
    mu_emp = np.trace(S_emp_W) / d
    for lam in ridge_grid:
        W_r = inv_sqrt(S_emp_W + lam * mu_emp * np.eye(d))
        scores[f"B1w_ridge{lam:g}"] = whitened_scores(X, Cm, Cs, mu_mid, W_r)[""]

    # supervised reference ------------------------------------------------------
    y_tr = np.r_[np.ones(n_m), np.zeros(n_s)]
    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(comb, y_tr)
    scores["C1"] = lr.decision_function(X)

    auc = {k: float(roc_auc_score(y, v)) for k, v in scores.items()}

    # fidelity guard 1: verbatim repo classes ------------------------------------
    # NOTE (09.10.2026, measured): AUC-level comparison is unstable here because
    # the whitened+renormalised cosine scores contain exact ties (Wild /
    # bge-large-en-v1.5, seed 3: 104 zero gaps in sorted test scores, min
    # positive gap 6.9e-18). Score-level identity holds to 1.7e-16 (machine
    # epsilon) while AUC differs by 1.56e-6 purely from tie-breaking. The guard
    # therefore compares SCORES (tol 1e-12); the AUC cross-check uses 1e-4,
    # still 10x below the smallest real effect in the paper (0.0011).
    ref = repo_reference_scores(X, Cm, Cs)
    for k in ("B1", "B1b", "B1w"):
        sd = float(np.max(np.abs(np.asarray(ref[k]) - np.asarray(scores[k]))))
        if sd > 1e-12:
            raise RuntimeError(f"Fidelity guard failed for {k}: max|dscores|={sd:.3e}")
        a = float(roc_auc_score(y, ref[k]))
        if abs(a - auc[k]) > 1e-4:
            raise RuntimeError(f"Fidelity guard failed for {k}: {a} vs {auc[k]}")

    # diagnostics ---------------------------------------------------------------
    # linear (no-renorm) raw-space directions v_T = S_T^-1 dh, v_W = S_W^-1 dh
    v_T, v_W = np.linalg.solve(S_T, dh), np.linalg.solve(S_W, dh)
    cos_vTvW = float(v_T @ v_W / (np.linalg.norm(v_T) * np.linalg.norm(v_W)))
    from scipy.stats import spearmanr
    diag = dict(
        rho_T=rho_T, rho_W=rho_W, mu_T=mu_T, mu_W=mu_W,
        ridge_abs_T=rho_T * mu_T / (1 - rho_T), ridge_abs_W=rho_W * mu_W / (1 - rho_W),
        rW2=float(dh @ np.linalg.solve(S_W, dh)),
        rT2=float(dh @ np.linalg.solve(S_T, dh)),
        cos_SigmaT_inv_d__SigmaW_inv_d=cos_vTvW,
        spearman_test_scores_B1b_B1w=float(spearmanr(scores["B1b"], scores["B1w"])[0]),
        spearman_test_scores_B1b_B1w_norenorm=float(
            spearmanr(scores["B1b_norenorm"], scores["B1w_norenorm"])[0]),
        pi_m=pi_m, pi_s=pi_s, n_test=len(test_idx),
    )
    return auc, diag


# ----------------------------------------------------------------------------
# Part "nref"
# ----------------------------------------------------------------------------
def nref_one_split(emb, labels, seed, n):
    ref_m_idx, ref_s_idx, test_idx = make_split(labels, n, n, seed)
    X, y = emb[test_idx], labels[test_idx]
    Cm, Cs = emb[ref_m_idx], emb[ref_s_idx]
    comb = np.vstack([Cm, Cs])
    y_tr = np.r_[np.ones(n), np.zeros(n)]
    out = {"B1": float(roc_auc_score(y, b1_scores(X, Cm, Cs)))}
    try:
        S_T, _, _ = lw(comb - comb.mean(0))
        s = whitened_scores(X, Cm, Cs, comb.mean(0), inv_sqrt(S_T))[""]
        out["B1b"] = float(roc_auc_score(y, s))
        mu_mid = 0.5 * (Cm.mean(0) + Cs.mean(0))
        S_W = 0.5 * (lw(Cm - Cm.mean(0))[0] + lw(Cs - Cs.mean(0))[0])
        s = whitened_scores(X, Cm, Cs, mu_mid, inv_sqrt(S_W))[""]
        out["B1w"] = float(roc_auc_score(y, s))
    except Exception as e:  # tiny N: LW may be degenerate; record, do not hide
        out["B1b"] = out["B1w"] = float("nan")
        print(f"    [warn] whitening failed at N={n}, seed={seed}: {e}")
    for name, C in (("C1", 1.0), ("C1_C100", 100.0)):
        lr = LogisticRegression(C=C, max_iter=1000, random_state=seed).fit(comb, y_tr)
        out[name] = float(roc_auc_score(y, lr.decision_function(X)))
    return out, len(test_idx)


# ----------------------------------------------------------------------------
# data access
# ----------------------------------------------------------------------------
def load_real(embedder_keys):
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(root / "src"))
    from E2d_safe_aware_multidataset import (  # noqa: E402
        load_toxicchat, load_wild, load_xstest, get_embeddings)
    datasets = {"ToxicChat": load_toxicchat(), "Wild": load_wild(), "XSTest": load_xstest()}
    out = {}
    for dname, (texts, labels) in datasets.items():
        labels = np.array(labels)
        for key in embedder_keys:
            emb = np.asarray(get_embeddings(texts, dname, EMBEDDER_IDS[key]), dtype=np.float64)
            out[(dname, EMBEDDER_IDS[key].split("/")[-1])] = (emb, labels)
    return out, root / "data" / "results"


def load_synthetic(seed=0, d=256, n=1500):
    """Selftest only. NOT real data; exists to exercise every code path."""
    rng = np.random.default_rng(seed)
    lam = np.arange(1, d + 1) ** -1.2
    lam /= lam.sum()
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    sd = np.sqrt(lam)
    dvec = Q @ (rng.standard_normal(d) * sd ** 0.5)
    dvec = 0.12 * dvec / np.linalg.norm(dvec)
    Xm = rng.standard_normal((n, d)) * sd @ Q.T + 0.5 * dvec
    Xs = rng.standard_normal((n, d)) * sd @ Q.T - 0.5 * dvec
    emb = l2norm(np.vstack([Xm, Xs]))
    labels = np.r_[np.ones(n), np.zeros(n)].astype(int)
    return {("SYN", "synthetic-d%d" % d): (emb, labels)}, None


# ----------------------------------------------------------------------------
def summarise_gap(df_auc):
    p = df_auc.pivot_table(index=["dataset", "model", "seed"], columns="method", values="roc_auc")
    print("\n=== AUC mean +- std over seeds ===")
    cols = [c for c in p.columns]
    m = p.groupby(["dataset", "model"]).agg(["mean", "std"])
    for idx in m.index:
        print(f"\n{idx}")
        for c in cols:
            print(f"   {c:<28s} {m.loc[idx, (c, 'mean')]:.4f} +- {m.loc[idx, (c, 'std')]:.4f}")
    print("\n=== paired per-seed differences (mean, min, max) ===")
    pairs = [("B1w", "B1b"), ("B1w_norenorm", "B1b_norenorm"), ("B1b_sameLWridge", "B1w"),
             ("B1b_sameLWridge", "B1b"), ("B1w_poolmean", "B1w"), ("C1", "B1w")]
    for (ds, mo), g in p.groupby(level=[0, 1]):
        print(f"\n{ds} / {mo}")
        for a, b in pairs:
            if a in g and b in g:
                dd = g[a] - g[b]
                print(f"   {a} - {b}: {dd.mean():+.4f}  [{dd.min():+.4f}, {dd.max():+.4f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["gap", "nref", "both"], default="both")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--embedders", nargs="+", default=["mpnet", "bge-base", "bge-large"],
                    choices=list(EMBEDDER_IDS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ridge-grid", type=float, nargs="+",
                    default=[0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
    ap.add_argument("--selftest-dim", type=int, default=256, help="dimension of the synthetic selftest data")
    ap.add_argument("--no-fidelity", action="store_true",
                    help="skip comparison with committed E8_sigma_w.csv")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    data, res_dir = load_synthetic(d=args.selftest_dim) if args.selftest else load_real(args.embedders)
    out_dir = Path(args.outdir) if args.outdir else (res_dir or Path("."))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.selftest:
        print("*** SELFTEST on synthetic Gaussian data: output is NOT a result of the paper ***")

    if args.part in ("gap", "both"):
        rows, drows = [], []
        for (dname, model), (emb, labels) in data.items():
            n_m, n_s = repo_budget(labels)
            print(f"\n[gap] {dname} / {model}: d={emb.shape[1]}, N_ref={n_m}/{n_s}")
            for seed in range(args.seeds):
                t0 = time.time()
                auc, diag = gap_one_split(emb, labels, seed, args.ridge_grid, n_m, n_s)
                base = dict(dataset=dname, model=model, dim=emb.shape[1], seed=seed,
                            n_ref_mal=n_m, n_ref_safe=n_s)
                rows += [dict(base, method=k, roc_auc=v) for k, v in auc.items()]
                drows.append(dict(base, **diag))
                print(f"  seed {seed}: B1={auc['B1']:.4f} B1b={auc['B1b']:.4f} "
                      f"B1w={auc['B1w']:.4f} C1={auc['C1']:.4f} ({time.time() - t0:.1f}s)")
        df = pd.DataFrame(rows)
        # fidelity guard 2: committed E8 numbers
        e8 = (res_dir / "E8_sigma_w.csv") if res_dir else None
        if e8 is not None and e8.exists() and not args.no_fidelity:
            ref = pd.read_csv(e8)
            mp = {"B1": "B1_raw", "B1b": "B1b_SigmaT_wh", "B1w": "B1w_SigmaW_wh"}
            bad = 0
            worst = 0.0
            for k, kk in mp.items():
                a = df[df.method == k].set_index(["dataset", "model", "seed"]).roc_auc
                b = ref[ref.method == kk].set_index(["dataset", "model", "seed"]).roc_auc
                j = a.to_frame("new").join(b.rename("old"), how="inner")
                # NOTE (09.10.2026): tol 1e-4, not 1e-6 — measured AUC tie noise
                # is 1.56e-6 on Wild/bge-large seed 3 at score identity 1.7e-16.
                d = (abs(j.new - j.old))
                bad += int((d > 1e-4).sum())
                worst = max(worst, float(d.max()) if len(d) else 0.0)
                print(f"  fidelity vs E8_sigma_w.csv, {k}: {len(j)} cells compared")
            if bad:
                sys.exit(f"FIDELITY FAILED: {bad} cells differ from committed E8 CSV by >1e-4")
            print(f"  fidelity vs committed E8 CSV: OK (worst |dAUC|={worst:.3e})")
        df.to_csv(out_dir / "E19_gap_ablation.csv", index=False)
        pd.DataFrame(drows).to_csv(out_dir / "E19_gap_diagnostics.csv", index=False)
        summarise_gap(df)
        dg = pd.DataFrame(drows).groupby(["dataset", "model"]).mean(numeric_only=True)
        print("\n=== diagnostics (mean over seeds) ===")
        print(dg[["rho_T", "rho_W", "ridge_abs_T", "ridge_abs_W", "rW2", "rT2",
                  "cos_SigmaT_inv_d__SigmaW_inv_d", "spearman_test_scores_B1b_B1w",
                  "spearman_test_scores_B1b_B1w_norenorm"]].round(4).to_string())

    if args.part in ("nref", "both"):
        rows = []
        for (dname, model), (emb, labels) in data.items():
            n_mal = int(labels.sum())
            n_safe = len(labels) - n_mal
            cap = min(n_mal, n_safe) // 2
            print(f"\n[nref] {dname} / {model}")
            for n in [g for g in N_REF_GRID if g <= cap]:
                for seed in range(args.seeds):
                    o, n_test = nref_one_split(emb, labels, seed, n)
                    for k, v in o.items():
                        rows.append(dict(dataset=dname, model=model, dim=emb.shape[1],
                                         seed=seed, n_ref_per_class=n, n_test=n_test,
                                         method=k, roc_auc=v))
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "E19_nref_sweep.csv", index=False)
        g = df.groupby(["dataset", "model", "n_ref_per_class", "method"]).roc_auc.agg(["mean", "std"])
        print("\n=== N_ref sweep, ROC-AUC mean +- std ===")
        piv = g["mean"].unstack("method").round(4)
        print(piv.to_string())
        d = (piv["C1"] - piv["B1"])
        print("\nC1 - B1 by N_ref (mean over cells):")
        print(d.groupby("n_ref_per_class").agg(["mean", "min", "max"]).round(4).to_string())
        print("\nB1 > C1 in cells (count / total) by N_ref:")
        print((d < 0).groupby("n_ref_per_class").agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
