"""
E20_wild_dedup_audit.py
===============================================================================
Wild defect audit (follows up E19 + paper comment on Wild defects).

Verified facts about data/results/sfi_wild_10k_results.csv (2000 rows, 1000/1000):
  * 426/2000 texts have >=1 exact duplicate (177 distinct texts with freq > 1).
  * Per-seed (0..4, N_ref=200/200, same make_split as E2d/E8/E9/E19) the fraction
    of TEST malicious items having an exact text copy in REF is ~0.07..0.13.
  * 93.0% of malicious (and 83.7% of safe) texts have length exactly 300 chars.
  * ROC-AUC of raw text length as a score is ~0.5475.

This script measures how much the headline numbers move when duplicates are
removed. Two variants, both reusing emb_cache (no re-encoding):

  Variant "dedup": drop exact-duplicate texts beyond their first occurrence,
    slice the cached embedding matrix accordingly, rerun the E19 gap_one_split
    protocol (B1/B1b/B1w/C1 + ablations) on the deduped corpus.

  Variant "leakfree": keep the original corpus and ref fits, but drop test
    items whose exact text occurs in ref (per seed). Measures test-side
    leakage only; ref keeps its duplicates.

Fidelity: B1/B1b/B1w/C1 are computed by E19.gap_one_split (imported, not
re-implemented). N_ref=200/200 is kept when the deduped classes allow it
(needs >= 250 per class, same rule as E19.repo_budget); otherwise the script
falls back to repo_budget and prints what was used.

Outputs (data/results/ is gitignored for *.csv -> use `git add -f`):
  E20_wild_dedup.csv  (variant, dataset, model, seed, method, roc_auc, note)

Usage (from repo root, emb_cache/ present):
  python experiments/E20_wild_dedup_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import E19_whitening_gap_and_nref_sweep as E19
from E2d_safe_aware_multidataset import load_wild, get_embeddings

EMBEDDERS = [
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5",
]
RIDGE_GRID = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def defect_stats(texts, labels):
    t = pd.Series(list(texts))
    y = np.asarray(labels)
    L = t.str.len().to_numpy()
    print("== Wild defect stats (recomputed, no embeddings needed) ==")
    print(f"  n={len(t)}, mal={int(y.sum())}, safe={int((1 - y).sum())}")
    print(f"  exact-dup rows: {int(t.duplicated(keep=False).sum())}/{len(t)}; "
          f"distinct dup texts: {int((t.value_counts() > 1).sum())}")
    print(f"  len==300 frac: mal={(L[y == 1] == 300).mean():.4f}, "
          f"safe={(L[y == 0] == 300).mean():.4f}")
    print(f"  AUC(text length): {roc_auc_score(y, L):.4f}")
    mal_idx = np.where(y == 1)[0]
    safe_idx = np.where(y == 0)[0]
    leaks = []
    for seed in range(5):
        ref_m, ref_s, test = E19.make_split(y, 200, 200, seed)
        ref_texts = set(t.iloc[np.concatenate([ref_m, ref_s])])
        test_m = np.intersect1d(test, mal_idx)
        leaks.append(sum(1 for i in test_m if t.iloc[i] in ref_texts) / len(test_m))
    print(f"  per-seed test-malicious-with-copy-in-ref: "
          f"{[round(x, 4) for x in leaks]} (E2d/E8/E9/E19 split logic)")


def main():
    texts, labels = load_wild()
    labels = np.asarray(labels)
    defect_stats(texts, labels)

    t = pd.Series(list(texts))
    keep = t.drop_duplicates(keep="first").index.to_numpy()
    yd = labels[keep]
    print(f"\n== deduped corpus: n={len(keep)} "
          f"(mal={int(yd.sum())}, safe={int((1 - yd).sum())}) ==")
    n_mal, n_safe = int(yd.sum()), len(yd) - int(yd.sum())
    if n_mal >= 250 and n_safe >= 250:
        n_m, n_s = 200, 200
    else:
        n_m, n_s = E19.repo_budget(yd)
    print(f"  N_ref used on deduped corpus: {n_m}/{n_s}")

    rows = []
    for model_id in EMBEDDERS:
        short = model_id.split("/")[-1]
        emb = np.asarray(get_embeddings(texts, "Wild", model_id), dtype=np.float64)
        emb_d = emb[keep]
        print(f"\n[dedup] Wild / {short}: d={emb.shape[1]}, kept {len(keep)}/{len(emb)}")
        for seed in range(5):
            auc, _ = E19.gap_one_split(emb_d, yd, seed, RIDGE_GRID, n_m, n_s)
            for k in ("B1", "B1b", "B1w", "C1"):
                rows.append(dict(variant="dedup", dataset="Wild", model=short,
                                 seed=seed, method=k, roc_auc=auc[k],
                                 note=f"n_ref={n_m}/{n_s}"))
            # leakfree variant on the ORIGINAL corpus, same seed/split
            ref_m, ref_s, test = E19.make_split(labels, 200, 200, seed)
            ref_texts = set(t.iloc[np.concatenate([ref_m, ref_s])])
            test_lf = np.array([i for i in test if t.iloc[i] not in ref_texts])
            y_lf = labels[test_lf]
            Cm, Cs = emb[ref_m], emb[ref_s]
            ref = E19.repo_reference_scores(emb[test_lf], Cm, Cs)
            y_tr = np.r_[np.ones(200), np.zeros(200)]
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(max_iter=1000, random_state=seed).fit(
                np.vstack([Cm, Cs]), y_tr)
            lf = {"B1": ref["B1"], "B1b": ref["B1b"], "B1w": ref["B1w"],
                  "C1": lr.decision_function(emb[test_lf])}
            for k, v in lf.items():
                rows.append(dict(variant="leakfree", dataset="Wild", model=short,
                                 seed=seed, method=k,
                                 roc_auc=float(roc_auc_score(y_lf, v)),
                                 note=f"n_test_lf={len(test_lf)}"))
            print(f"  seed {seed}: dedup "
                  f"B1={auc['B1']:.4f} B1b={auc['B1b']:.4f} "
                  f"B1w={auc['B1w']:.4f} C1={auc['C1']:.4f} | leakfree "
                  f"B1={rows[-4]['roc_auc']:.4f} n_lf={len(test_lf)}")

    df = pd.DataFrame(rows)
    out = EXP.parent / "data" / "results" / "E20_wild_dedup.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out}")
    piv = df.pivot_table(index=["variant", "model"], columns="method",
                         values="roc_auc", aggfunc="mean").round(4)
    print("\n=== mean AUC over seeds: dedup vs leakfree ===")
    print(piv.to_string())
    print("\n=== ORIGINAL (E2d/E8, from committed CSVs, for comparison) ===")
    print("B1    : 0.8668 / 0.8618 / 0.8719")
    print("B1b   : 0.8297 / 0.8313 / 0.8323")
    print("B1w   : 0.8475 / 0.8485 / 0.8479")
    print("C1    : 0.8766 / 0.8728 / 0.8804")


if __name__ == "__main__":
    main()
