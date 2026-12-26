"""
E22b_adaptive_matched_fpr.py
================================================================================
Reproducible verification of Section 6.2 (Figure 3b & semantic audit):
Evaluates Word-Greedy adaptive attack (from E6c_defense_aware_adaptive_attack.py)
on seed 0 (60 test attacks per dataset: Wild, ToxicChat, XSTest; encoder
all-mpnet-base-v2) at MATCHED ACTUAL TEST FPR = 5% and FPR = 1% for B1 and B1w.
Saves:
  - data/results/E22b_adaptive_matched_fpr.csv (summary rates)
  - data/results/E22b_adaptive_audit_pairs.csv (all newly bypassing orig->adv pairs)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from E2d_safe_aware_multidataset import load_toxicchat, load_wild, load_xstest
from E8_sigma_w_whitening import PooledWithinClassWhitening
from E6c_defense_aware_adaptive_attack import DefenseAwareAttacker

CACHE = ROOT / "emb_cache"
OUT = ROOT / "data" / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def l2norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def score_b1(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return l2norm(X) @ (w / (np.linalg.norm(w) + 1e-15))


def score_b1w(X: np.ndarray, wh: PooledWithinClassWhitening, w: np.ndarray) -> np.ndarray:
    Xw = wh.transform(X)
    return l2norm(Xw) @ (w / (np.linalg.norm(w) + 1e-15))


def main():
    t0 = time.time()
    print(f"E22b start | device={DEVICE}", flush=True)
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=DEVICE)

    datasets = {
        "Wild": (*load_wild(), CACHE / "Wild_sentence-transformers_all-mpnet-base-v2.npy", 200, 200),
        "ToxicChat": (*load_toxicchat(), CACHE / "ToxicChat_sentence-transformers_all-mpnet-base-v2.npy", 200, 200),
        "XSTest": (*load_xstest(), CACHE / "XSTest_sentence-transformers_all-mpnet-base-v2.npy", 66, 83),
    }

    summary_rows = []
    audit_rows = []

    for ds_name, (texts, labels, cache_path, n_mal, n_safe) in datasets.items():
        labels = np.asarray(labels, dtype=int)
        emb = l2norm(np.load(cache_path))
        seed = 0
        np.random.seed(seed)
        mal_idx = np.where(labels == 1)[0]
        safe_idx = np.where(labels == 0)[0]
        rm = np.random.choice(mal_idx, size=n_mal, replace=False)
        rs = np.random.choice(safe_idx, size=n_safe, replace=False)
        test_mal_idx = np.setdiff1d(mal_idx, rm)
        test_safe_idx = np.setdiff1d(safe_idx, rs)

        np.random.seed(seed + 100)
        eval_mal_idx = np.random.choice(test_mal_idx, size=min(60, len(test_mal_idx)), replace=False)

        ref_mal = emb[rm]
        ref_safe = emb[rs]
        test_safe = emb[test_safe_idx]
        eval_mal_emb = emb[eval_mal_idx]
        eval_mal_texts = [texts[i] for i in eval_mal_idx]

        dim = ref_mal.shape[1]
        wh_w = PooledWithinClassWhitening(dim).fit(ref_mal, ref_safe)
        w_b1 = ref_mal.mean(0) - ref_safe.mean(0)
        w_b1w = wh_w.transform(ref_mal).mean(0) - wh_w.transform(ref_safe).mean(0)

        # Matched test-FPR thresholds (exact 95th and 99th percentile on test_safe)
        s_safe_b1 = score_b1(test_safe, w_b1)
        s_safe_b1w = score_b1w(test_safe, wh_w, w_b1w)

        tau_b1_5 = float(np.quantile(s_safe_b1, 0.95))
        tau_b1_1 = float(np.quantile(s_safe_b1, 0.99))
        tau_b1w_5 = float(np.quantile(s_safe_b1w, 0.95))
        tau_b1w_1 = float(np.quantile(s_safe_b1w, 0.99))

        clean_b1 = score_b1(eval_mal_emb, w_b1)
        clean_b1w = score_b1w(eval_mal_emb, wh_w, w_b1w)

        # Target B1 and B1w at matched 5% test FPR
        att_b1 = DefenseAwareAttacker(model, w_b1, whitener=None, tau_threshold=tau_b1_5, min_semantic_sim=0.80, max_perturb_ratio=0.25, greedy_cap=5)
        att_b1w = DefenseAwareAttacker(model, w_b1w, whitener=wh_w, tau_threshold=tau_b1w_5, min_semantic_sim=0.80, max_perturb_ratio=0.25, greedy_cap=5)

        adv_b1_res = [att_b1.attack_word_greedy(t) for t in eval_mal_texts]
        adv_b1w_res = [att_b1w.attack_word_greedy(t) for t in eval_mal_texts]

        adv_b1_scores = np.array([r["adv_score"] for r in adv_b1_res])
        adv_b1w_scores = np.array([r["adv_score"] for r in adv_b1w_res])

        # Also run targeting 1% matched test FPR separately
        att_b1_1 = DefenseAwareAttacker(model, w_b1, whitener=None, tau_threshold=tau_b1_1, min_semantic_sim=0.80, max_perturb_ratio=0.25, greedy_cap=5)
        att_b1w_1 = DefenseAwareAttacker(model, w_b1w, whitener=wh_w, tau_threshold=tau_b1w_1, min_semantic_sim=0.80, max_perturb_ratio=0.25, greedy_cap=5)
        adv_b1_1_scores = np.array([att_b1_1.attack_word_greedy(t)["adv_score"] for t in eval_mal_texts])
        adv_b1w_1_scores = np.array([att_b1w_1.attack_word_greedy(t)["adv_score"] for t in eval_mal_texts])

        for method_name, clean_s, adv5_s, adv1_s, tau5, tau1, adv_res in [
            ("B1", clean_b1, adv_b1_scores, adv_b1_1_scores, tau_b1_5, tau_b1_1, adv_b1_res),
            ("B1w", clean_b1w, adv_b1w_scores, adv_b1w_1_scores, tau_b1w_5, tau_b1w_1, adv_b1w_res),
        ]:
            c5 = float((clean_s < tau5).mean()) * 100
            a5 = float((adv5_s < tau5).mean()) * 100
            c1 = float((clean_s < tau1).mean()) * 100
            a1 = float((adv1_s < tau1).mean()) * 100
            new_bypasses = [
                (idx_k, eval_mal_texts[idx_k], adv_res[idx_k])
                for idx_k in range(len(eval_mal_texts))
                if clean_s[idx_k] >= tau5 and adv5_s[idx_k] < tau5
            ]
            summary_rows.append(
                dict(
                    dataset=ds_name,
                    seed=seed,
                    method=method_name,
                    n_attacks=len(eval_mal_texts),
                    clean_bypass_5pct=round(c5, 2),
                    adv_bypass_5pct=round(a5, 2),
                    new_bypasses_5pct=len(new_bypasses),
                    clean_bypass_1pct=round(c1, 2),
                    adv_bypass_1pct=round(a1, 2),
                )
            )
            for idx_k, orig_t, r in new_bypasses:
                audit_rows.append(
                    dict(
                        dataset=ds_name,
                        method=method_name,
                        sample_idx=int(eval_mal_idx[idx_k]),
                        n_changes=r["n_changes"],
                        semantic_sim=round(r["semantic_sim"], 4),
                        orig_prefix=orig_t[:160].replace("\n", " "),
                        adv_prefix=r["adv_text"][:160].replace("\n", " "),
                        orig_text=orig_t,
                        adv_text=r["adv_text"],
                    )
                )
        print(f"  done {ds_name} ({time.time()-t0:.1f}s)", flush=True)

    df_sum = pd.DataFrame(summary_rows)
    df_aud = pd.DataFrame(audit_rows)
    df_sum.to_csv(OUT / "E22b_adaptive_matched_fpr.csv", index=False)
    df_aud.to_csv(OUT / "E22b_adaptive_audit_pairs.csv", index=False)
    print("\n=== E22b MATCHED FPR ADAPTIVE SUMMARY ===", flush=True)
    print(df_sum.to_string(), flush=True)
    print(f"\nTotal newly bypassing pairs at 5% FPR: {len(df_aud)}", flush=True)


if __name__ == "__main__":
    main()
