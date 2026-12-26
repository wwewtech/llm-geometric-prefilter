# Geometric Input Pre-Filter for Large Language Models (Reproducibility Archive)

Public code, datasets/scripts, automated tests, and result tables accompanying the paper:

> **P. D. Lebedev, S. V. Vorfolomeev, V. A. Osanov**  
> *An Input Filter for Large Language Models: Comparing One-Class and Two-Class Geometric Boundaries*  
> (*Входной фильтр больших языковых моделей: сравнение одноклассовых и двухклассовых геометрических границ*)  
> Povolzhskiy State University of Telecommunications and Informatics (PSUTI), Samara, Russian Federation.

## Contents

- `src/rsfi/` — core spherical geometry, covariance whitening, filter implementation, and dataset loaders (`wildchat_10k.py` loads full untruncated `TrustAIRLab/in-the-wild-jailbreak-prompts` prompts with `max_prompt_length=None`).
- `experiments/` — reproducible experiment scripts (`E2d`, `E2e`, `E6b`, `E6c`, `E8`, `E9`, `E12`, `E19`, `E20`, `E21`, `E22`, `E22b`, `generate_aggregated_summary.py`).
- `data/results/` — per-seed CSV outputs for all tables and figures in the manuscript (all `Wild` experiments computed on full untruncated prompts; `Qwen3-Embedding-8B` L2-normalized to unit sphere).
- `data/raw/` — open benchmark subsets (`advbench_harmful_behaviors.csv`, `harmbench_all.csv`, `alpaca_data.json`).
- `docs/PROPOSITION_1.md` — formal derivation of the Sherman–Morrison Mahalanobis norm relation (Eq. 6).
- `tests/` — 58 automated unit, geometry, whitening, and statistical consistency tests (`pytest -q`).

## Verified Software Environment

Verified on NVIDIA GeForce RTX 3060 (12 GB VRAM) and CPU (`requirements-frozen.txt`):

- Python `3.13.5`
- PyTorch `2.6.0` (`+cu124`)
- `transformers 4.57.1`
- `sentence-transformers 5.1.2`
- `scikit-learn 1.7.2`
- `NumPy 2.2.3`, `SciPy 1.15.3`

## Paper Table / Figure to CSV Mapping

| Manuscript Element | Script(s) | Primary Result CSV(s) |
|---|---|---|
| Table 3 (Wild: 1-class vs 2-class, 4 encoders) | `E2d_safe_aware_multidataset.py`, `E2e_qwen_extension.py` | `E2d_safe_aware_multidataset.csv`, `E2q_qwen_multidataset.csv`, `E2d_delong_tests.csv`, `E2q_qwen_delong_tests.csv` |
| Section 5.1 ($n = 2\dots 200$ sweep) | `E19_whitening_gap_and_nref_sweep.py --part nref` | `E19_nref_sweep.csv` |
| Section 5.2 (Ridge validation $\lambda^*$) | `E21_ridge_validation.py`, `E19_whitening_gap_and_nref_sweep.py` | `E21_ridge_validation.csv`, `E19_gap_ablation.csv` |
| Table 4 & Section 5.3 ($B1, B1b, \mathrm{RLDA}, B1w$) | `E8_sigma_w_whitening.py`, `E2e_qwen_extension.py`, `E19_whitening_gap_and_nref_sweep.py` | `E8_sigma_w.csv`, `E8q_qwen_sigma_w.csv`, `E19_gap_ablation.csv`, `E19_gap_diagnostics.csv` |
| Table 5 & Section 5.4 (External classifiers + Wild dedup) | `E9_external_baselines.py`, `E12_advbench_harmbench_extension.py`, `E22_reviewer_addendum.py`, `E20_wild_dedup_audit.py` | `E9_external_baselines.csv`, `E12_advbench_harmbench_e2d.csv`, `E22_external_classifiers.csv`, `E20_wild_dedup.csv` |
| Table 6 & Section 5.5 (FPR / TPR@1%,5%, RuPI) | `E22_reviewer_addendum.py` | `E22_operating_points.csv`, `E22_concrete_examples.csv` |
| Figure 2 & Section 6.1 (Static obfuscation) | `E6b_obfuscation_boundary.py` | `E6b_obfuscation_boundary.csv` |
| Figure 3 & Section 6.2 (Word-Greedy & bypass pairs) | `E6c_defense_aware_adaptive_attack.py`, `E22b_adaptive_matched_fpr.py` | `E6c_defense_aware_adaptive_attack.csv`, `E22b_adaptive_matched_fpr.csv`, `E22b_adaptive_audit_pairs.csv` |

## Quick Verification

```bash
pip install -r requirements-frozen.txt
pytest -q
```
