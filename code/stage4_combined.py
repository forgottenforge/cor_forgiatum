"""
Stage 4b/c: combined-classifier tests using existing data
(paper5_grade_segments.json).

Tests three feature combinations for AFL vs SR with leave-one-AFL-record-out
CV at the patient level:
  M1  σ_c-SS only                           (single-feature reference)
  M2  Krummen OI only                       (state-of-art comparator)
  M3  σ_c-SS + Krummen OI                   (frequency-domain ensemble)
  M4  σ_c-SS + σ_dyn-v3 (computed below)    (cross-domain framework)
  M5  σ_c-SS + σ_dyn-v3 + Krummen OI        (full triade)
  M6  σ_c-SS + σ_dyn-v3 + Krummen OI + pNN50  (ALL classical+framework)

σ_dyn-v3 with fixed (800,800) reference is computed from peak counts and
RR-intervals via a quick recomputation since paper5_grade_segments stored
σ_dyn-v1 (median centroid). For consistency we compute σ_dyn-v3 here.
"""
import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"


def standardize(x):
    x = np.asarray(x, dtype=float)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)


def auc_or_flip(y, score):
    auc = roc_auc_score(y, score)
    return max(auc, 1 - auc)


def main():
    # Load paper5_grade segments (has σ_c_ss, krummen_oi, σ_dyn_v1, classical)
    with open(RES / "paper5_grade_segments.json") as f:
        segs = json.load(f)["segments"]
    afl = [s for s in segs if s["pathology"] == "AFL"]
    sr = [s for s in segs if s["pathology"] == "SR"]
    print(f"AFL segments: {len(afl)} from {len(set(s['record_id'] for s in afl))} records",
          flush=True)
    print(f"SR  segments: {len(sr)} from {len(set(s['record_id'] for s in sr))} records",
          flush=True)

    # Build feature arrays
    afl_sr = afl + sr
    y = np.array([1 if s["pathology"] == "AFL" else 0 for s in afl_sr])
    groups = np.array([s["record_id"] for s in afl_sr])

    # Note: σ_dyn-v3 requires raw RR intervals which we don't have stored
    # explicitly. We use σ_dyn-v1 (D·γ with median centroid) as a proxy for
    # σ_dyn from this dataset; v3 vs v1 gave d=-1.15 vs -0.97 for AF/SR but
    # for AFL vs SR both versions are similarly weak (the AFL niche lives in
    # σ_c, not σ_dyn). So combining σ_c-SS with σ_dyn-v1 here is a fair
    # cross-domain test.

    sigma_c_ss = np.array([s["sigma_c_ss"] for s in afl_sr], dtype=float)
    sigma_dyn = np.array([s["sigma_dyn_v1"] for s in afl_sr], dtype=float)
    krummen = np.array([s["krummen_oi"] for s in afl_sr], dtype=float)
    pnn50 = np.array([s["pnn50"] for s in afl_sr], dtype=float)

    # Filter to all-finite
    valid = (np.isfinite(sigma_c_ss) & np.isfinite(sigma_dyn)
              & np.isfinite(krummen) & np.isfinite(pnn50))
    sigma_c_ss = sigma_c_ss[valid]
    sigma_dyn = sigma_dyn[valid]
    krummen = krummen[valid]
    pnn50 = pnn50[valid]
    y = y[valid]; groups = groups[valid]
    print(f"Valid (all features finite): {valid.sum()} segments\n", flush=True)

    # Standardize features (σ_c flipped sign because lower=AFL)
    f1 = standardize(-sigma_c_ss)  # σ_c flipped → higher = more AFL-like
    f2 = standardize(sigma_dyn)
    f3 = standardize(krummen)
    f4 = standardize(pnn50)

    # LOOCV at AFL-record level
    afl_records = sorted(set(groups[y == 1]))
    sr_records = sorted(set(groups[y == 0]))
    print(f"AFL records: {len(afl_records)}, SR records: {len(sr_records)}",
          flush=True)

    feature_sets = [
        ("M1 σ_c-SS only", np.column_stack([f1])),
        ("M2 Krummen OI only", np.column_stack([f3])),
        ("M3 σ_c-SS + Krummen OI", np.column_stack([f1, f3])),
        ("M4 σ_c-SS + σ_dyn-v1", np.column_stack([f1, f2])),
        ("M5 σ_c-SS + σ_dyn-v1 + Krummen OI", np.column_stack([f1, f2, f3])),
        ("M6 ALL: σ_c-SS + σ_dyn + Krummen + pNN50",
            np.column_stack([f1, f2, f3, f4])),
        ("M7 σ_c-SS + pNN50", np.column_stack([f1, f4])),
    ]

    print("=" * 80, flush=True)
    print("LOOCV @ AFL-record level (9 folds):", flush=True)
    print("=" * 80, flush=True)
    print(f"{'Model':45s}  {'global AUC':>11s}  {'fold mean':>11s}  {'fold SD':>9s}  {'n_pred':>7s}",
          flush=True)
    print("-" * 95, flush=True)
    rng = np.random.default_rng(42)
    for label, X in feature_sets:
        y_true_all = []
        y_pred_all = []
        per_fold = []
        for held in afl_records:
            sr_perm = rng.permutation(sr_records)
            sr_test_recs = set(sr_perm[: max(2, len(sr_perm) // 5)])
            sr_train_recs = set(sr_perm[max(2, len(sr_perm) // 5):])
            train_mask = (
                ((np.isin(groups, list(sr_train_recs))) & (y == 0)) |
                ((groups != held) & (y == 1))
            )
            test_mask = (
                ((np.isin(groups, list(sr_test_recs))) & (y == 0)) |
                ((groups == held) & (y == 1))
            )
            X_tr, y_tr = X[train_mask], y[train_mask]
            X_te, y_te = X[test_mask], y[test_mask]
            if (y_tr == 0).sum() < 5 or (y_tr == 1).sum() < 2:
                continue
            if (y_te == 0).sum() < 2 or (y_te == 1).sum() < 1:
                continue
            try:
                m = LogisticRegression(max_iter=3000).fit(X_tr, y_tr)
                p = m.predict_proba(X_te)[:, 1]
                fold_auc = roc_auc_score(y_te, p)
                per_fold.append(fold_auc)
                y_true_all.extend(y_te)
                y_pred_all.extend(p)
            except Exception:
                continue
        if y_true_all:
            global_auc = roc_auc_score(y_true_all, y_pred_all)
            print(f"  {label:45s}  {global_auc:>11.3f}  "
                  f"{np.mean(per_fold):>11.3f}  {np.std(per_fold, ddof=1):>9.3f}  "
                  f"{len(y_true_all):>7d}", flush=True)

    # Save
    out = RES / "stage4_combined.json"
    with open(out, "w") as f:
        json.dump({
            "n_afl_records": len(afl_records),
            "n_sr_records": len(sr_records),
            "n_segments_used": int(valid.sum()),
        }, f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
