"""
LOOCV combined classifier: σ_c (multiple configs) + σ_dyn for AFL vs SR.

Leave-one-AFL-record-out cross-validation (9 folds, since n_AFL_records = 9).

Pre-registered feature combinations (locked before AUC inspection):
  M1  σ_c(C1 baseline) only                      [reference]
  M2  σ_c(C1) + σ_dyn                            [paper5 + Wurm framework]
  M3  σ_c(C1) + σ_c(C5_morl) + σ_c(C6_cmor2)    [σ_c ensemble]
  M4  σ_c(C1) + σ_c(C5) + σ_c(C6) + σ_dyn       [full Wurm ensemble]
  M5  σ_c(C1) + σ_dyn + pNN50                    [Wurm + classical]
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


def main():
    with open(RES / "hyperopt_sigma_c_segments.json") as f:
        segs = json.load(f)
    print(f"Loaded {len(segs)} segments", flush=True)

    afl = [s for s in segs if s["pathology"] == "AFL"]
    sr = [s for s in segs if s["pathology"] == "SR"]

    afl_records = sorted(set(s["record_id"] for s in afl))
    sr_records = sorted(set(s["record_id"] for s in sr))
    print(f"AFL: {len(afl)} segments from {len(afl_records)} records", flush=True)
    print(f"SR:  {len(sr)} segments from {len(sr_records)} records", flush=True)

    # Build feature matrix for all AFL+SR
    all_segs = afl + sr

    # σ_c flipped sign because lower σ_c → AFL/AF
    feat = {
        "sigma_c_C1":   -np.array([s["sigma_c__C1_H2_baseline"] for s in all_segs], dtype=float),
        "sigma_c_C5":   -np.array([s.get("sigma_c__C5_Morl") for s in all_segs], dtype=float),
        "sigma_c_C6":   -np.array([s.get("sigma_c__C6_Cmor2_wider") for s in all_segs], dtype=float),
        "sigma_dyn":     np.array([s["sigma_dyn"] for s in all_segs], dtype=float),
        "pnn50":         np.array([s["pnn50"] for s in all_segs], dtype=float),
    }
    y = np.array([1 if s["pathology"] == "AFL" else 0 for s in all_segs], dtype=int)
    rec = np.array([s["record_id"] for s in all_segs])

    # Standardize
    feat_std = {k: standardize(v) for k, v in feat.items()}

    # Drop rows with any NaN in features used
    def build_X(keys):
        cols = [feat_std[k] for k in keys]
        X = np.column_stack(cols)
        ok = np.all(np.isfinite(X), axis=1)
        return X[ok], y[ok], rec[ok]

    feature_combinations = [
        ("M1 σ_c(C1) only", ["sigma_c_C1"]),
        ("M2 σ_c(C1) + σ_dyn", ["sigma_c_C1", "sigma_dyn"]),
        ("M3 σ_c-ensemble (C1+C5+C6)", ["sigma_c_C1", "sigma_c_C5", "sigma_c_C6"]),
        ("M4 full Wurm (C1+C5+C6+σ_dyn)",
         ["sigma_c_C1", "sigma_c_C5", "sigma_c_C6", "sigma_dyn"]),
        ("M5 σ_c(C1) + σ_dyn + pNN50",
         ["sigma_c_C1", "sigma_dyn", "pnn50"]),
        ("M6 ALL (C1+C5+C6+σ_dyn+pNN50)",
         ["sigma_c_C1", "sigma_c_C5", "sigma_c_C6", "sigma_dyn", "pnn50"]),
        # Also the classical-only baseline for context
        ("M7 pNN50 only [classical]", ["pnn50"]),
    ]

    print("\n" + "=" * 80, flush=True)
    print("Leave-one-AFL-record-out CV (9 folds)", flush=True)
    print("=" * 80, flush=True)
    print(f"{'Model':40s}  {'AUC':>5s}  {'CI low':>7s}  {'CI hi':>7s}  {'n_pred':>6s}",
          flush=True)
    print("-" * 80, flush=True)

    results = []
    for label, feature_keys in feature_combinations:
        X, ys, rs = build_X(feature_keys)
        # LOOCV: hold out one AFL record at a time
        # For each fold:
        #   train: all SR segments + (afl_records minus held-out) AFL segments
        #   test:  held-out AFL record's segments + ALL SR (for AUC computation)
        # Append predictions to global y_true_all, y_pred_all and compute one
        # global AUC at the end (LOOCV concatenation strategy).
        y_true_all = []
        y_pred_all = []
        afl_predictions = []  # store per-AFL-record AUC contributions
        per_fold_auc = []
        for held_record in afl_records:
            train_mask = (rs != held_record)
            test_mask  = (rs == held_record) | (np.array([r in sr_records for r in rs]))
            # But test_mask shouldn't include training SR. Use a different split:
            # Split SR records into train/test halves randomly per fold for fair AUC
            # Simpler: train on (8 AFL records + 80% SR records), test on (1 AFL record + 20% SR records)
            rng = np.random.default_rng(hash(held_record) % (2**32))
            sr_perm = rng.permutation(sr_records)
            sr_test_recs = set(sr_perm[: max(2, len(sr_perm) // 5)])
            sr_train_recs = set(sr_perm[max(2, len(sr_perm) // 5):])

            train_mask = (
                ((np.isin(rs, list(sr_train_recs))) & (ys == 0)) |
                ((rs != held_record) & (ys == 1))
            )
            test_mask = (
                ((np.isin(rs, list(sr_test_recs))) & (ys == 0)) |
                ((rs == held_record) & (ys == 1))
            )
            X_tr, y_tr = X[train_mask], ys[train_mask]
            X_te, y_te = X[test_mask], ys[test_mask]
            if (y_tr == 0).sum() < 5 or (y_tr == 1).sum() < 2:
                continue
            if (y_te == 0).sum() < 2 or (y_te == 1).sum() < 1:
                continue
            try:
                m = LogisticRegression(max_iter=3000).fit(X_tr, y_tr)
                p = m.predict_proba(X_te)[:, 1]
                fold_auc = roc_auc_score(y_te, p)
                per_fold_auc.append(fold_auc)
                y_true_all.extend(y_te)
                y_pred_all.extend(p)
            except Exception:
                continue
        # Aggregate
        if y_true_all:
            try:
                global_auc = roc_auc_score(y_true_all, y_pred_all)
            except Exception:
                global_auc = float("nan")
            mean_fold = float(np.mean(per_fold_auc)) if per_fold_auc else float("nan")
            sd_fold = float(np.std(per_fold_auc, ddof=1)) if len(per_fold_auc) > 1 else float("nan")
            ci_lo = float(np.percentile(per_fold_auc, 5)) if len(per_fold_auc) >= 5 else float("nan")
            ci_hi = float(np.percentile(per_fold_auc, 95)) if len(per_fold_auc) >= 5 else float("nan")
            print(f"{label:40s}  {global_auc:>5.3f}  {ci_lo:>7.3f}  {ci_hi:>7.3f}  "
                  f"{len(y_true_all):>6d}  (mean fold AUC={mean_fold:.3f}±{sd_fold:.3f}, n_folds={len(per_fold_auc)})",
                  flush=True)
            results.append({
                "model": label, "features": feature_keys,
                "global_auc": global_auc,
                "mean_fold_auc": mean_fold,
                "sd_fold_auc": sd_fold,
                "ci_low": ci_lo, "ci_high": ci_hi,
                "n_folds": len(per_fold_auc),
                "n_test_predictions": len(y_true_all),
                "per_fold_auc": per_fold_auc,
            })

    out = RES / "loocv_combined.json"
    with open(out, "w") as f:
        json.dump({"results": results,
                    "afl_records": afl_records,
                    "n_afl_total": len(afl), "n_sr_total": len(sr)}, f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
