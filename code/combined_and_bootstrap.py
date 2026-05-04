"""
F1 + F2: combined-classifier and bootstrap-CI analysis.

F1: Multi-feature logistic-regression classifiers, patient-grouped 5-fold CV.
    Tests:
      - "Wurm-only" framework: σ_c + σ_dyn  (vs pNN50 alone)
      - σ_c augments pNN50 (orthogonal info)
      - σ_dyn augments pNN50 (correlated info, marginal benefit?)
      - Full framework: σ_c + σ_dyn + pNN50

F2: Patient-level bootstrap (1000 reps) for univariate AUC 95% CIs.
    Tests whether σ_dyn vs pNN50 are statistically distinguishable, and
    where σ_c, σ_dyn, RMSSD, pNN50, RR-Entropy stand with proper CIs.

Reads contraction_dyn_results.json (computed by contraction_dyn.py).
"""
import json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"


def standardize(x):
    x = np.asarray(x, dtype=float)
    sd = np.nanstd(x)
    return (x - np.nanmean(x)) / (sd + 1e-12)


def patient_grouped_cv_auc(X, y, groups, n_splits=5, seed=42):
    """Stratified group K-fold AUC."""
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y, groups=groups):
        m = LogisticRegression(max_iter=3000, solver='lbfgs').fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return np.array(aucs)


def patient_bootstrap_auc(score, y, groups, n_boot=1000, seed=42):
    """Bootstrap at patient level (resample groups with replacement)."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    aucs = []
    for _ in range(n_boot):
        boot = rng.choice(unique_groups, size=n_groups, replace=True)
        idx_list = []
        for g in boot:
            idx_list.append(np.where(groups == g)[0])
        idx = np.concatenate(idx_list)
        ys = y[idx]
        ss = score[idx]
        if (ys == 0).sum() < 2 or (ys == 1).sum() < 2:
            continue
        try:
            auc = roc_auc_score(ys, ss)
            aucs.append(max(auc, 1 - auc))
        except Exception:
            continue
    return np.array(aucs)


def patient_bootstrap_combined_auc(X, y, groups, n_boot=1000, seed=42):
    """Bootstrap CI for combined classifier (5-fold patient-grouped CV)."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    aucs = []
    for b in range(n_boot):
        boot = rng.choice(unique_groups, size=n_groups, replace=True)
        idx_list = []
        new_groups = []
        for new_id, g in enumerate(boot):
            mask = groups == g
            idx_list.append(np.where(mask)[0])
            new_groups.extend([new_id] * mask.sum())
        idx = np.concatenate(idx_list)
        Xs = X[idx]
        ys = y[idx]
        gs = np.array(new_groups)
        if (ys == 0).sum() < 5 or (ys == 1).sum() < 5:
            continue
        # Skip if too few unique groups for CV
        unique_new = np.unique(gs)
        if len(unique_new) < 5:
            continue
        try:
            cv = patient_grouped_cv_auc(Xs, ys, gs, n_splits=min(5, len(unique_new)),
                                          seed=b)
            aucs.append(cv.mean())
        except Exception:
            continue
    return np.array(aucs)


def main():
    with open(RES / "contraction_dyn_results.json") as f:
        data = json.load(f)
    segments = data["segments"]
    print(f"Total segments: {len(segments)}", flush=True)
    print(f"AF: {sum(1 for s in segments if s['state']=='AF')}, "
          f"SR: {sum(1 for s in segments if s['state']=='SR')}", flush=True)

    y = np.array([1 if s["state"] == "AF" else 0 for s in segments], dtype=int)
    groups = np.array([s["record_id"] for s in segments])

    sigma_c = np.array([s["sigma_c"] for s in segments], dtype=float)
    sigma_dyn = np.array([s["sigma_dyn"] for s in segments], dtype=float)
    D = np.array([s["D"] for s in segments], dtype=float)
    pnn50 = np.array([s["pnn50"] for s in segments], dtype=float)
    rmssd = np.array([s["rmssd"] for s in segments], dtype=float)
    rr_entropy = np.array([s["rr_entropy"] for s in segments], dtype=float)
    lag1_ac = np.array([s["lag1_ac"] for s in segments], dtype=float)

    valid = (np.isfinite(sigma_c) & np.isfinite(sigma_dyn) & np.isfinite(pnn50) &
             np.isfinite(rmssd) & np.isfinite(rr_entropy) & np.isfinite(lag1_ac))
    print(f"Valid (all finite): {valid.sum()}", flush=True)
    sigma_c, sigma_dyn, D, pnn50, rmssd, rr_entropy, lag1_ac = [
        a[valid] for a in (sigma_c, sigma_dyn, D, pnn50, rmssd, rr_entropy, lag1_ac)]
    y, groups = y[valid], groups[valid]

    # ---- F2: univariate bootstrap CIs ------------------------------------
    print("\n" + "=" * 70, flush=True)
    print("F2: Patient-level bootstrap 95% CI (1000 reps)", flush=True)
    print("=" * 70, flush=True)

    univariate = [
        ("σ_c (sign-flipped)", -sigma_c),
        ("σ_dyn", sigma_dyn),
        ("D (productive moves)", -D),
        ("|lag1_ac|", -lag1_ac),
        ("RMSSD", rmssd),
        ("pNN50", pnn50),
        ("RR-Entropy", rr_entropy),
    ]
    boot_results = {}
    for label, score in univariate:
        aucs = patient_bootstrap_auc(score, y, groups, n_boot=1000, seed=42)
        if len(aucs) == 0:
            print(f"  {label:24s}: bootstrap failed", flush=True)
            continue
        mean = float(aucs.mean())
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        print(f"  {label:24s}  AUC = {mean:.3f}  95% CI [{lo:.3f}, {hi:.3f}]",
              flush=True)
        boot_results[label] = {"mean": mean, "ci_lo": float(lo),
                                "ci_hi": float(hi), "n_boot": int(len(aucs))}

    # ---- F1: multivariate combined-classifier ----------------------------
    print("\n" + "=" * 70, flush=True)
    print("F1: Combined-classifier patient-grouped 5-fold CV (mean ± SD)", flush=True)
    print("=" * 70, flush=True)

    feature_sets = [
        ("σ_c only",               np.column_stack([standardize(-sigma_c)])),
        ("σ_dyn only",             np.column_stack([standardize(sigma_dyn)])),
        ("pNN50 only",             np.column_stack([standardize(pnn50)])),
        ("RR-Entropy only",        np.column_stack([standardize(rr_entropy)])),
        ("[Wurm only] σ_c + σ_dyn",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn)])),
        ("σ_c + pNN50",
            np.column_stack([standardize(-sigma_c), standardize(pnn50)])),
        ("σ_dyn + pNN50",
            np.column_stack([standardize(sigma_dyn), standardize(pnn50)])),
        ("σ_c + σ_dyn + pNN50",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn),
                              standardize(pnn50)])),
        ("σ_c + σ_dyn + pNN50 + RR-Entropy",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn),
                              standardize(pnn50), standardize(rr_entropy)])),
    ]

    cv_results = {}
    for label, X in feature_sets:
        try:
            aucs = patient_grouped_cv_auc(X, y, groups, n_splits=5, seed=42)
            mean, sd = float(aucs.mean()), float(aucs.std(ddof=1))
            print(f"  {label:38s}  CV-AUC = {mean:.3f} ± {sd:.3f}  "
                  f"(folds: {[f'{a:.3f}' for a in aucs]})", flush=True)
            cv_results[label] = {"cv_mean": mean, "cv_sd": sd,
                                  "folds": [float(a) for a in aucs]}
        except Exception as e:
            print(f"  {label}: failed — {e}", flush=True)

    # Bootstrap CI for the most interesting combined classifier
    print("\n" + "=" * 70, flush=True)
    print("F1+F2: Bootstrap CIs for top combined classifiers (300 reps)", flush=True)
    print("=" * 70, flush=True)
    for label, X in [
        ("[Wurm only] σ_c + σ_dyn",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn)])),
        ("σ_c + σ_dyn + pNN50",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn),
                              standardize(pnn50)])),
        ("pNN50 only",  # for direct comparison
            np.column_stack([standardize(pnn50)])),
    ]:
        boot = patient_bootstrap_combined_auc(X, y, groups, n_boot=300, seed=42)
        if len(boot) == 0:
            print(f"  {label}: bootstrap failed", flush=True)
            continue
        m = float(boot.mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {label:38s}  AUC = {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
              f"(n_boot={len(boot)})", flush=True)
        cv_results[label + " (bootstrap)"] = {"mean": m, "ci_lo": float(lo),
                                                "ci_hi": float(hi),
                                                "n_boot": int(len(boot))}

    # Save
    out = RES / "combined_bootstrap_results.json"
    with open(out, "w") as f:
        json.dump({"univariate_bootstrap": boot_results,
                    "combined_cv": cv_results,
                    "n_segments": int(len(y)),
                    "n_patients": int(len(np.unique(groups)))}, f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
