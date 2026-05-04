"""
Final comparison: σ_c (3 variants) vs σ_dyn (2 variants) vs Krummen OI vs
classical RR-irregularity (pNN50, RMSSD, RR-Entropy) on AFL vs SR.

Reports for each metric:
  - Segment-pool AUC with patient-grouped bootstrap 95% CI (1000 reps)
  - LOOCV AUC at AFL-record level (9 folds)
  - MWU p-value (acknowledging effective sample size at patient level)

Plus: per-pathology distributions for the headline metrics, including
the new Krummen OI which represents the proper paper5-grade comparator.
"""
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"


def load():
    with open(RES / "paper5_grade_segments.json") as f:
        return json.load(f)["segments"]


def auc_or_flip(y, score):
    auc = roc_auc_score(y, score)
    return max(auc, 1 - auc)


def patient_bootstrap(y, score, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    aucs = []
    for _ in range(n_boot):
        boot = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in boot])
        ys = y[idx]; ss = score[idx]
        if (ys == 0).sum() < 2 or (ys == 1).sum() < 2:
            continue
        try:
            aucs.append(auc_or_flip(ys, ss))
        except Exception:
            continue
    return np.array(aucs)


def loocv_auc(values, y, groups):
    """Leave-one-positive-record-out AUC. Compute per-fold AUC on held-out
    positive group + held-out fraction of negative groups, then return mean."""
    pos_groups = np.unique(groups[y == 1])
    neg_groups = np.unique(groups[y == 0])
    fold_aucs = []
    fold_predictions = []
    fold_truths = []
    rng = np.random.default_rng(42)
    for held in pos_groups:
        # Test set: held-out positive record + a fraction of negative records
        sr_perm = rng.permutation(neg_groups)
        sr_test = set(sr_perm[: max(2, len(sr_perm) // 5)])
        test_mask = ((groups == held) & (y == 1)) | (
            np.isin(groups, list(sr_test)) & (y == 0))
        if test_mask.sum() < 5:
            continue
        y_te = y[test_mask]
        v_te = values[test_mask]
        if (y_te == 0).sum() < 2 or (y_te == 1).sum() < 1:
            continue
        try:
            fold_auc = auc_or_flip(y_te, v_te)
            fold_aucs.append(fold_auc)
            fold_predictions.extend(v_te)
            fold_truths.extend(y_te)
        except Exception:
            continue
    if not fold_aucs:
        return None
    fold_aucs = np.array(fold_aucs)
    return {
        "mean": float(fold_aucs.mean()),
        "sd": float(fold_aucs.std(ddof=1)) if len(fold_aucs) > 1 else float("nan"),
        "global": float(auc_or_flip(np.array(fold_truths), np.array(fold_predictions))),
        "n_folds": int(len(fold_aucs)),
    }


def main():
    segs = load()
    print(f"Loaded {len(segs)} segments", flush=True)
    afl = [s for s in segs if s.get("pathology") == "AFL"]
    sr = [s for s in segs if s.get("pathology") == "SR"]
    print(f"AFL: {len(afl)} segments from "
          f"{len(set(s['record_id'] for s in afl))} records", flush=True)
    print(f"SR:  {len(sr)} segments from "
          f"{len(set(s['record_id'] for s in sr))} records", flush=True)

    # ------------------------------------------------------------------
    # Per-pathology summary
    # ------------------------------------------------------------------
    paths = {}
    for s in segs:
        paths.setdefault(s.get("pathology"), []).append(s)

    print("\n" + "=" * 110, flush=True)
    print(f"{'Pathology':10s}  {'n':>4s}  "
          f"{'σ_c_med (s)':>12s}  {'σ_c_ss (s)':>12s}  {'σ_c_ss_F (s)':>14s}  "
          f"{'σ_dyn_v1':>10s}  {'σ_dyn_v2':>10s}  "
          f"{'Krummen_OI':>12s}  {'peak_f (Hz)':>12s}", flush=True)
    print("=" * 110, flush=True)
    for p, lst in sorted(paths.items()):
        def col(k):
            v = np.array([s.get(k) for s in lst
                          if s.get(k) is not None
                          and np.isfinite(s.get(k))], dtype=float)
            return f"{v.mean():.3f}±{v.std(ddof=1):.3f}" if len(v) > 1 else "NA"
        print(f"  {p:10s}  {len(lst):>4d}  "
              f"{col('sigma_c_med'):>12s}  {col('sigma_c_ss'):>12s}  "
              f"{col('sigma_c_ss_fwave'):>14s}  "
              f"{col('sigma_dyn_v1'):>10s}  {col('sigma_dyn_v2'):>10s}  "
              f"{col('krummen_oi'):>12s}  {col('peak_freq'):>12s}", flush=True)

    # ------------------------------------------------------------------
    # AFL vs SR: head-to-head
    # ------------------------------------------------------------------
    afl_sr = afl + sr
    y = np.array([1 if s["pathology"] == "AFL" else 0 for s in afl_sr])
    groups = np.array([s["record_id"] for s in afl_sr])

    methods = [
        # (label, key, sign)  — sign: +1 means metric high → AFL, -1 means low → AFL
        ("σ_c (raw signal)",            "sigma_c_raw",       -1),
        ("σ_c (median cancel)",         "sigma_c_med",       -1),
        ("σ_c (Stridh-Sörnmo cancel)",  "sigma_c_ss",        -1),
        ("σ_c (SS + F-wave focus)",     "sigma_c_ss_fwave",  -1),
        ("σ_dyn-v1 (D·γ paper5 transfer)", "sigma_dyn_v1",   -1),
        ("σ_dyn-v2 (log-step variance)", "sigma_dyn_v2",     +1),
        ("Krummen OI (state-of-art)",   "krummen_oi",        +1),
        ("F-wave peak freq",            "peak_freq",         +1),
        ("Spectral concentration",      "concentration",     +1),
        ("pNN50 (RR-irreg classic)",    "pnn50",             +1),
        ("RMSSD",                       "rmssd",             +1),
        ("RR-Entropy",                  "rr_entropy",        +1),
    ]

    print("\n" + "=" * 100, flush=True)
    print("AFL vs SR head-to-head (segment-pool AUC + bootstrap CI + LOOCV)",
          flush=True)
    print("=" * 100, flush=True)
    print(f"{'Method':38s}  {'pool AUC':>10s}  {'95% CI':>16s}  "
          f"{'LOOCV AUC':>10s} {'MWU p':>10s}", flush=True)
    print("-" * 100, flush=True)
    results = []
    for label, key, sign in methods:
        v = np.array([s.get(key) for s in afl_sr], dtype=float)
        valid = np.isfinite(v) & np.isfinite(y)
        if valid.sum() < 20:
            print(f"  {label:38s}  insufficient data", flush=True)
            continue
        v = v[valid]; ys = y[valid]; gs = groups[valid]
        try:
            score = sign * v
            pool_auc = auc_or_flip(ys, score)
            boot = patient_bootstrap(ys, score, gs, n_boot=1000, seed=42)
            lo, hi = (np.percentile(boot, [2.5, 97.5])
                      if len(boot) > 50 else (float("nan"), float("nan")))
            ci_str = f"[{lo:.3f}, {hi:.3f}]"
            loocv = loocv_auc(score, ys, gs)
            loocv_str = (f"{loocv['global']:.3f}"
                          if loocv else "—")
            try:
                u, p = mannwhitneyu(v[ys == 1], v[ys == 0],
                                      alternative="two-sided")
                p_str = f"{p:.2e}"
            except Exception:
                p_str = "—"
        except Exception as e:
            print(f"  {label}: {e}", flush=True); continue
        print(f"  {label:38s}  {pool_auc:>10.3f}  {ci_str:>16s}  "
              f"{loocv_str:>10s}  {p_str:>10s}", flush=True)
        results.append({
            "method": label, "key": key, "sign": sign,
            "pool_auc": pool_auc, "ci_lo": float(lo) if np.isfinite(lo) else None,
            "ci_hi": float(hi) if np.isfinite(hi) else None,
            "loocv_global": loocv["global"] if loocv else None,
            "loocv_mean": loocv["mean"] if loocv else None,
            "loocv_sd": loocv["sd"] if loocv else None,
            "loocv_n_folds": loocv["n_folds"] if loocv else 0,
            "mwu_p": p if 'p' in dir() else None,
            "n_used": int(valid.sum()),
        })

    # ------------------------------------------------------------------
    # AF vs SR — same pipeline, sanity-check that classical methods
    # win there as expected
    # ------------------------------------------------------------------
    afibs = [s for s in segs if s.get("pathology") == "AF"]
    afsr = afibs + sr
    y2 = np.array([1 if s["pathology"] == "AF" else 0 for s in afsr])
    g2 = np.array([s["record_id"] for s in afsr])
    print("\n" + "=" * 100, flush=True)
    print(f"AF (n={len(afibs)}) vs SR (n={len(sr)}) — sanity check",
          flush=True)
    print("=" * 100, flush=True)
    print(f"{'Method':38s}  {'pool AUC':>10s}  {'95% CI':>16s}  "
          f"{'MWU p':>10s}", flush=True)
    print("-" * 80, flush=True)
    for label, key, sign in methods:
        v = np.array([s.get(key) for s in afsr], dtype=float)
        valid = np.isfinite(v) & np.isfinite(y2)
        if valid.sum() < 20:
            continue
        v = v[valid]; ys = y2[valid]; gs = g2[valid]
        try:
            score = sign * v
            pool_auc = auc_or_flip(ys, score)
            boot = patient_bootstrap(ys, score, gs, n_boot=500, seed=42)
            if len(boot) > 50:
                lo, hi = np.percentile(boot, [2.5, 97.5])
                ci_str = f"[{lo:.3f}, {hi:.3f}]"
            else:
                ci_str = "—"
            try:
                u, p = mannwhitneyu(v[ys == 1], v[ys == 0],
                                      alternative="two-sided")
                p_str = f"{p:.2e}"
            except Exception:
                p_str = "—"
            print(f"  {label:38s}  {pool_auc:>10.3f}  {ci_str:>16s}  "
                  f"{p_str:>10s}", flush=True)
        except Exception:
            continue

    # Save
    out = RES / "final_comparison.json"
    with open(out, "w") as f:
        json.dump({"results_AFL_vs_SR": results,
                    "n_afl_segments": len(afl),
                    "n_sr_segments": len(sr),
                    "n_afl_records": len(set(s['record_id'] for s in afl)),
                    "n_sr_records": len(set(s['record_id'] for s in sr))},
                  f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
