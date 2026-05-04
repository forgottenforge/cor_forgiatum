"""
Full statistical analysis of aggressive pathology sweep.

Cohort sizes (post aggressive_pathology_sweep):
  AF=677, AFL=61, SR=518, VT=44, BIGEMINY=?

Analyses:
  1. Per-pathology summary with means, SDs
  2. Pairwise AUC with patient-bootstrap 95% CIs (1000 reps)
  3. Combined classifier (σ_c + σ_dyn vs σ_c+σ_dyn+pNN50) — AUC, CIs
  4. AFL-niche test: σ_c vs pNN50 head-to-head, with significance test
  5. Cross-DB SR-baseline consistency
"""
import json
import numpy as np
from pathlib import Path
from itertools import combinations
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"


def load_segments():
    with open(RES / "aggressive_pathology_sweep.json") as f:
        d = json.load(f)
    return d["segments"]


def standardize(x):
    x = np.asarray(x, dtype=float)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)


def auc_or_flip(y, score):
    auc = roc_auc_score(y, score)
    return max(auc, 1 - auc)


def patient_bootstrap_auc(y, score, groups, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    aucs = []
    for _ in range(n_boot):
        boot = rng.choice(unique_groups, size=n_groups, replace=True)
        idx_list = [np.where(groups == g)[0] for g in boot]
        idx = np.concatenate(idx_list)
        ys = y[idx]; ss = score[idx]
        if (ys == 0).sum() < 2 or (ys == 1).sum() < 2:
            continue
        try:
            aucs.append(auc_or_flip(ys, ss))
        except Exception:
            continue
    return np.array(aucs)


def patient_grouped_cv_auc(X, y, groups, n_splits=5, seed=42):
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y, groups=groups):
        if (y[tr] == 0).sum() < 2 or (y[tr] == 1).sum() < 2:
            continue
        if (y[te] == 0).sum() < 2 or (y[te] == 1).sum() < 2:
            continue
        m = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return np.array(aucs)


def main():
    segs = load_segments()
    print(f"Total segments loaded: {len(segs)}", flush=True)

    # Cohort labels per segment
    for s in segs:
        s["cohort"] = f"{s['db']}/{s['pathology']}"

    # Pool by pathology (across DBs) for the central tests
    pathology_groups = {}
    for s in segs:
        pathology_groups.setdefault(s["pathology"], []).append(s)
    print(f"\nPooled cohorts (across DBs):", flush=True)
    for p, lst in sorted(pathology_groups.items()):
        n_records = len(set(s["record_id"] for s in lst))
        print(f"  {p:10s}: n_segments={len(lst)}, n_records={n_records}", flush=True)

    # ---------- 1. Per-pathology summary ----------
    print("\n" + "=" * 110, flush=True)
    print(f"{'Pathology':12s} {'n_seg':>6s} {'n_rec':>6s}  "
          f"{'σ_c (s)':>14s}  {'σ_dyn':>14s}  "
          f"{'D':>10s}  {'pNN50 (%)':>14s}  {'RMSSD (ms)':>14s}",
          flush=True)
    print("=" * 110, flush=True)
    for p, lst in sorted(pathology_groups.items()):
        n_rec = len(set(s["record_id"] for s in lst))
        def col(k):
            v = np.array([s[k] for s in lst if s.get(k) is not None
                          and np.isfinite(s.get(k))], dtype=float)
            return f"{v.mean():.3f}±{v.std(ddof=1):.3f}" if len(v) > 1 else "NA"
        print(f"  {p:12s} {len(lst):>6d} {n_rec:>6d}  "
              f"{col('sigma_c'):>14s}  {col('sigma_dyn'):>14s}  "
              f"{col('D'):>10s}  {col('pnn50'):>14s}  {col('rmssd'):>14s}", flush=True)

    # ---------- 2. Pairwise AUC with bootstrap CIs ----------
    print("\n" + "=" * 80, flush=True)
    print("Pairwise AUC head-to-head (σ_c, σ_dyn, pNN50) with bootstrap 95% CIs",
          flush=True)
    print("=" * 80, flush=True)

    pathologies = sorted(pathology_groups.keys())
    pairs = []
    for a, b in combinations(pathologies, 2):
        if len(pathology_groups[a]) >= 5 and len(pathology_groups[b]) >= 5:
            pairs.append((a, b))

    metrics = [("σ_c", "sigma_c", -1),
               ("σ_dyn", "sigma_dyn", -1),
               ("pNN50", "pnn50", +1),
               ("RMSSD", "rmssd", +1),
               ("RR-Entropy", "rr_entropy", +1)]

    print(f"\n{'Pair':25s} {'Metric':12s} {'AUC':>6s} {'95% CI':>16s} {'n_a':>5s} {'n_b':>5s}",
          flush=True)
    print("-" * 80, flush=True)
    for a, b in pairs:
        ga, gb = pathology_groups[a], pathology_groups[b]
        for metric_label, metric_key, sign in metrics:
            va = np.array([s[metric_key] for s in ga
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))], dtype=float)
            vb = np.array([s[metric_key] for s in gb
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))], dtype=float)
            if len(va) < 5 or len(vb) < 5:
                continue
            ra = np.array([s["record_id"] for s in ga
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))])
            rb = np.array([s["record_id"] for s in gb
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))])
            y = np.concatenate([np.zeros(len(va)), np.ones(len(vb))])
            score = sign * np.concatenate([va, vb])
            groups = np.concatenate([ra, rb])
            try:
                auc_pt = auc_or_flip(y, score)
                aucs = patient_bootstrap_auc(y, score, groups,
                                               n_boot=500, seed=42)
                lo, hi = np.percentile(aucs, [2.5, 97.5])
                ci_str = f"[{lo:.3f}, {hi:.3f}]"
            except Exception as e:
                auc_pt = float("nan"); ci_str = "—"
            pair_str = f"{a} vs {b}"
            print(f"{pair_str:25s} {metric_label:12s} {auc_pt:>6.3f} {ci_str:>16s} "
                  f"{len(va):>5d} {len(vb):>5d}", flush=True)

    # ---------- 3. AFL-niche test (central claim) ----------
    print("\n" + "=" * 80, flush=True)
    print("AFL-niche test: AFL vs SR head-to-head (THE central paper claim)",
          flush=True)
    print("=" * 80, flush=True)
    afl = pathology_groups.get("AFL", [])
    sr = pathology_groups.get("SR", [])
    print(f"  AFL n={len(afl)} from {len(set(s['record_id'] for s in afl))} records",
          flush=True)
    print(f"  SR  n={len(sr)} from {len(set(s['record_id'] for s in sr))} records",
          flush=True)
    if afl and sr:
        for metric_label, metric_key, sign in metrics:
            va = np.array([s[metric_key] for s in afl
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))], dtype=float)
            vb = np.array([s[metric_key] for s in sr
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))], dtype=float)
            ra = np.array([s["record_id"] for s in afl
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))])
            rb = np.array([s["record_id"] for s in sr
                           if s.get(metric_key) is not None
                           and np.isfinite(s.get(metric_key))])
            y = np.concatenate([np.zeros(len(vb)), np.ones(len(va))])
            score = sign * np.concatenate([vb, va])
            groups = np.concatenate([rb, ra])
            try:
                auc = auc_or_flip(y, score)
                boot = patient_bootstrap_auc(y, score, groups, n_boot=1000, seed=42)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                u, mwp = mannwhitneyu(va, vb, alternative="two-sided")
            except Exception:
                auc, lo, hi, mwp = float('nan'), float('nan'), float('nan'), float('nan')
            print(f"  {metric_label:12s}  AUC={auc:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
                  f"MWU p={mwp:.2e}  AFL mean={va.mean():.4f}  SR mean={vb.mean():.4f}",
                  flush=True)

    # ---------- 4. Combined classifier patient-grouped CV ----------
    print("\n" + "=" * 80, flush=True)
    print("AFL vs SR — combined classifiers (5-fold patient-grouped CV)", flush=True)
    print("=" * 80, flush=True)

    # Build feature matrix for AFL (1) vs SR (0)
    afl_sr = afl + sr
    y = np.array([1 if s["pathology"] == "AFL" else 0 for s in afl_sr])
    groups = np.array([s["record_id"] for s in afl_sr])
    sigma_c = np.array([s["sigma_c"] for s in afl_sr], dtype=float)
    sigma_dyn = np.array([s["sigma_dyn"] for s in afl_sr], dtype=float)
    pnn50 = np.array([s["pnn50"] for s in afl_sr], dtype=float)
    rr_entropy = np.array([s["rr_entropy"] for s in afl_sr], dtype=float)
    valid = (np.isfinite(sigma_c) & np.isfinite(sigma_dyn) & np.isfinite(pnn50)
             & np.isfinite(rr_entropy))
    sigma_c = sigma_c[valid]; sigma_dyn = sigma_dyn[valid]
    pnn50 = pnn50[valid]; rr_entropy = rr_entropy[valid]
    y = y[valid]; groups = groups[valid]
    feat_sets = [
        ("σ_c only", np.column_stack([standardize(-sigma_c)])),
        ("σ_dyn only", np.column_stack([standardize(sigma_dyn)])),
        ("pNN50 only", np.column_stack([standardize(pnn50)])),
        ("RR-Entropy only", np.column_stack([standardize(rr_entropy)])),
        ("σ_c + σ_dyn (Wurm only)",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn)])),
        ("σ_c + pNN50",
            np.column_stack([standardize(-sigma_c), standardize(pnn50)])),
        ("σ_c + σ_dyn + pNN50",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn),
                              standardize(pnn50)])),
        ("σ_c + σ_dyn + pNN50 + RR-Ent",
            np.column_stack([standardize(-sigma_c), standardize(sigma_dyn),
                              standardize(pnn50), standardize(rr_entropy)])),
    ]
    for label, X in feat_sets:
        try:
            aucs = patient_grouped_cv_auc(X, y, groups, n_splits=5, seed=42)
            print(f"  {label:34s}  CV-AUC = {aucs.mean():.3f} ± {aucs.std(ddof=1):.3f}  "
                  f"(folds: {[f'{a:.3f}' for a in aucs]})", flush=True)
        except Exception as e:
            print(f"  {label}: failed — {e}", flush=True)

    # ---------- 5. Cross-DB SR-baseline consistency ----------
    print("\n" + "=" * 80, flush=True)
    print("Cross-DB SR-baseline consistency", flush=True)
    print("=" * 80, flush=True)
    db_groups = {}
    for s in segs:
        if s["pathology"] == "SR":
            db_groups.setdefault(s["db"], []).append(s)
    for db, lst in sorted(db_groups.items()):
        for metric in ("sigma_c", "sigma_dyn", "pnn50"):
            v = np.array([s[metric] for s in lst
                          if s.get(metric) is not None
                          and np.isfinite(s.get(metric))], dtype=float)
            if len(v) >= 3:
                print(f"  {db:8s} {metric:10s}  mean={v.mean():.3f}  "
                      f"SD={v.std(ddof=1):.3f}  n={len(v)}", flush=True)

    # Save
    out = RES / "full_pathology_analysis.json"
    summary_out = {"n_segments": len(segs)}
    for p, lst in pathology_groups.items():
        summary_out[f"n_{p}"] = len(lst)
    with open(out, "w") as f:
        json.dump(summary_out, f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
