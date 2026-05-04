"""
Analyze pathology_sweep results plus ltafdb (from contraction_dyn).

Provides the "Gesamtbild": each pathology as a point cloud in
(σ_c, σ_dyn, pNN50)-space, with cross-pathology AUCs and Mean ± SD per
metric per pathology.

Key questions:
  - Does σ_c discriminate AFL from AF? (atrial pathology subtype)
  - Does σ_dyn discriminate AFL from SR where pNN50 is weak?
  - How does VT cluster relative to AF/AFL/SR?
  - Is SR baseline consistent across afdb / ltafdb / mitdb?
"""
import json
import numpy as np
from pathlib import Path
from itertools import combinations
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"


def load_pathology_sweep():
    with open(RES / "pathology_sweep.json") as f:
        return json.load(f)["segments"]


def load_ltafdb():
    """Take ltafdb segments from contraction_dyn_results.json."""
    with open(RES / "contraction_dyn_results.json") as f:
        data = json.load(f)
    segs = []
    for s in data["segments"]:
        # Map state to pathology label
        label = "AF" if s["state"] == "AF" else "SR"
        segs.append({**s, "db": "ltafdb", "pathology": label})
    return segs


def summarize(segments):
    """Per (db, pathology) summary of all metrics."""
    groups = {}
    for s in segments:
        key = (s["db"], s["pathology"])
        groups.setdefault(key, []).append(s)
    print(f"\n{'='*90}", flush=True)
    print(f"{'DB':10s} {'Pathol':12s}  {'n':>3s}  "
          f"{'σ_c (s)':>14s}  {'σ_dyn':>14s}  "
          f"{'D':>10s}  {'pNN50 (%)':>12s}  {'RMSSD (ms)':>12s}",
          flush=True)
    print("=" * 90, flush=True)
    for k, segs in sorted(groups.items()):
        if not segs: continue
        arr = lambda key: np.array([s[key] for s in segs if np.isfinite(s.get(key) or np.nan)])
        sc = arr("sigma_c")
        sd = arr("sigma_dyn")
        D = arr("D")
        p = arr("pnn50")
        rm = arr("rmssd")
        def fmt(x): return f"{x.mean():.3f}±{x.std(ddof=1):.3f}" if len(x)>1 else f"{x[0]:.3f}±NA " if len(x)==1 else "NA"
        print(f"{k[0]:10s} {k[1]:12s}  {len(segs):>3d}  "
              f"{fmt(sc):>14s}  {fmt(sd):>14s}  "
              f"{fmt(D):>10s}  {fmt(p):>12s}  {fmt(rm):>12s}", flush=True)
    return groups


def pairwise_auc(groups, metric, sign=+1, label=""):
    """Compute pairwise AUC across all (db, pathology) pairs."""
    print(f"\n{'='*70}\nPairwise AUC: {label} ({metric}, sign={sign:+d})\n{'='*70}",
          flush=True)
    print(f"{'group A':25s} vs {'group B':25s}  {'AUC':>6s}  {'n_A':>4s}  {'n_B':>4s}",
          flush=True)
    print("-" * 75, flush=True)
    keys = list(groups.keys())
    rows = []
    for ka, kb in combinations(keys, 2):
        a = np.array([s[metric] for s in groups[ka]
                      if np.isfinite(s.get(metric) or np.nan)])
        b = np.array([s[metric] for s in groups[kb]
                      if np.isfinite(s.get(metric) or np.nan)])
        if len(a) < 3 or len(b) < 3:
            continue
        try:
            y = np.concatenate([np.zeros(len(a)), np.ones(len(b))])
            v = np.concatenate([sign * a, sign * b])
            auc = roc_auc_score(y, v)
            auc = max(auc, 1 - auc)
        except Exception:
            auc = float("nan")
        ka_str = f"{ka[0]}/{ka[1]}"
        kb_str = f"{kb[0]}/{kb[1]}"
        print(f"{ka_str:25s} vs {kb_str:25s}  {auc:>6.3f}  {len(a):>4d}  {len(b):>4d}",
              flush=True)
        rows.append({"a": ka, "b": kb, "auc": auc, "n_a": len(a), "n_b": len(b)})
    return rows


def main():
    print("Pathology-sweep analysis", flush=True)
    sweep = load_pathology_sweep()
    print(f"Sweep: {len(sweep)} segments (afdb + mitdb)", flush=True)
    ltaf = load_ltafdb()
    print(f"ltafdb: {len(ltaf)} segments", flush=True)
    all_segs = sweep + ltaf
    print(f"Total combined: {len(all_segs)} segments", flush=True)

    groups = summarize(all_segs)

    # AUC tests for σ_c (sign-flipped: lower in pathology), σ_dyn (lower in path),
    # pNN50 (higher in path)
    pairwise_auc(groups, "sigma_c", sign=-1, label="σ_c")
    pairwise_auc(groups, "sigma_dyn", sign=-1, label="σ_dyn = D·γ")
    pairwise_auc(groups, "pnn50", sign=+1, label="pNN50")
    pairwise_auc(groups, "rmssd", sign=+1, label="RMSSD")

    # Specifically interesting: AFL vs SR — does σ_dyn beat pNN50?
    print(f"\n{'='*70}\nKey contrasts: AFL vs SR (pNN50 expected weak), VT-cluster\n{'='*70}",
          flush=True)
    afl_keys = [k for k in groups if k[1] == "AFL"]
    sr_keys = [k for k in groups if k[1] == "SR"]
    af_keys = [k for k in groups if k[1] == "AF"]
    vt_keys = [k for k in groups if k[1] == "VT"]

    def collect(keys, metric):
        out = []
        for k in keys:
            for s in groups.get(k, []):
                v = s.get(metric)
                if v is not None and np.isfinite(v):
                    out.append(v)
        return np.array(out)

    if afl_keys and sr_keys:
        for label, metric, sign in [
            ("σ_c", "sigma_c", -1),
            ("σ_dyn", "sigma_dyn", -1),
            ("pNN50", "pnn50", +1),
            ("RMSSD", "rmssd", +1),
            ("RR-Entropy", "rr_entropy", +1),
        ]:
            afl = collect(afl_keys, metric)
            sr = collect(sr_keys, metric)
            if len(afl) >= 3 and len(sr) >= 3:
                y = np.concatenate([np.zeros(len(sr)), np.ones(len(afl))])
                v = np.concatenate([sign * sr, sign * afl])
                auc = roc_auc_score(y, v); auc = max(auc, 1 - auc)
                print(f"  AFL ({len(afl)}) vs SR ({len(sr)})  {label:12s}  AUC={auc:.3f}  "
                      f"means: SR={sr.mean():.3f}, AFL={afl.mean():.3f}", flush=True)

    if af_keys and afl_keys:
        print()
        for label, metric, sign in [
            ("σ_c", "sigma_c", -1),
            ("σ_dyn", "sigma_dyn", -1),
            ("pNN50", "pnn50", +1),
        ]:
            af = collect(af_keys, metric)
            afl = collect(afl_keys, metric)
            if len(af) >= 3 and len(afl) >= 3:
                y = np.concatenate([np.zeros(len(af)), np.ones(len(afl))])
                v = np.concatenate([sign * af, sign * afl])
                auc = roc_auc_score(y, v); auc = max(auc, 1 - auc)
                print(f"  AFL ({len(afl)}) vs AF ({len(af)})  {label:12s}  AUC={auc:.3f}  "
                      f"means: AF={af.mean():.3f}, AFL={afl.mean():.3f}", flush=True)

    # Cross-DB SR baseline consistency
    print(f"\n{'='*70}\nSR baseline cross-DB consistency\n{'='*70}", flush=True)
    sr_groups = {k: groups[k] for k in groups if k[1] == "SR"}
    for k, segs in sr_groups.items():
        for metric in ("sigma_c", "sigma_dyn", "pnn50"):
            v = np.array([s[metric] for s in segs
                          if np.isfinite(s.get(metric) or np.nan)])
            if len(v) >= 3:
                print(f"  {k[0]:8s} {metric:10s}  mean={v.mean():.3f}  "
                      f"SD={v.std(ddof=1):.3f}  n={len(v)}", flush=True)

    # Save analysis as table
    out = RES / "pathology_analysis.json"
    json_out = {
        "n_segments": len(all_segs),
        "groups": {f"{k[0]}__{k[1]}": [
            {kk: vv for kk, vv in s.items() if isinstance(vv, (int, float, str)) or vv is None}
            for s in segs
        ] for k, segs in groups.items()},
    }
    with open(out, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
