"""
Stage 1a: Re-do H2 (AF vs SR within-subject) on ltafdb with Stridh-Sörnmo
cancellation, plus comparison σ_c_med vs σ_c_ss for the same patients.

Plus quick H_PR1-equivalent with naive PR (current detector) for comparison
to wavelet-P-detection results in Stage 3.

Reads paper5_grade_segments.json (which has σ_c_med, σ_c_ss, σ_c_raw for all
1300 segments across afdb/ltafdb/mitdb/vfdb).
"""
import json
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"


def main():
    with open(RES / "paper5_grade_segments.json") as f:
        segs = json.load(f)["segments"]
    ltafdb = [s for s in segs if s.get("db") == "ltafdb"]
    print(f"ltafdb segments: {len(ltafdb)}", flush=True)

    # Within-subject paired AF vs SR for σ_c_med vs σ_c_ss
    by_record = {}
    for s in ltafdb:
        by_record.setdefault(s["record_id"], []).append(s)

    paired = []
    for rid, lst in by_record.items():
        af = [s for s in lst if s["pathology"] == "AF"]
        sr = [s for s in lst if s["pathology"] == "SR"]
        if not af or not sr:
            continue
        row = {"record_id": rid, "n_af": len(af), "n_sr": len(sr)}
        for variant in ("sigma_c_raw", "sigma_c_med", "sigma_c_ss",
                         "sigma_c_ss_fwave", "sigma_dyn_v1", "sigma_dyn_v2",
                         "krummen_oi", "pnn50", "rmssd"):
            af_v = [s.get(variant) for s in af
                    if s.get(variant) is not None and np.isfinite(s.get(variant))]
            sr_v = [s.get(variant) for s in sr
                    if s.get(variant) is not None and np.isfinite(s.get(variant))]
            if af_v and sr_v:
                row[f"{variant}_AF"] = float(np.mean(af_v))
                row[f"{variant}_SR"] = float(np.mean(sr_v))
                row[f"{variant}_delta"] = row[f"{variant}_AF"] - row[f"{variant}_SR"]
        paired.append(row)
    print(f"Records with both AF and SR: {len(paired)}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("H2 within-subject paired AF vs SR — comparison Median vs Stridh-Sörnmo",
          flush=True)
    print("=" * 80, flush=True)
    print(f"{'Metric':30s}  {'n':>3s}  {'Mean Δ':>8s}  {'SD Δ':>8s}  "
          f"{'d':>7s}  {'Wilcoxon W':>11s}  {'p':>10s}  {'Dir AF<SR':>10s}",
          flush=True)
    print("-" * 100, flush=True)

    for variant_label, variant_key, expected_sign in [
        ("σ_c (raw)", "sigma_c_raw", -1),
        ("σ_c (median cancel) [old]", "sigma_c_med", -1),
        ("σ_c (Stridh-Sörnmo) [NEW]", "sigma_c_ss", -1),
        ("σ_c (SS + F-wave focus)", "sigma_c_ss_fwave", -1),
        ("σ_dyn-v1 (D·γ)", "sigma_dyn_v1", -1),
        ("σ_dyn-v2 (log-step var)", "sigma_dyn_v2", +1),
        ("Krummen OI", "krummen_oi", +1),
        ("pNN50", "pnn50", +1),
        ("RMSSD", "rmssd", +1),
    ]:
        deltas = [r[f"{variant_key}_delta"] for r in paired
                  if f"{variant_key}_delta" in r]
        deltas = [d for d in deltas if np.isfinite(d)]
        if len(deltas) < 5:
            print(f"{variant_label:30s}  insufficient", flush=True)
            continue
        deltas = np.array(deltas)
        mean_d = float(deltas.mean())
        sd_d = float(deltas.std(ddof=1))
        d = mean_d / sd_d if sd_d > 0 else float("nan")
        try:
            w, p = wilcoxon(deltas)
            w_v, p_v = float(w), float(p)
        except Exception:
            w_v, p_v = float("nan"), float("nan")
        if expected_sign < 0:
            n_pos = int((deltas < 0).sum())
        else:
            n_pos = int((deltas > 0).sum())
        n_total = len(deltas)
        print(f"{variant_label:30s}  {n_total:>3d}  {mean_d:>+8.3f}  {sd_d:>8.3f}  "
              f"{d:>+7.3f}  {w_v:>11.1f}  {p_v:>10.4g}  {n_pos}/{n_total}",
              flush=True)

    # Save
    out = RES / "h2_h_pr1_ss_rerun.json"
    with open(out, "w") as f:
        json.dump({"paired_records": paired, "n_records": len(paired)}, f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
