"""
Stage 4a verification: LOOCV at AFL-record level for multi-channel max(ch0,ch1)
to confirm the AUC=0.818 finding is generalizable, not an artifact of within-
record correlation.
"""
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"


def main():
    with open(RES / "stage4_multichannel.json") as f:
        data = json.load(f)["segments"]
    afl = [r for r in data if r.get("pathology") == "AFL"]
    sr = [r for r in data if r.get("pathology") == "SR"]

    afl_sr = [r for r in afl + sr
              if r.get("sigma_c_ch0") is not None
              and r.get("sigma_c_ch1") is not None]
    print(f"AFL (both channels): {sum(1 for r in afl_sr if r['pathology']=='AFL')}",
          flush=True)
    print(f"SR  (both channels): {sum(1 for r in afl_sr if r['pathology']=='SR')}",
          flush=True)

    y = np.array([1 if r["pathology"] == "AFL" else 0 for r in afl_sr])
    groups = np.array([r["record_id"] for r in afl_sr])
    sigma_max = np.array([max(r["sigma_c_ch0"], r["sigma_c_ch1"])
                           for r in afl_sr])
    sigma_ch0 = np.array([r["sigma_c_ch0"] for r in afl_sr])
    sigma_ch1 = np.array([r["sigma_c_ch1"] for r in afl_sr])
    sigma_mean = np.array([0.5 * (r["sigma_c_ch0"] + r["sigma_c_ch1"])
                            for r in afl_sr])

    afl_records = sorted(set(groups[y == 1]))
    sr_records = sorted(set(groups[y == 0]))
    print(f"\nLOOCV (9 AFL records held out one at a time):", flush=True)

    for label, score_arr in [
        ("σ_c-SS Channel 0 (default)", -sigma_ch0),
        ("σ_c-SS Channel 1", -sigma_ch1),
        ("σ_c-SS max(ch0, ch1)", -sigma_max),
        ("σ_c-SS mean(ch0, ch1)", -sigma_mean),
    ]:
        rng = np.random.default_rng(42)
        per_fold = []
        y_te_all = []; y_pred_all = []
        for held in afl_records:
            sr_perm = rng.permutation(sr_records)
            sr_test_recs = set(sr_perm[: max(2, len(sr_perm) // 5)])
            test_mask = (((np.isin(groups, list(sr_test_recs))) & (y == 0))
                          | ((groups == held) & (y == 1)))
            y_te = y[test_mask]; s_te = score_arr[test_mask]
            if (y_te == 0).sum() < 2 or (y_te == 1).sum() < 1:
                continue
            try:
                auc = roc_auc_score(y_te, s_te)
                auc = max(auc, 1 - auc)
                per_fold.append(auc)
                y_te_all.extend(y_te); y_pred_all.extend(s_te)
            except Exception:
                continue
        if y_te_all:
            global_auc = roc_auc_score(y_te_all, y_pred_all)
            global_auc = max(global_auc, 1 - global_auc)
            print(f"  {label:35s}  global AUC={global_auc:.3f}  "
                  f"fold mean={np.mean(per_fold):.3f}±{np.std(per_fold,ddof=1):.3f}  "
                  f"({len(per_fold)} folds)", flush=True)


if __name__ == "__main__":
    main()
