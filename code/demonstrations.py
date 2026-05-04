"""
Demonstrations of σ_c value-add — three concrete head-to-head analyses.

Demo A: σ_c vs classical RR-irregularity (RMSSD) head-to-head AUC for AF/SR
        segment-level classification.
Demo B: Combined σ_c + RMSSD logistic-regression classifier — does combining
        scale-information with RR-irregularity beat either alone?
Demo C: Within-AF heterogeneity — σ_c distribution across AF segments shows
        patient-level phenotypic differences invisible to binary classifiers.

Uses existing ltafdb segments from the H2 and H_PR1 analyses; no new data
fetched. Pre-registered observables (σ_c) plus the classical comparator
RMSSD computed in-line per segment.
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig
from scipy.stats import wilcoxon, mannwhitneyu, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path(__file__).parent.parent / "resultate"

# ============================================================================
# Reused σ_c protocol pieces (same as h2_qrs_cancel.py)
# ============================================================================

FS = 128
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)
SCALES = CENTER_FREQ * FS * PERIODS_S


def find_episodes(rhythm_changes, sample_max, fs, min_duration_s=300):
    eps = []
    if not rhythm_changes:
        return eps
    rc = sorted(rhythm_changes, key=lambda x: x[0])
    for i, (s, r) in enumerate(rc):
        e = rc[i+1][0] if i+1 < len(rc) else sample_max
        if (e - s) / fs < min_duration_s:
            continue
        if "AFIB" in r:
            eps.append((s, e, "AF"))
        elif r in ["(N", "N"]:
            eps.append((s, e, "SR"))
    return eps


def af_burden(rhythm_changes, sample_max, fs):
    """Fraction of total recording in AF rhythm."""
    if not rhythm_changes:
        return 0.0
    rc = sorted(rhythm_changes, key=lambda x: x[0])
    total = sample_max
    af_samples = 0
    for i, (s, r) in enumerate(rc):
        e = rc[i+1][0] if i+1 < len(rc) else sample_max
        if "AFIB" in r:
            af_samples += (e - s)
    return af_samples / max(total, 1)


def detect_r_peaks(x, fs):
    sos = scisig.butter(4, [5, 15], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    dy = np.diff(y, prepend=y[0])
    sq = dy ** 2
    win = max(int(0.15 * fs), 5)
    ma = np.convolve(sq, np.ones(win)/win, mode='same')
    threshold = 0.4 * np.max(ma)
    if threshold <= 0:
        return np.array([])
    peaks, _ = scisig.find_peaks(ma, height=threshold, distance=int(0.2 * fs))
    return peaks


def median_qrs_template(x, peaks, fs, half_window_ms=200):
    half = int(half_window_ms / 1000 * fs)
    beats = []
    for p in peaks:
        if p - half < 0 or p + half >= len(x):
            continue
        beats.append(x[p-half:p+half])
    if len(beats) < 5:
        return None, half
    return np.median(np.array(beats), axis=0), half


def cancel_qrs(x, peaks, template, half):
    y = x.copy()
    for p in peaks:
        if p - half < 0 or p + half >= len(y):
            continue
        y[p-half:p+half] -= template
    return y


def compute_observable(x, scales, fs=128):
    coeffs, _ = pywt.cwt(x, scales, WAVELET, sampling_period=1.0/fs)
    return np.var(np.abs(coeffs)**2, axis=1, ddof=1)


def sigma_c_protocol(O, periods):
    log_s = np.log10(periods)
    n = len(O)
    chi = np.full(n, np.nan)
    for i in range(1, n - 1):
        chi[i] = abs(O[i+1] - O[i-1]) / (log_s[i+1] - log_s[i-1])
    valid = ~np.isnan(chi)
    if valid.sum() < 4:
        return None
    interior = chi.copy()
    mask = np.zeros_like(chi, dtype=bool)
    mask[2:-2] = valid[2:-2]
    if not mask.any():
        return None
    interior[~mask] = -np.inf
    peak_idx = int(np.argmax(interior))
    peak_val = float(chi[peak_idx])
    others = valid.copy()
    others[peak_idx] = False
    if not others.any():
        return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0:
        return {"sigma_c": float(periods[peak_idx]), "kappa": float('nan')}
    return {"sigma_c": float(periods[peak_idx]), "kappa": peak_val/median_others}


def preprocess(x, fs=128):
    sos = scisig.butter(4, [0.5, 40], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    return (y - y.mean()) / (y.std() + 1e-12)


# ============================================================================
# Classical RR-irregularity comparator
# ============================================================================

def compute_rmssd(r_peaks, fs):
    """Root-mean-square of successive differences of RR intervals (in ms).

    The most established HRV-based AF-irregularity marker. Higher in AF.
    """
    if len(r_peaks) < 3:
        return float('nan')
    rr = np.diff(r_peaks) / fs * 1000.0  # in ms
    if len(rr) < 2:
        return float('nan')
    diffs = np.diff(rr)
    return float(np.sqrt(np.mean(diffs ** 2)))


def compute_pnn50(r_peaks, fs):
    """Percentage of successive RR differences > 50 ms.

    Classical HRV-irregularity index, sensitive to AF.
    """
    if len(r_peaks) < 3:
        return float('nan')
    rr = np.diff(r_peaks) / fs * 1000.0
    if len(rr) < 2:
        return float('nan')
    diffs = np.abs(np.diff(rr))
    return float(np.mean(diffs > 50) * 100)


def compute_rr_entropy(r_peaks, fs, bins=12):
    """Shannon entropy of RR-interval histogram — irregularity-quantifier
    used in many AF-detection algorithms (e.g., Sarkar 2008).
    """
    if len(r_peaks) < 5:
        return float('nan')
    rr = np.diff(r_peaks) / fs * 1000.0
    if len(rr) < 4:
        return float('nan')
    hist, _ = np.histogram(rr, bins=bins, range=(200, 1500))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


# ============================================================================
# Per-segment analysis: extract σ_c, RMSSD, pNN50, RR-Entropy
# ============================================================================

def analyze_segment(record_id, pn_dir, seg_start, seg_end, state, fs):
    sig, _ = wfdb.rdsamp(record_id, sampfrom=seg_start, sampto=seg_end,
                         pn_dir=pn_dir, channels=[0])
    x = sig.flatten()
    x = preprocess(x, fs=fs)
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 50:
        return None
    template, half = median_qrs_template(x, peaks, fs)
    if template is None:
        return None
    x_canceled = cancel_qrs(x, peaks, template, half)
    O = compute_observable(x_canceled, SCALES, fs=fs)
    sc = sigma_c_protocol(O, PERIODS_S)
    if sc is None:
        return None
    return {
        "state": state,
        "sigma_c": sc["sigma_c"],
        "kappa": sc["kappa"],
        "rmssd": compute_rmssd(peaks, fs),
        "pnn50": compute_pnn50(peaks, fs),
        "rr_entropy": compute_rr_entropy(peaks, fs),
        "n_beats": int(len(peaks)),
    }


def process_subject(record_id, pn_dir, max_segments=3):
    try:
        hdr = wfdb.rdheader(record_id, pn_dir=pn_dir)
        ann = wfdb.rdann(record_id, "atr", pn_dir=pn_dir)
        rc = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
              if ann.aux_note[i] and ann.aux_note[i].strip()]
        burden = af_burden(rc, hdr.sig_len, hdr.fs)
        eps = find_episodes(rc, hdr.sig_len, hdr.fs, 300)
        af = [e for e in eps if e[2] == "AF"][:max_segments]
        sr = [e for e in eps if e[2] == "SR"][:max_segments]
        if not af or not sr:
            return {"id": record_id, "excluded": True, "reason": "no_eligible_episodes"}
        seg_results = []
        for s, e, state in af + sr:
            seg_start = s + int(30 * hdr.fs)
            seg_end = seg_start + int(300 * hdr.fs)
            res = analyze_segment(record_id, pn_dir, seg_start, seg_end, state, hdr.fs)
            if res is not None:
                res["record_id"] = record_id
                res["af_burden"] = burden
                seg_results.append(res)
        if not seg_results:
            return {"id": record_id, "excluded": True, "reason": "no_valid_segments"}
        return {
            "id": record_id,
            "excluded": False,
            "af_burden": burden,
            "segments": seg_results,
        }
    except Exception as e:
        return {"id": record_id, "excluded": True,
                "reason": f"{type(e).__name__}: {str(e)[:100]}"}


# ============================================================================
# Main analysis
# ============================================================================

def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, list): return [to_py(v) for v in o]
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray): return [to_py(v) for v in o.tolist()]
    return o


def main():
    pn_dir = "ltafdb"
    recs = wfdb.get_record_list(pn_dir)
    print(f"Demonstrations: σ_c head-to-head with classical RR-irregularity, ltafdb n={len(recs)}",
          flush=True)
    t0 = time.time()
    all_subjects = []
    for r in recs:
        tt = time.time()
        res = process_subject(r, pn_dir)
        if res.get("excluded"):
            print(f"  {r}: EXCL ({res.get('reason')})", flush=True)
        else:
            n_af = sum(1 for s in res["segments"] if s["state"] == "AF")
            n_sr = sum(1 for s in res["segments"] if s["state"] == "SR")
            print(f"  {r}: AF={n_af} SR={n_sr} burden={res['af_burden']:.2f} "
                  f"({time.time()-tt:.0f}s)", flush=True)
            all_subjects.append(res)

    print(f"\n{len(all_subjects)} valid subjects ({time.time()-t0:.0f}s total)", flush=True)
    if not all_subjects:
        print("ERROR: no valid subjects, aborting demonstrations.", flush=True)
        return

    # Stack all segments into long format for AUC analysis
    segments = []
    for subj in all_subjects:
        for seg in subj["segments"]:
            segments.append(seg)
    print(f"Total segments: {len(segments)}", flush=True)

    # ---- Demo A: head-to-head AUC σ_c vs RMSSD vs pNN50 vs RR-Entropy ----
    print("\n" + "=" * 70, flush=True)
    print("DEMO A: head-to-head AUC (segment-level AF vs SR classification)", flush=True)
    print("=" * 70, flush=True)
    y = np.array([1 if s["state"] == "AF" else 0 for s in segments])
    sigma_c = np.array([s["sigma_c"] for s in segments])
    rmssd = np.array([s["rmssd"] for s in segments])
    pnn50 = np.array([s["pnn50"] for s in segments])
    entropy = np.array([s["rr_entropy"] for s in segments])

    # σ_c: lower in AF, so flip sign for "higher = more AF" convention
    auc_sigma = roc_auc_score(y, -sigma_c)
    auc_rmssd = roc_auc_score(y, rmssd)
    auc_pnn50 = roc_auc_score(y, pnn50)
    auc_entropy = roc_auc_score(y, entropy)
    print(f"  σ_c (sign-flipped) AUC: {auc_sigma:.4f}", flush=True)
    print(f"  RMSSD               AUC: {auc_rmssd:.4f}", flush=True)
    print(f"  pNN50               AUC: {auc_pnn50:.4f}", flush=True)
    print(f"  RR-Entropy          AUC: {auc_entropy:.4f}", flush=True)

    # ---- Demo B: Combined σ_c + RMSSD logistic-regression ----
    print("\n" + "=" * 70, flush=True)
    print("DEMO B: combined σ_c + RMSSD logistic regression (vs each alone)", flush=True)
    print("=" * 70, flush=True)
    # Standardize features
    def standardize(arr):
        return (arr - np.nanmean(arr)) / (np.nanstd(arr) + 1e-12)
    X_combined = np.column_stack([standardize(-sigma_c), standardize(rmssd)])
    valid = np.isfinite(X_combined).all(axis=1) & np.isfinite(y)
    X_combined = X_combined[valid]
    y_v = y[valid]
    groups = np.array([s["record_id"] for s in segments])[valid]

    # 5-fold patient-grouped cross-validation to avoid leakage
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs_sigma_only = []
    cv_aucs_rmssd_only = []
    cv_aucs_combined = []
    for train_idx, test_idx in skf.split(X_combined, y_v, groups=groups):
        X_train, X_test = X_combined[train_idx], X_combined[test_idx]
        y_train, y_test = y_v[train_idx], y_v[test_idx]
        # σ_c only
        m1 = LogisticRegression(max_iter=1000).fit(X_train[:, [0]], y_train)
        cv_aucs_sigma_only.append(roc_auc_score(y_test, m1.predict_proba(X_test[:, [0]])[:, 1]))
        # RMSSD only
        m2 = LogisticRegression(max_iter=1000).fit(X_train[:, [1]], y_train)
        cv_aucs_rmssd_only.append(roc_auc_score(y_test, m2.predict_proba(X_test[:, [1]])[:, 1]))
        # Combined
        m3 = LogisticRegression(max_iter=1000).fit(X_train, y_train)
        cv_aucs_combined.append(roc_auc_score(y_test, m3.predict_proba(X_test)[:, 1]))
    print(f"  σ_c only           CV-AUC (5-fold patient-grouped): "
          f"{np.mean(cv_aucs_sigma_only):.4f} ± {np.std(cv_aucs_sigma_only):.4f}", flush=True)
    print(f"  RMSSD only         CV-AUC: "
          f"{np.mean(cv_aucs_rmssd_only):.4f} ± {np.std(cv_aucs_rmssd_only):.4f}", flush=True)
    print(f"  Combined σ_c+RMSSD CV-AUC: "
          f"{np.mean(cv_aucs_combined):.4f} ± {np.std(cv_aucs_combined):.4f}", flush=True)

    # ---- Demo C: within-AF heterogeneity σ_c → AF burden correlation ----
    print("\n" + "=" * 70, flush=True)
    print("DEMO C: within-AF σ_c heterogeneity and AF-burden phenotyping", flush=True)
    print("=" * 70, flush=True)
    af_only = [s for s in segments if s["state"] == "AF"]
    sigma_c_af = np.array([s["sigma_c"] for s in af_only])
    burdens_af = np.array([s["af_burden"] for s in af_only])
    rmssd_af = np.array([s["rmssd"] for s in af_only])
    print(f"  Within-AF segments: n={len(af_only)}", flush=True)
    print(f"  σ_c-AF distribution: min={sigma_c_af.min():.3f}s, max={sigma_c_af.max():.3f}s, "
          f"median={np.median(sigma_c_af):.3f}s, IQR=[{np.percentile(sigma_c_af, 25):.3f}, "
          f"{np.percentile(sigma_c_af, 75):.3f}]", flush=True)
    rho_burden, p_burden = spearmanr(sigma_c_af, burdens_af)
    print(f"  Spearman ρ(σ_c-AF, AF-burden) = {rho_burden:+.3f}, p={p_burden:.3f}", flush=True)
    rho_rmssd, p_rmssd = spearmanr(sigma_c_af, rmssd_af)
    print(f"  Spearman ρ(σ_c-AF, RMSSD-AF) = {rho_rmssd:+.3f}, p={p_rmssd:.3f}  "
          f"(orthogonal information check)", flush=True)
    # Phenotype groups: paroxysmal (burden<0.3), persistent (burden>0.7), intermediate
    parox = sigma_c_af[burdens_af < 0.3]
    persistent = sigma_c_af[burdens_af > 0.7]
    print(f"  Paroxysmal (burden<0.3): n={len(parox)}, mean σ_c={parox.mean():.3f}s, "
          f"SD={parox.std(ddof=1) if len(parox)>1 else 0:.3f}", flush=True)
    print(f"  Persistent (burden>0.7): n={len(persistent)}, mean σ_c={persistent.mean():.3f}s, "
          f"SD={persistent.std(ddof=1) if len(persistent)>1 else 0:.3f}", flush=True)
    if len(parox) >= 5 and len(persistent) >= 5:
        U, p_grp = mannwhitneyu(parox, persistent, alternative="two-sided")
        cohens_d = (parox.mean() - persistent.mean()) / np.sqrt(
            ((len(parox)-1)*parox.var(ddof=1) + (len(persistent)-1)*persistent.var(ddof=1))
            / (len(parox)+len(persistent)-2))
        print(f"  MWU (paroxysmal vs persistent σ_c-AF): U={U:.0f}, "
              f"p={p_grp:.4f}, Cohen's d={cohens_d:+.3f}", flush=True)

    # ---- Save all results ----
    out = OUT / "demonstrations_results.json"
    summary = {
        "n_subjects": len(all_subjects),
        "n_segments": len(segments),
        "n_AF_segments": int(y.sum()),
        "n_SR_segments": int((1 - y).sum()),
        "demo_A": {
            "auc_sigma_c": float(auc_sigma),
            "auc_rmssd": float(auc_rmssd),
            "auc_pnn50": float(auc_pnn50),
            "auc_rr_entropy": float(auc_entropy),
        },
        "demo_B": {
            "cv_auc_sigma_only_mean": float(np.mean(cv_aucs_sigma_only)),
            "cv_auc_sigma_only_sd": float(np.std(cv_aucs_sigma_only)),
            "cv_auc_rmssd_only_mean": float(np.mean(cv_aucs_rmssd_only)),
            "cv_auc_rmssd_only_sd": float(np.std(cv_aucs_rmssd_only)),
            "cv_auc_combined_mean": float(np.mean(cv_aucs_combined)),
            "cv_auc_combined_sd": float(np.std(cv_aucs_combined)),
        },
        "demo_C": {
            "n_AF": len(af_only),
            "sigma_c_AF_min": float(sigma_c_af.min()),
            "sigma_c_AF_max": float(sigma_c_af.max()),
            "sigma_c_AF_median": float(np.median(sigma_c_af)),
            "spearman_burden_rho": float(rho_burden),
            "spearman_burden_p": float(p_burden),
            "spearman_rmssd_rho": float(rho_rmssd),
            "spearman_rmssd_p": float(p_rmssd),
            "parox_n": int(len(parox)),
            "parox_mean": float(parox.mean()) if len(parox) else None,
            "persistent_n": int(len(persistent)),
            "persistent_mean": float(persistent.mean()) if len(persistent) else None,
        },
    }
    with open(out, "w") as f:
        json.dump(to_py({"summary": summary, "segments": segments,
                          "subjects": [{k: v for k, v in s.items() if k != "segments"}
                                       for s in all_subjects]}), f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
