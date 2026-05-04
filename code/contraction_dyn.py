"""
Test C1: σ = D·γ contraction-dynamics index on RR-Poincaré phase space.

Pre-registered question: does the contraction-based stability index from
paper5 (Wurm 2025 protein-folding paper) discriminate AF from SR within-subject
on ltafdb segments?

Mechanistic hypothesis:
  - SR: RR-trajectory in Poincaré-space contracts toward a stable attractor
    (regular sinus rhythm has narrow band of RR-intervals around a mean) → σ < 1
  - AF: RR-trajectory is non-contractive random walk in phase space (loss of
    pacemaker-driven attractor structure) → σ ≥ 1

Definition (analog to paper5):
  - Embedding: x_i = (RR_i, RR_{i+1})  [Poincaré]
  - Centroid c = median(x)
  - Distances d_i = ||x_i - c||
  - Step ratios r_i = d_{i+1} / d_i
  - D = fraction of "productive" moves (r < 1, toward centroid)
  - γ = geometric mean of step ratios over all moves
  - σ_dyn = D · γ
  - Auxiliary: var(log r), lag-1 autocorrelation of d

Tests:
  - Test 1: σ_dyn within-subject paired AF vs SR (Wilcoxon, |d| threshold)
  - Test 2: Segment-level AUC vs σ_c, pNN50, RMSSD
  - Test 3: Cross-correlation σ_dyn ↔ σ_c (orthogonality check)
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).parent.parent / "resultate"

FS = 128
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)
SCALES = CENTER_FREQ * FS * PERIODS_S


# ---------------------------------------------------------------------------
# Reused pieces (R-peak detection, σ_c)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# σ = D·γ contraction index on RR-Poincaré
# ---------------------------------------------------------------------------

def compute_sigma_dyn_rr(r_peaks, fs):
    """σ = D·γ on Poincaré-embedded RR sequence.

    Returns a dict with sigma_dyn, D, gamma, plus auxiliary measures
    (log-var of step ratios, lag-1 autocorrelation of distances).
    """
    if len(r_peaks) < 10:
        return None
    rr = np.diff(r_peaks) / fs * 1000.0  # in ms
    if len(rr) < 8:
        return None

    # Poincaré embedding: x_i = (RR_i, RR_{i+1})
    x = np.column_stack([rr[:-1], rr[1:]])
    if len(x) < 6:
        return None

    # Centroid (median is robust)
    c = np.median(x, axis=0)

    # Distances to centroid
    d = np.linalg.norm(x - c, axis=1)
    if len(d) < 5:
        return None

    # Step-by-step distance ratios
    eps = 1e-9
    r = d[1:] / (d[:-1] + eps)
    valid = np.isfinite(r) & (r > 0) & (d[:-1] > eps)
    r = r[valid]
    if len(r) < 4:
        return None

    log_r = np.log(r)

    # D = fraction productive (r < 1, moving toward centroid)
    D = float((r < 1.0).mean())

    # γ = geometric mean of step ratios (over all valid steps)
    gamma = float(np.exp(np.mean(log_r)))

    sigma_dyn = D * gamma

    # Auxiliary: variance of log r (chaoticity of step sizes)
    log_var = float(np.var(log_r, ddof=1)) if len(log_r) > 1 else float('nan')

    # Auxiliary: lag-1 autocorrelation of d (smoothness of trajectory)
    if len(d) > 3:
        d0 = d - d.mean()
        denom = (d0 ** 2).sum()
        if denom > 0:
            lag1_ac = float((d0[:-1] * d0[1:]).sum() / denom)
        else:
            lag1_ac = float('nan')
    else:
        lag1_ac = float('nan')

    # Mean distance to centroid (for context)
    mean_d = float(d.mean())

    return {
        "sigma_dyn": float(sigma_dyn),
        "D": D,
        "gamma": gamma,
        "log_var": log_var,
        "lag1_ac": lag1_ac,
        "mean_d_phase": mean_d,
        "n_rr": int(len(rr)),
    }


def compute_classical_metrics(r_peaks, fs):
    if len(r_peaks) < 5:
        return {"rmssd": float('nan'), "pnn50": float('nan'),
                "rr_entropy": float('nan')}
    rr = np.diff(r_peaks) / fs * 1000.0
    diffs = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diffs ** 2)))
    pnn50 = float(np.mean(np.abs(diffs) > 50) * 100)
    hist, _ = np.histogram(rr, bins=12, range=(200, 1500))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    rr_entropy = float(-(p * np.log2(p)).sum())
    return {"rmssd": rmssd, "pnn50": pnn50, "rr_entropy": rr_entropy}


# ---------------------------------------------------------------------------
# Per-segment analysis
# ---------------------------------------------------------------------------

def analyze_segment(record_id, pn_dir, seg_start, seg_end, state, fs):
    sig, _ = wfdb.rdsamp(record_id, sampfrom=seg_start, sampto=seg_end,
                         pn_dir=pn_dir, channels=[0])
    x = preprocess(sig.flatten(), fs=fs)
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 50:
        return None

    # σ_c via H2 protocol (QRS-cancelled wavelet)
    template, half = median_qrs_template(x, peaks, fs)
    if template is None:
        return None
    x_canceled = cancel_qrs(x, peaks, template, half)
    O = compute_observable(x_canceled, SCALES, fs=fs)
    sc = sigma_c_protocol(O, PERIODS_S)
    if sc is None:
        return None

    # σ_dyn = D·γ on RR Poincaré
    dyn = compute_sigma_dyn_rr(peaks, fs)
    if dyn is None:
        return None

    # Classical RR-irregularity metrics
    cm = compute_classical_metrics(peaks, fs)

    return {
        "state": state,
        "record_id": record_id,
        "sigma_c": float(sc["sigma_c"]),
        "kappa_c": float(sc["kappa"]) if np.isfinite(sc["kappa"]) else None,
        "sigma_dyn": dyn["sigma_dyn"],
        "D": dyn["D"],
        "gamma": dyn["gamma"],
        "log_var": dyn["log_var"],
        "lag1_ac": dyn["lag1_ac"],
        "mean_d_phase": dyn["mean_d_phase"],
        "n_rr": dyn["n_rr"],
        "rmssd": cm["rmssd"],
        "pnn50": cm["pnn50"],
        "rr_entropy": cm["rr_entropy"],
    }


def process_subject(record_id, pn_dir, max_segments=3):
    try:
        hdr = wfdb.rdheader(record_id, pn_dir=pn_dir)
        ann = wfdb.rdann(record_id, "atr", pn_dir=pn_dir)
        rc = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
              if ann.aux_note[i] and ann.aux_note[i].strip()]
        eps = find_episodes(rc, hdr.sig_len, hdr.fs, 300)
        af = [e for e in eps if e[2] == "AF"][:max_segments]
        sr = [e for e in eps if e[2] == "SR"][:max_segments]
        if not af or not sr:
            return {"id": record_id, "excluded": True, "reason": "no_episodes"}
        segs = []
        for s, e, state in af + sr:
            seg_start = s + int(30 * hdr.fs)
            seg_end = seg_start + int(300 * hdr.fs)
            res = analyze_segment(record_id, pn_dir, seg_start, seg_end, state, hdr.fs)
            if res is not None:
                segs.append(res)
        if not segs:
            return {"id": record_id, "excluded": True, "reason": "no_valid_segments"}
        return {"id": record_id, "excluded": False, "segments": segs}
    except Exception as e:
        return {"id": record_id, "excluded": True,
                "reason": f"{type(e).__name__}: {str(e)[:100]}"}


def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, list): return [to_py(v) for v in o]
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray): return [to_py(v) for v in o.tolist()]
    return o


def cohens_d_paired(deltas):
    deltas = np.asarray([d for d in deltas if np.isfinite(d)])
    if len(deltas) < 3:
        return float('nan')
    sd = deltas.std(ddof=1)
    return float(deltas.mean() / sd) if sd > 0 else float('nan')


def main():
    pn_dir = "ltafdb"
    recs = wfdb.get_record_list(pn_dir)
    print(f"Test C1: σ_dyn = D·γ contraction index on ltafdb, n_records={len(recs)}",
          flush=True)
    t0 = time.time()
    subjects = []
    for r in recs:
        tt = time.time()
        res = process_subject(r, pn_dir)
        if res.get("excluded"):
            print(f"  {r}: EXCL ({res.get('reason')})", flush=True)
        else:
            af_n = sum(1 for s in res["segments"] if s["state"] == "AF")
            sr_n = sum(1 for s in res["segments"] if s["state"] == "SR")
            print(f"  {r}: AF={af_n} SR={sr_n} ({time.time()-tt:.0f}s)", flush=True)
            subjects.append(res)

    if not subjects:
        print("No valid subjects, aborting.", flush=True)
        return

    # Build per-subject mean-σ_dyn for AF and SR (within-subject paired test)
    paired_subjects = []
    for subj in subjects:
        af_segs = [s for s in subj["segments"] if s["state"] == "AF"]
        sr_segs = [s for s in subj["segments"] if s["state"] == "SR"]
        if not af_segs or not sr_segs:
            continue
        paired_subjects.append({
            "id": subj["id"],
            "sigma_dyn_AF": float(np.mean([s["sigma_dyn"] for s in af_segs])),
            "sigma_dyn_SR": float(np.mean([s["sigma_dyn"] for s in sr_segs])),
            "D_AF": float(np.mean([s["D"] for s in af_segs])),
            "D_SR": float(np.mean([s["D"] for s in sr_segs])),
            "gamma_AF": float(np.mean([s["gamma"] for s in af_segs])),
            "gamma_SR": float(np.mean([s["gamma"] for s in sr_segs])),
            "log_var_AF": float(np.mean([s["log_var"] for s in af_segs])),
            "log_var_SR": float(np.mean([s["log_var"] for s in sr_segs])),
            "lag1_ac_AF": float(np.mean([s["lag1_ac"] for s in af_segs])),
            "lag1_ac_SR": float(np.mean([s["lag1_ac"] for s in sr_segs])),
            "sigma_c_AF": float(np.mean([s["sigma_c"] for s in af_segs])),
            "sigma_c_SR": float(np.mean([s["sigma_c"] for s in sr_segs])),
        })

    print(f"\n=== Within-subject paired tests (n={len(paired_subjects)}) ===",
          flush=True)
    for label, key_af, key_sr in [
        ("σ_dyn (D·γ)", "sigma_dyn_AF", "sigma_dyn_SR"),
        ("D (fraction productive)", "D_AF", "D_SR"),
        ("γ (mean step contraction)", "gamma_AF", "gamma_SR"),
        ("log-var(step ratio)", "log_var_AF", "log_var_SR"),
        ("lag-1 autocorr(d)", "lag1_ac_AF", "lag1_ac_SR"),
        ("σ_c (reference)", "sigma_c_AF", "sigma_c_SR"),
    ]:
        deltas = np.array([s[key_af] - s[key_sr] for s in paired_subjects])
        deltas = deltas[np.isfinite(deltas)]
        if len(deltas) < 5:
            print(f"  {label}: insufficient n", flush=True)
            continue
        try:
            w, p = wilcoxon(deltas)
            w, p = float(w), float(p)
        except Exception:
            w, p = float('nan'), float('nan')
        d = cohens_d_paired(deltas)
        n_pos = int((deltas > 0).sum())
        af_mean = float(np.mean([s[key_af] for s in paired_subjects]))
        sr_mean = float(np.mean([s[key_sr] for s in paired_subjects]))
        print(f"  {label}:  AF mean={af_mean:.4f}  SR mean={sr_mean:.4f}  "
              f"Δ={af_mean-sr_mean:+.4f}  d={d:+.3f}  W={w:.0f} p={p:.4g}  "
              f"AF>SR: {n_pos}/{len(deltas)}", flush=True)

    # Segment-level AUC
    segments = []
    for subj in subjects:
        for s in subj["segments"]:
            segments.append(s)
    print(f"\n=== Segment-level AUC (n={len(segments)} segments) ===", flush=True)
    y = np.array([1 if s["state"] == "AF" else 0 for s in segments])

    for label, key, sign in [
        ("σ_dyn", "sigma_dyn", +1),     # higher in AF expected
        ("D", "D", -1),                 # lower in AF expected (less productive moves toward attractor)
        ("γ", "gamma", +1),
        ("log_var", "log_var", +1),     # higher in AF expected
        ("|lag1_ac|", "lag1_ac", -1),   # lower autocorr in AF (more random)
        ("σ_c (sign-flipped)", "sigma_c", -1),
        ("RMSSD", "rmssd", +1),
        ("pNN50", "pnn50", +1),
        ("RR-Entropy", "rr_entropy", +1),
    ]:
        v = np.array([s[key] for s in segments], dtype=float)
        valid = np.isfinite(v) & np.isfinite(y)
        if valid.sum() < 10:
            print(f"  {label}: insufficient", flush=True)
            continue
        try:
            score = sign * v[valid]
            auc = roc_auc_score(y[valid], score)
            auc = max(auc, 1 - auc)  # report dominant direction
        except Exception:
            auc = float('nan')
        print(f"  {label:24s} AUC = {auc:.4f}", flush=True)

    # Orthogonality check
    print(f"\n=== Orthogonality of σ_dyn vs other metrics (Spearman ρ) ===",
          flush=True)
    sigma_dyn_arr = np.array([s["sigma_dyn"] for s in segments])
    for label, key in [("σ_c", "sigma_c"), ("RMSSD", "rmssd"),
                        ("pNN50", "pnn50"), ("RR-Entropy", "rr_entropy")]:
        v = np.array([s[key] for s in segments])
        valid = np.isfinite(sigma_dyn_arr) & np.isfinite(v)
        if valid.sum() > 5:
            rho, p = spearmanr(sigma_dyn_arr[valid], v[valid])
            print(f"  σ_dyn ↔ {label:11s}  ρ = {rho:+.3f}  (p={p:.3g})",
                  flush=True)

    # Save results
    out = OUT / "contraction_dyn_results.json"
    with open(out, "w") as f:
        json.dump(to_py({"paired_subjects": paired_subjects,
                          "segments": segments,
                          "n_subjects": len(subjects)}), f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
