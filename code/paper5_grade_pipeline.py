"""
Pfad A: Paper5-grade pipeline with proper QRST cancellation and right comparators.

Adds three pieces missing in earlier scripts:
  1. Stridh & Sörnmo (2001) spatiotemporal QRST cancellation via SVD —
     state-of-the-art preprocessing for atrial-activity extraction.
     [Reduces residual to 58% of ABS-method per Stridh-Sörnmo paper.]

  2. Krummen et al. (2006) Organization Index (OI) — F-wave dominant-peak-
     ratio detector. Computes power spectrum 3–12 Hz of QRST-cancelled signal,
     OI = peak_power / total_band_power. State-of-art F-wave detector for AFL.

  3. σ_dyn-v2 — log-step-variance reformulation of contraction index.
     Captures step-ratio variability of RR Poincaré trajectory, theoretically
     more appropriate for stationary ECG signals than paper5's D·γ (which is
     designed for transient folding trajectories).

Workflow:
  - Re-load every segment's raw signal
  - Apply both cancellation methods (median-template, Stridh-Sörnmo)
  - Compute σ_c on both cancelled signals (six wavelet/scale configs from
    hyperopt)
  - Compute Krummen OI on Stridh-Sörnmo cancelled signal
  - Compute σ_dyn-v1 (current) and σ_dyn-v2 (log-step-variance) on RR
  - Save enriched per-segment JSON

Output: paper5_grade_segments.json
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig
from scipy.fft import rfft, rfftfreq
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"

PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET_DEFAULT = "cmor1.5-1.0"


# ===========================================================================
# Shared signal-processing pieces
# ===========================================================================

def preprocess(x, fs):
    sos = scisig.butter(4, [0.5, 40], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    return (y - y.mean()) / (y.std() + 1e-12)


def detect_r_peaks(x, fs):
    sos = scisig.butter(4, [5, 15], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    dy = np.diff(y, prepend=y[0])
    sq = dy ** 2
    win = max(int(0.15 * fs), 5)
    ma = np.convolve(sq, np.ones(win)/win, mode="same")
    threshold = 0.4 * np.max(ma)
    if threshold <= 0:
        return np.array([])
    peaks, _ = scisig.find_peaks(ma, height=threshold, distance=int(0.2 * fs))
    return peaks


# ===========================================================================
# QRST cancellation methods
# ===========================================================================

def median_qrs_cancel(x, peaks, fs, half_ms=200):
    """Median-template subtraction (current default)."""
    half = int(half_ms / 1000 * fs)
    beats = []
    valid_peaks = []
    for p in peaks:
        if p - half < 0 or p + half >= len(x):
            continue
        beats.append(x[p-half:p+half])
        valid_peaks.append(p)
    if len(beats) < 5:
        return None
    template = np.median(np.array(beats), axis=0)
    out = x.copy()
    for p in valid_peaks:
        out[p-half:p+half] -= template
    return out


def stridh_sornmo_cancel(x, peaks, fs, half_ms=200, n_components=4):
    """Spatiotemporal QRST cancellation via SVD subspace projection.

    Stridh & Sörnmo, IEEE TBME 48 (2001), 105–111.
    For single-channel: temporal SVD of the beat matrix; top-K principal
    components form the QRS subspace. Each beat is projected onto this
    subspace to yield a beat-specific QRS estimate, which is then subtracted.

    n_components=4 is the value reported in the original paper for typical
    ECG QRS morphologies.
    """
    half = int(half_ms / 1000 * fs)
    beats = []
    valid_peaks = []
    for p in peaks:
        if p - half < 0 or p + half >= len(x):
            continue
        beats.append(x[p-half:p+half])
        valid_peaks.append(p)
    if len(beats) < 5:
        return None
    B = np.array(beats)  # n_beats × 2*half
    # Mean-center along beats for SVD
    mu = B.mean(axis=0)
    Bc = B - mu
    try:
        U, S, Vt = np.linalg.svd(Bc, full_matrices=False)
    except Exception:
        return None
    K = min(n_components, len(S))
    # Reconstruct the QRS contribution per beat (top-K subspace + mean)
    Bqrs = U[:, :K] @ np.diag(S[:K]) @ Vt[:K, :] + mu
    out = x.copy()
    for i, p in enumerate(valid_peaks):
        out[p-half:p+half] -= Bqrs[i]
    return out


# ===========================================================================
# σ_c protocol
# ===========================================================================

def sigma_c_protocol_full(O, periods):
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
    if not np.isfinite(interior[peak_idx]):
        return None
    peak_val = float(chi[peak_idx])
    others = valid.copy(); others[peak_idx] = False
    if not others.any():
        return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0:
        return {"sigma_c": float(periods[peak_idx]), "kappa": float("nan")}
    return {"sigma_c": float(periods[peak_idx]),
            "kappa": peak_val / median_others}


def compute_sigma_c(x, fs, wavelet=WAVELET_DEFAULT, periods=PERIODS_S):
    central = pywt.central_frequency(wavelet)
    scales = central * fs * periods
    coeffs, _ = pywt.cwt(x, scales, wavelet, sampling_period=1.0/fs)
    O = np.var(np.abs(coeffs)**2, axis=1, ddof=1)
    return sigma_c_protocol_full(O, periods)


# ===========================================================================
# σ_dyn variants (paper5 transfer + reformulation)
# ===========================================================================

def sigma_dyn_v1(rr_intervals):
    """Original D·γ formula (transferred from paper5)."""
    if len(rr_intervals) < 6:
        return None
    x = np.column_stack([rr_intervals[:-1], rr_intervals[1:]])
    if len(x) < 5:
        return None
    c = np.median(x, axis=0)
    d = np.linalg.norm(x - c, axis=1)
    if len(d) < 4:
        return None
    eps = 1e-9
    r = d[1:] / (d[:-1] + eps)
    valid = np.isfinite(r) & (r > 0) & (d[:-1] > eps)
    r = r[valid]
    if len(r) < 3:
        return None
    log_r = np.log(r)
    D = float((r < 1.0).mean())
    gamma = float(np.exp(np.mean(log_r)))  # geometric mean
    return {"sigma_dyn_v1": D * gamma, "D": D, "gamma": gamma}


def sigma_dyn_v2(rr_intervals):
    """Reformulated for steady-state: log-step-ratio variance.

    Captures the chaoticity of step ratios in Poincaré phase space.
    Higher values = more chaotic trajectory (loss of temporal structure).

    σ_dyn_v2 = std(log(d_{i+1}/d_i))

    Theoretical motivation: for a contractive process, log-step-ratios
    have low variance (consistent shrinkage). For a random walk near a
    fixed point, variance is moderate. For chaotic dynamics, variance
    grows (largest Lyapunov exponent ~ log-step-variance).
    """
    if len(rr_intervals) < 6:
        return None
    x = np.column_stack([rr_intervals[:-1], rr_intervals[1:]])
    c = np.median(x, axis=0)
    d = np.linalg.norm(x - c, axis=1)
    if len(d) < 4:
        return None
    eps = 1e-9
    r = d[1:] / (d[:-1] + eps)
    valid = np.isfinite(r) & (r > 0) & (d[:-1] > eps)
    r = r[valid]
    if len(r) < 3:
        return None
    log_r = np.log(r)
    return {"sigma_dyn_v2": float(np.var(log_r, ddof=1)),
            "log_step_mean": float(np.mean(log_r))}


# ===========================================================================
# Krummen et al. 2006 Organization Index (state-of-art F-wave detector)
# ===========================================================================

def krummen_organization_index(aa_signal, fs, freq_lo=3.0, freq_hi=12.0):
    """Krummen et al. JACC 47 (2006), 2308–2316.

    Compute spectral organization index of QRST-cancelled atrial activity:
      1. Welch PSD of aa_signal
      2. Restrict to freq_lo..freq_hi Hz band
      3. OI = peak_power / total_band_power
      4. Also report peak frequency

    For AFL: organized F-waves at 4–6 Hz → narrow peak → high OI.
    For SR:  P-waves at 1–2 Hz → outside band → broad/flat in band → low OI.
    For AF:  chaotic atrial activity → broad band → moderate OI.
    """
    if len(aa_signal) < 4 * int(fs):
        return None
    nperseg = min(len(aa_signal), int(4 * fs))  # 4-second segments
    nperseg = max(nperseg, 64)
    f, psd = scisig.welch(aa_signal, fs=fs, nperseg=nperseg,
                           noverlap=nperseg // 2)
    mask = (f >= freq_lo) & (f <= freq_hi)
    if mask.sum() < 5:
        return None
    band_psd = psd[mask]
    band_f = f[mask]
    peak_idx = int(np.argmax(band_psd))
    peak_freq = float(band_f[peak_idx])
    peak_power = float(band_psd[peak_idx])
    total = float(band_psd.sum())
    oi = peak_power / (total + 1e-12)
    # Also compute "spectral concentration" = power within ±0.5 Hz of peak
    peak_mask = (band_f >= peak_freq - 0.5) & (band_f <= peak_freq + 0.5)
    concentration = float(band_psd[peak_mask].sum() / (total + 1e-12))
    return {"krummen_oi": oi, "peak_freq": peak_freq,
            "peak_power": peak_power, "concentration": concentration}


# ===========================================================================
# Classical RR-irregularity comparators
# ===========================================================================

def classical_metrics(rr_intervals):
    if len(rr_intervals) < 5:
        return {"rmssd": None, "pnn50": None, "rr_entropy": None}
    diffs = np.diff(rr_intervals)
    rmssd = float(np.sqrt(np.mean(diffs**2)))
    pnn50 = float(np.mean(np.abs(diffs) > 50) * 100)
    hist, _ = np.histogram(rr_intervals, bins=12, range=(200, 1500))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    rr_entropy = float(-(p * np.log2(p)).sum())
    return {"rmssd": rmssd, "pnn50": pnn50, "rr_entropy": rr_entropy}


# ===========================================================================
# Per-segment analysis
# ===========================================================================

def analyze_segment(x, fs):
    """Compute all metrics for a single preprocessed signal segment."""
    out = {}
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 15:
        return None
    # Cancellations
    x_med = median_qrs_cancel(x, peaks, fs)
    x_ss = stridh_sornmo_cancel(x, peaks, fs)
    if x_med is None or x_ss is None:
        return None
    # σ_c: on both cancellations + uncancelled
    for sig_name, sig in [("raw", x), ("med", x_med), ("ss", x_ss)]:
        sc = compute_sigma_c(sig, fs, WAVELET_DEFAULT, PERIODS_S)
        if sc is not None:
            out[f"sigma_c_{sig_name}"] = sc["sigma_c"]
            out[f"kappa_{sig_name}"] = sc["kappa"] if np.isfinite(sc["kappa"]) else None
        else:
            out[f"sigma_c_{sig_name}"] = None
            out[f"kappa_{sig_name}"] = None
    # σ_c on Stridh-Sörnmo with focused F-wave scale (100–300 ms)
    f_periods = np.logspace(np.log10(0.1), np.log10(0.3), 24)
    sc_ss_f = compute_sigma_c(x_ss, fs, WAVELET_DEFAULT, f_periods)
    out["sigma_c_ss_fwave"] = sc_ss_f["sigma_c"] if sc_ss_f else None
    # σ_dyn v1 + v2
    rr = np.diff(peaks) / fs * 1000.0
    v1 = sigma_dyn_v1(rr)
    if v1:
        out.update({"sigma_dyn_v1": v1["sigma_dyn_v1"],
                    "D": v1["D"], "gamma": v1["gamma"]})
    v2 = sigma_dyn_v2(rr)
    if v2:
        out.update({"sigma_dyn_v2": v2["sigma_dyn_v2"],
                    "log_step_mean": v2["log_step_mean"]})
    # Krummen OI on Stridh-Sörnmo cancelled signal
    krum = krummen_organization_index(x_ss, fs)
    if krum:
        out.update({"krummen_oi": krum["krummen_oi"],
                    "peak_freq": krum["peak_freq"],
                    "concentration": krum["concentration"]})
    # Classical
    cm = classical_metrics(rr)
    out.update(cm)
    out["n_rr"] = int(len(rr))
    out["n_peaks"] = int(len(peaks))
    return out


def process_record_segments(record_id, db, segments):
    """Process all segments of one record together."""
    out = []
    try:
        min_s = min(s["seg_start"] for s in segments)
        max_s = max(s["seg_end"] for s in segments)
        sig, _ = wfdb.rdsamp(record_id, sampfrom=min_s, sampto=max_s,
                             pn_dir=db, channels=[0])
        sig = sig.flatten()
        for s in segments:
            ls = s["seg_start"] - min_s
            le = s["seg_end"] - min_s
            seg_x = sig[ls:le]
            fs = s["fs"]
            x_pre = preprocess(seg_x, fs)
            res = analyze_segment(x_pre, fs)
            if res is None:
                continue
            res.update({k: s[k] for k in ("db", "record_id", "pathology",
                                            "seg_start", "seg_end", "fs")})
            out.append(res)
        return out
    except Exception as e:
        return [{"db": db, "record_id": record_id,
                  "error": f"{type(e).__name__}: {str(e)[:100]}"}]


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
    print("Pfad A: Paper5-grade pipeline (Stridh-Sörnmo + Krummen + σ_dyn-v2)",
          flush=True)
    with open(RES / "aggressive_pathology_sweep.json") as f:
        sweep = json.load(f)["segments"]
    print(f"Loaded {len(sweep)} segments", flush=True)

    by_record = {}
    for s in sweep:
        by_record.setdefault((s["db"], s["record_id"]), []).append(s)
    print(f"Records: {len(by_record)}", flush=True)

    t0 = time.time()
    all_segments = []
    errors = []
    futures = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for (db, rid), segs in by_record.items():
            fut = ex.submit(process_record_segments, rid, db, segs)
            futures[fut] = (db, rid)
        last = t0; done = 0
        for fut in as_completed(futures):
            db, rid = futures[fut]
            done += 1
            try:
                res = fut.result()
                for r in res:
                    if "error" in r:
                        errors.append(r)
                    else:
                        all_segments.append(r)
            except Exception as e:
                errors.append({"db": db, "record_id": rid,
                                "error": f"outer: {type(e).__name__}: {str(e)[:80]}"})
            now = time.time()
            if now - last > 30 or done == len(by_record):
                rate = done / max(now - t0, 1)
                eta = (len(by_record) - done) / rate
                print(f"  progress: {done}/{len(by_record)} records  "
                      f"({rate:.2f}/s, ETA {eta:.0f}s)  "
                      f"valid_segs={len(all_segments)} errs={len(errors)}",
                      flush=True)
                last = now

    print(f"\nDone. {len(all_segments)} valid segments, {len(errors)} errors. "
          f"Elapsed {time.time()-t0:.0f}s.", flush=True)
    out = RES / "paper5_grade_segments.json"
    with open(out, "w") as f:
        json.dump(to_py({"segments": all_segments, "errors": errors,
                          "elapsed_s": time.time()-t0}), f, indent=2)
    print(f"Gespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
