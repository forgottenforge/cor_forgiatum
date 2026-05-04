"""
H3': within-subject p vs pc paired test on AFPDB, QRS-cancelled wavelet.
Pre-registriert in PRE_REGISTRATION_H3_PRIME.md.
"""
import wfdb, numpy as np, pywt, json, time
from scipy import signal as scisig
from scipy.stats import wilcoxon
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"

# Use same wavelet config as H2 (validated)
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)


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
    ma = np.convolve(sq, np.ones(win)/win, mode='same')
    threshold = 0.4 * np.max(ma)
    if threshold <= 0: return np.array([])
    peaks, _ = scisig.find_peaks(ma, height=threshold, distance=int(0.2 * fs))
    return peaks


def median_qrs_template(x, peaks, fs, half_window_ms=200):
    half = int(half_window_ms / 1000 * fs)
    beats = []
    for p in peaks:
        if p - half < 0 or p + half >= len(x): continue
        beats.append(x[p-half:p+half])
    if len(beats) < 5: return None, half
    return np.median(np.array(beats), axis=0), half


def cancel_qrs(x, peaks, template, half):
    y = x.copy()
    for p in peaks:
        if p - half < 0 or p + half >= len(y): continue
        y[p-half:p+half] -= template
    return y


def compute_observable(x, scales, fs):
    coeffs, _ = pywt.cwt(x, scales, WAVELET, sampling_period=1.0/fs)
    return np.var(np.abs(coeffs)**2, axis=1, ddof=1)


def sigma_c_protocol(O, periods):
    log_s = np.log10(periods)
    n = len(O)
    chi = np.full(n, np.nan)
    for i in range(1, n - 1):
        chi[i] = abs(O[i+1] - O[i-1]) / (log_s[i+1] - log_s[i-1])
    valid = ~np.isnan(chi)
    if valid.sum() < 4: return None
    interior = chi.copy()
    mask = np.zeros_like(chi, dtype=bool); mask[2:-2] = valid[2:-2]
    if not mask.any(): return None
    interior[~mask] = -np.inf
    peak_idx = int(np.argmax(interior))
    peak_val = float(chi[peak_idx])
    others = valid.copy(); others[peak_idx] = False
    if not others.any(): return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0 or not np.isfinite(median_others):
        return {"sigma_c": float(periods[peak_idx]), "kappa": float('nan')}
    return {"sigma_c": float(periods[peak_idx]), "kappa": peak_val/median_others}


def analyze_segment(rec, sampfrom, sampto, pn_dir, fs):
    """Lade segment, preprocess, QRS-cancel, σ_c."""
    sig, _ = wfdb.rdsamp(rec, sampfrom=sampfrom, sampto=sampto, pn_dir=pn_dir, channels=[0])
    x = sig.flatten()
    x = preprocess(x, fs=fs)
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 50: return None
    template, half = median_qrs_template(x, peaks, fs)
    if template is None: return None
    x_canceled = cancel_qrs(x, peaks, template, half)
    scales = CENTER_FREQ * fs * PERIODS_S
    O = compute_observable(x_canceled, scales, fs)
    return sigma_c_protocol(O, PERIODS_S)


def analyze_pair(prefix, num, pn_dir):
    """Analyze p## (last 5 min) vs p##c (control 5 min)."""
    rec_main = f"{prefix}{num:02d}"
    rec_ctrl = f"{prefix}{num:02d}c"
    try:
        hdr = wfdb.rdheader(rec_main, pn_dir=pn_dir)
        fs = hdr.fs
        # Last 5 min of 30-min main record (p-onset proximity)
        five_min_samples = int(5 * 60 * fs)
        main_start = hdr.sig_len - five_min_samples
        sc_main = analyze_segment(rec_main, main_start, hdr.sig_len, pn_dir, fs)
        if sc_main is None: return None
        # Full pc-record (5 min control)
        hdr_c = wfdb.rdheader(rec_ctrl, pn_dir=pn_dir)
        sc_ctrl = analyze_segment(rec_ctrl, 0, hdr_c.sig_len, pn_dir, fs)
        if sc_ctrl is None: return None
        return {
            "id": rec_main,
            "sigma_c_main": sc_main["sigma_c"],
            "sigma_c_ctrl": sc_ctrl["sigma_c"],
            "kappa_main": sc_main["kappa"],
            "kappa_ctrl": sc_ctrl["kappa"],
            "delta": sc_main["sigma_c"] - sc_ctrl["sigma_c"],
        }
    except Exception as e:
        return {"id": rec_main, "error": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    pn_dir = "afpdb"
    print("H3': within-subject p vs pc (last 5 min main vs control 5 min) on QRS-cancelled wavelet", flush=True)
    print(f"Periods: {PERIODS_S[0]:.3f}-{PERIODS_S[-1]:.3f}s, n={len(PERIODS_S)}\n", flush=True)

    results_p = []; results_n = []
    t0 = time.time()
    # p-Patienten
    print("=== p-Patienten (pre-AF) ===", flush=True)
    for num in range(1, 51):
        tt = time.time()
        r = analyze_pair("p", num, pn_dir)
        if r and "error" not in r:
            print(f"  p{num:02d}: σ_c-main(end)={r['sigma_c_main']:.4f}s "
                  f"σ_c-ctrl={r['sigma_c_ctrl']:.4f}s Δ={r['delta']:+.4f}s "
                  f"κ_m={r['kappa_main']:.1f} κ_c={r['kappa_ctrl']:.1f}  "
                  f"({time.time()-tt:.0f}s)", flush=True)
            results_p.append(r)
        else:
            print(f"  p{num:02d}: SKIP {r}", flush=True)

    # n-Patienten (auch within-subject paired, als negative control)
    print("\n=== n-Patienten (no-AF, also paired) ===", flush=True)
    for num in range(1, 51):
        tt = time.time()
        r = analyze_pair("n", num, pn_dir)
        if r and "error" not in r:
            print(f"  n{num:02d}: σ_c-main(end)={r['sigma_c_main']:.4f}s "
                  f"σ_c-ctrl={r['sigma_c_ctrl']:.4f}s Δ={r['delta']:+.4f}s "
                  f"κ_m={r['kappa_main']:.1f} κ_c={r['kappa_ctrl']:.1f}  "
                  f"({time.time()-tt:.0f}s)", flush=True)
            results_n.append(r)
        else:
            print(f"  n{num:02d}: SKIP {r}", flush=True)

    # Statistik
    print("\n" + "=" * 70, flush=True)
    print("H3' STATISTIK", flush=True)
    print("=" * 70, flush=True)

    deltas_p = np.array([r["delta"] for r in results_p])
    deltas_n = np.array([r["delta"] for r in results_n])
    print(f"\np-Patienten Δσ_c (main_end − ctrl): n={len(deltas_p)}", flush=True)
    print(f"  mean={deltas_p.mean():+.4f}s  median={np.median(deltas_p):+.4f}s  SD={deltas_p.std(ddof=1):.4f}", flush=True)
    n_pos_p = int((deltas_p > 0).sum())
    print(f"  Direction (Δ>0?): {n_pos_p}/{len(deltas_p)}", flush=True)
    try:
        w, pp = wilcoxon(deltas_p)
        sd_p = deltas_p.std(ddof=1)
        d_p = deltas_p.mean() / sd_p if sd_p > 0 else float('nan')
        print(f"  Wilcoxon W={w:.1f}, p={pp:.4f};  Cohen's paired d={d_p:.3f}", flush=True)
    except Exception as e:
        print(f"  Wilcoxon error: {e}", flush=True)
        pp, d_p = float('nan'), float('nan')

    print(f"\nn-Patienten Δσ_c (main_end − ctrl): n={len(deltas_n)}  [Negativkontrolle]", flush=True)
    if len(deltas_n) >= 3:
        print(f"  mean={deltas_n.mean():+.4f}s  median={np.median(deltas_n):+.4f}s  SD={deltas_n.std(ddof=1):.4f}", flush=True)
        try:
            wn, pn = wilcoxon(deltas_n)
            sd_n = deltas_n.std(ddof=1)
            d_n = deltas_n.mean() / sd_n if sd_n > 0 else float('nan')
            print(f"  Wilcoxon W={wn:.1f}, p={pn:.4f};  Cohen's d={d_n:.3f}", flush=True)
        except Exception as e:
            print(f"  Wilcoxon error: {e}", flush=True)

    print(f"\nH3' (paired d ≥ 0.5 AND p < 0.01 für p-Gruppe): "
          f"{'JA' if (abs(d_p) >= 0.5 and pp < 0.01) else 'NEIN'}", flush=True)

    out = OUT / "h3_prime_results.json"
    with open(out, "w") as f:
        json.dump({"results_p": results_p, "results_n": results_n,
                    "summary": {
                        "p_n": len(deltas_p),
                        "p_mean_delta": float(deltas_p.mean()),
                        "p_wilcoxon_p": float(pp) if not np.isnan(pp) else None,
                        "p_cohens_d": float(d_p) if not np.isnan(d_p) else None,
                        "n_n": len(deltas_n),
                        "n_mean_delta": float(deltas_n.mean()) if len(deltas_n) else None,
                    }}, f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
