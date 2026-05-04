"""
H2: QRS-cancelled wavelet σ_c on ltafdb, AF vs SR within-subject.
Pre-registriert in PRE_REGISTRATION_H2_H3.md.
"""
import wfdb, numpy as np, pywt, json, time
from scipy import signal as scisig
from scipy.stats import wilcoxon
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"

FS = 128
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)
SCALES = CENTER_FREQ * FS * PERIODS_S


def find_episodes(rhythm_changes, sample_max, fs, min_duration_s=300):
    eps = []
    if not rhythm_changes: return eps
    rc = sorted(rhythm_changes, key=lambda x: x[0])
    for i, (s, r) in enumerate(rc):
        e = rc[i+1][0] if i+1 < len(rc) else sample_max
        if (e - s) / fs < min_duration_s: continue
        if "AFIB" in r: eps.append((s, e, "AF"))
        elif r in ["(N", "N"]: eps.append((s, e, "SR"))
    return eps


def detect_r_peaks(x, fs):
    """Simple Pan-Tompkins-style: bandpass 5-15 Hz, derivative, square, MA, threshold."""
    sos = scisig.butter(4, [5, 15], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    dy = np.diff(y, prepend=y[0])
    sq = dy ** 2
    win = max(int(0.15 * fs), 5)
    ma = np.convolve(sq, np.ones(win)/win, mode='same')
    # Adaptive threshold: 50 % of running max
    threshold = 0.4 * np.max(ma)
    if threshold <= 0: return np.array([])
    # Detect peaks above threshold with refractory period 200 ms
    peaks_raw, _ = scisig.find_peaks(ma, height=threshold, distance=int(0.2 * fs))
    return peaks_raw


def median_qrs_template(x, peaks, fs, half_window_ms=200):
    """Compute median beat aligned to R-peaks."""
    half = int(half_window_ms / 1000 * fs)
    beats = []
    for p in peaks:
        if p - half < 0 or p + half >= len(x): continue
        beats.append(x[p-half:p+half])
    if len(beats) < 5: return None, half
    beats = np.array(beats)
    template = np.median(beats, axis=0)
    return template, half


def cancel_qrs(x, peaks, template, half):
    """Subtract median QRS template at each R-peak."""
    y = x.copy()
    for p in peaks:
        if p - half < 0 or p + half >= len(y): continue
        y[p-half:p+half] -= template
    return y


def compute_observable(x, scales, fs=128):
    coeffs, _ = pywt.cwt(x, scales, WAVELET, sampling_period=1.0/fs)
    power = np.abs(coeffs) ** 2
    O = np.var(power, axis=1, ddof=1)
    return O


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


def preprocess(x, fs=128):
    sos = scisig.butter(4, [0.5, 40], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    return (y - y.mean()) / (y.std() + 1e-12)


def analyze_subject(record_id, pn_dir, max_segments=3):
    try:
        hdr = wfdb.rdheader(record_id, pn_dir=pn_dir)
        ann = wfdb.rdann(record_id, "atr", pn_dir=pn_dir)
        rc = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
               if ann.aux_note[i] and ann.aux_note[i].strip()]
        eps = find_episodes(rc, hdr.sig_len, hdr.fs, 300)
        af = [e for e in eps if e[2] == "AF"][:max_segments]
        sr = [e for e in eps if e[2] == "SR"][:max_segments]
        if not af or not sr:
            return {"id": record_id, "excluded": True, "reason": "no_eligible_episodes"}
        results = {"AF": [], "SR": []}
        for s, e, state in af + sr:
            seg_start = s + int(30 * hdr.fs)
            sampto = seg_start + int(300 * hdr.fs)
            sig, _ = wfdb.rdsamp(record_id, sampfrom=seg_start, sampto=sampto, pn_dir=pn_dir, channels=[0])
            x = sig.flatten()
            x = preprocess(x, fs=hdr.fs)
            # QRS detection + cancellation
            peaks = detect_r_peaks(x, hdr.fs)
            if len(peaks) < 50: continue  # zu wenig Beats
            template, half = median_qrs_template(x, peaks, hdr.fs)
            if template is None: continue
            x_canceled = cancel_qrs(x, peaks, template, half)
            # σ_c on cancelled signal
            O = compute_observable(x_canceled, SCALES, fs=hdr.fs)
            sc = sigma_c_protocol(O, PERIODS_S)
            if sc: results[state].append(sc)
        if not results["AF"] or not results["SR"]:
            return {"id": record_id, "excluded": True, "reason": "no_valid_segments"}
        return {"id": record_id, "excluded": False,
                "n_AF": len(results["AF"]), "n_SR": len(results["SR"]),
                "sigma_c_AF": float(np.mean([r["sigma_c"] for r in results["AF"]])),
                "sigma_c_SR": float(np.mean([r["sigma_c"] for r in results["SR"]])),
                "kappa_AF": float(np.mean([r["kappa"] for r in results["AF"] if not np.isnan(r["kappa"])])),
                "kappa_SR": float(np.mean([r["kappa"] for r in results["SR"] if not np.isnan(r["kappa"])])),
                "delta_sigma_c": float(np.mean([r["sigma_c"] for r in results["AF"]]) - np.mean([r["sigma_c"] for r in results["SR"]]))}
    except Exception as e:
        return {"id": record_id, "excluded": True, "reason": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    pn_dir = "ltafdb"
    recs = wfdb.get_record_list(pn_dir)
    print(f"H2: QRS-cancelled wavelet σ_c, ltafdb, n={len(recs)}", flush=True)
    results = []
    t0 = time.time()
    for r in recs:
        tt = time.time()
        res = analyze_subject(r, pn_dir)
        if res.get("excluded"):
            print(f"  {r}: EXCL ({res.get('reason')})", flush=True)
        else:
            print(f"  {r}: σ_c_AF={res['sigma_c_AF']:.4f}s σ_c_SR={res['sigma_c_SR']:.4f}s "
                  f"Δ={res['delta_sigma_c']:+.4f}s κ_AF={res['kappa_AF']:.2f} κ_SR={res['kappa_SR']:.2f} "
                  f"({time.time()-tt:.0f}s)", flush=True)
        results.append(res)
    valid = [r for r in results if not r.get("excluded")]
    if len(valid) >= 3:
        deltas = np.array([r["delta_sigma_c"] for r in valid])
        n = len(deltas)
        mean_d = float(deltas.mean())
        sd_d = float(deltas.std(ddof=1))
        cohens_d = mean_d / sd_d if sd_d > 0 else float('nan')
        try:
            w, p = wilcoxon(deltas)
        except Exception:
            w, p = float('nan'), float('nan')
        n_pos = int((deltas > 0).sum())
        print(f"\nValid: {n}/{len(results)}", flush=True)
        print(f"Mean Δσ_c: {mean_d:+.4f}s  SD: {sd_d:.4f}", flush=True)
        print(f"Direction (AF > SR?): {n_pos}/{n}", flush=True)
        print(f"Wilcoxon paired: W={w:.1f}, p={p:.4f}", flush=True)
        print(f"Cohen's paired d: {cohens_d:.3f}", flush=True)
        print(f"\nH2 (paired d ≥ 0.5 AND p < 0.01): "
              f"{'JA' if (abs(cohens_d) >= 0.5 and p < 0.01) else 'NEIN'}", flush=True)
    out = OUT / "h2_results.json"
    with open(out, "w") as f:
        json.dump({"results": results,
                    "summary": {"n_valid": len(valid),
                                "mean_delta": mean_d if len(valid) >= 3 else None,
                                "wilcoxon_p": float(p) if len(valid) >= 3 else None,
                                "cohens_d": cohens_d if len(valid) >= 3 else None}}, f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
