"""
H_P1: P-Wellen-σ_c on ltafdb, AF vs SR within-subject (validation step).
Pre-registriert in PRE_REGISTRATION_PWAVE.md.

Observable O(σ) = Var across beats of Mean(|W(σ,t)|², t ∈ P-window) per scale.
P-window: [R−250ms, R−50ms] (atriale Aktivität, vor QRS).
Skalen-Achse: 32 log-spaced Perioden 5–150 ms (P-Welle-relevant).
"""
import wfdb, numpy as np, pywt, json, time
from scipy import signal as scisig
from scipy.stats import wilcoxon
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"

FS = 128
PERIODS_S = np.logspace(np.log10(0.005), np.log10(0.150), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)
SCALES = CENTER_FREQ * FS * PERIODS_S

P_PRE_MS = 250
P_POST_MS = 50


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
    sos = scisig.butter(4, [5, 15], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    dy = np.diff(y, prepend=y[0])
    sq = dy ** 2
    win = max(int(0.15 * fs), 5)
    ma = np.convolve(sq, np.ones(win)/win, mode='same')
    threshold = 0.4 * np.max(ma)
    if threshold <= 0: return np.array([])
    peaks_raw, _ = scisig.find_peaks(ma, height=threshold, distance=int(0.2 * fs))
    return peaks_raw


def preprocess(x, fs):
    sos = scisig.butter(4, [0.5, 40], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    return (y - y.mean()) / (y.std() + 1e-12)


def compute_pwave_observable(x, peaks, scales, fs):
    """
    O(σ) = Var_beats[Mean_t(|W(σ,t)|²) für t in P-Window pro Beat]
    P-Window: [R−P_PRE_MS, R−P_POST_MS] vor jedem R-Peak.
    """
    if len(peaks) < 10:
        return None
    coeffs, _ = pywt.cwt(x, scales, WAVELET, sampling_period=1.0/fs)
    power = np.abs(coeffs) ** 2  # [n_scales, n_samples]

    p_pre = int(P_PRE_MS / 1000 * fs)
    p_post = int(P_POST_MS / 1000 * fs)

    beat_means = []
    for p in peaks:
        s = p - p_pre
        e = p - p_post
        if s < 0 or e >= power.shape[1] or e <= s:
            continue
        beat_means.append(power[:, s:e].mean(axis=1))

    if len(beat_means) < 10:
        return None
    beat_means = np.array(beat_means)
    O = beat_means.var(axis=0, ddof=1)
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
            x = preprocess(sig.flatten(), fs=hdr.fs)
            peaks = detect_r_peaks(x, hdr.fs)
            if len(peaks) < 50: continue
            O = compute_pwave_observable(x, peaks, SCALES, hdr.fs)
            if O is None: continue
            sc = sigma_c_protocol(O, PERIODS_S)
            if sc: results[state].append(sc)
        if not results["AF"] or not results["SR"]:
            return {"id": record_id, "excluded": True, "reason": "no_valid_segments"}
        sigma_AF = float(np.mean([r["sigma_c"] for r in results["AF"]]))
        sigma_SR = float(np.mean([r["sigma_c"] for r in results["SR"]]))
        kappa_AF_vals = [r["kappa"] for r in results["AF"] if not np.isnan(r["kappa"])]
        kappa_SR_vals = [r["kappa"] for r in results["SR"] if not np.isnan(r["kappa"])]
        return {"id": record_id, "excluded": False,
                "n_AF": len(results["AF"]), "n_SR": len(results["SR"]),
                "sigma_c_AF": sigma_AF,
                "sigma_c_SR": sigma_SR,
                "kappa_AF": float(np.mean(kappa_AF_vals)) if kappa_AF_vals else float('nan'),
                "kappa_SR": float(np.mean(kappa_SR_vals)) if kappa_SR_vals else float('nan'),
                "delta_sigma_c": sigma_AF - sigma_SR}
    except Exception as e:
        return {"id": record_id, "excluded": True, "reason": f"{type(e).__name__}: {str(e)[:120]}"}


def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, list): return [to_py(v) for v in o]
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray): return [to_py(v) for v in o.tolist()]
    return o


def main():
    pn_dir = "ltafdb"
    recs = wfdb.get_record_list(pn_dir)
    print(f"H_P1: P-Wellen-σ_c, ltafdb AF vs SR, n={len(recs)} records", flush=True)
    print(f"  P-Window: [R−{P_PRE_MS}ms, R−{P_POST_MS}ms]", flush=True)
    print(f"  Perioden: {PERIODS_S[0]*1000:.1f}–{PERIODS_S[-1]*1000:.1f} ms ({len(PERIODS_S)} log-spaced)", flush=True)
    results = []
    t0 = time.time()
    for r in recs:
        tt = time.time()
        res = analyze_subject(r, pn_dir)
        if res.get("excluded"):
            print(f"  {r}: EXCL ({res.get('reason')})", flush=True)
        else:
            print(f"  {r}: σ_AF={res['sigma_c_AF']*1000:.1f}ms σ_SR={res['sigma_c_SR']*1000:.1f}ms "
                  f"Δ={res['delta_sigma_c']*1000:+.1f}ms κ_AF={res['kappa_AF']:.2f} κ_SR={res['kappa_SR']:.2f} "
                  f"({time.time()-tt:.0f}s)", flush=True)
        results.append(res)
    valid = [r for r in results if not r.get("excluded")]
    summary = {"n_valid": len(valid)}
    if len(valid) >= 3:
        deltas = np.array([r["delta_sigma_c"] for r in valid])
        n = len(deltas)
        mean_d = float(deltas.mean())
        sd_d = float(deltas.std(ddof=1))
        cohens_d = mean_d / sd_d if sd_d > 0 else float('nan')
        try:
            w, p = wilcoxon(deltas)
            w, p = float(w), float(p)
        except Exception:
            w, p = float('nan'), float('nan')
        n_pos = int((deltas > 0).sum())
        print(f"\nValid: {n}/{len(results)}", flush=True)
        print(f"Mean Δσ_c (AF − SR): {mean_d*1000:+.2f}ms  SD: {sd_d*1000:.2f}ms", flush=True)
        print(f"Direction (AF > SR): {n_pos}/{n}", flush=True)
        print(f"Wilcoxon paired: W={w:.1f}, p={p:.4f}", flush=True)
        print(f"Cohen's paired d: {cohens_d:.3f}", flush=True)
        print(f"\nH_P1 (|d| ≥ 0.5 AND p < 0.01): "
              f"{'JA' if (abs(cohens_d) >= 0.5 and p < 0.01) else 'NEIN'}", flush=True)
        summary.update({"mean_delta_s": mean_d, "sd_delta_s": sd_d,
                        "wilcoxon_p": p, "cohens_d": cohens_d, "n_pos": n_pos, "n": n})
    out = OUT / "p_wave_h_p1_results.json"
    with open(out, "w") as f:
        json.dump(to_py({"results": results, "summary": summary}), f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
