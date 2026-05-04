"""
H_PR1 (Familie A): PR-Intervall-Variabilität-σ_c on ltafdb, AF vs SR within-subject.
H_PW1 (Familie B): P-Wellen-Power (klassisch, kein σ_c) on ltafdb, AF vs SR within-subject.

Pre-registriert in PRE_REGISTRATION_PR_PWPOWER.md.
"""
import wfdb, numpy as np, json, time
from scipy import signal as scisig
from scipy.stats import wilcoxon
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"

P_PRE_MS = 250
P_POST_MS = 80
PR_WINDOWS_BEATS = np.array([4, 8, 16, 32, 64, 128, 256])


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


def p_band_signal(x, fs):
    """Schmalerer Bandpass 1–20 Hz für P-Peak-Lokalisation."""
    sos = scisig.butter(4, [1, 20], btype="band", fs=fs, output="sos")
    return scisig.sosfiltfilt(sos, x)


def locate_p_peaks(x_pband, r_peaks, fs):
    """P-Peak via abs-Max im [R−250ms, R−80ms]-Fenster auf P-Band-gefiltertem Signal."""
    pre = int(P_PRE_MS / 1000 * fs)
    post = int(P_POST_MS / 1000 * fs)
    p_peaks = []
    for r in r_peaks:
        s = r - pre
        e = r - post
        if s < 0 or e >= len(x_pband) or e - s < 3:
            p_peaks.append(np.nan)
            continue
        win = np.abs(x_pband[s:e])
        rel = int(np.argmax(win))
        p_peaks.append(s + rel)
    return np.array(p_peaks, dtype=float)


def compute_pr_intervals(r_peaks, p_peaks, fs):
    """PR_i = (R_i − p_i) / fs in Sekunden. NaN wo p_peak ungültig."""
    valid = ~np.isnan(p_peaks)
    pr = np.full(len(r_peaks), np.nan)
    pr[valid] = (r_peaks[valid] - p_peaks[valid].astype(int)) / fs
    return pr


def compute_pr_variability_observable(pr, windows):
    """O(w) = Mean_blocks[Std(PR innerhalb w-Beat-Block)]. NaN wo zu wenig Blöcke."""
    pr_clean = pr[~np.isnan(pr)]
    n = len(pr_clean)
    O = np.full(len(windows), np.nan)
    for i, w in enumerate(windows):
        n_blocks = n // w
        if n_blocks < 2:
            continue
        blocks = pr_clean[:n_blocks * w].reshape(n_blocks, w)
        block_stds = blocks.std(axis=1, ddof=1)
        O[i] = float(block_stds.mean())
    return O


def sigma_c_protocol(O, axis_values):
    """Standard σ_c protocol auf log10(axis_values)."""
    log_s = np.log10(axis_values.astype(float))
    n = len(O)
    chi = np.full(n, np.nan)
    for i in range(1, n - 1):
        if np.isnan(O[i+1]) or np.isnan(O[i-1]): continue
        chi[i] = abs(O[i+1] - O[i-1]) / (log_s[i+1] - log_s[i-1])
    valid = ~np.isnan(chi)
    if valid.sum() < 3: return None
    interior = chi.copy()
    interior[np.isnan(interior)] = -np.inf
    peak_idx = int(np.argmax(interior))
    if not np.isfinite(interior[peak_idx]) or interior[peak_idx] < 0:
        return None
    peak_val = float(chi[peak_idx])
    others = valid.copy(); others[peak_idx] = False
    if not others.any(): return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0 or not np.isfinite(median_others):
        return {"sigma_c": float(axis_values[peak_idx]), "kappa": float('nan')}
    return {"sigma_c": float(axis_values[peak_idx]), "kappa": peak_val/median_others}


def compute_pwave_power(x, r_peaks, fs):
    """Familie B: Median über Beats von RMS(signal[R−250ms : R−80ms])."""
    pre = int(P_PRE_MS / 1000 * fs)
    post = int(P_POST_MS / 1000 * fs)
    powers = []
    for r in r_peaks:
        s = r - pre
        e = r - post
        if s < 0 or e >= len(x) or e - s < 3:
            continue
        seg = x[s:e]
        powers.append(float(np.sqrt(np.mean(seg ** 2))))
    if len(powers) < 10:
        return float('nan')
    return float(np.median(powers))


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
        results = {"AF": {"sigma_c_PR": [], "kappa_PR": [], "P_power": []},
                   "SR": {"sigma_c_PR": [], "kappa_PR": [], "P_power": []}}
        for s, e, state in af + sr:
            seg_start = s + int(30 * hdr.fs)
            sampto = seg_start + int(300 * hdr.fs)
            sig, _ = wfdb.rdsamp(record_id, sampfrom=seg_start, sampto=sampto, pn_dir=pn_dir, channels=[0])
            x = preprocess(sig.flatten(), fs=hdr.fs)
            r_peaks = detect_r_peaks(x, hdr.fs)
            if len(r_peaks) < 50: continue
            x_pband = p_band_signal(x, hdr.fs)
            p_peaks = locate_p_peaks(x_pband, r_peaks, hdr.fs)
            pr = compute_pr_intervals(r_peaks, p_peaks, hdr.fs)
            O_PR = compute_pr_variability_observable(pr, PR_WINDOWS_BEATS)
            sc_pr = sigma_c_protocol(O_PR, PR_WINDOWS_BEATS)
            ppow = compute_pwave_power(x, r_peaks, hdr.fs)
            if sc_pr is not None:
                results[state]["sigma_c_PR"].append(sc_pr["sigma_c"])
                if not np.isnan(sc_pr["kappa"]):
                    results[state]["kappa_PR"].append(sc_pr["kappa"])
            if not np.isnan(ppow):
                results[state]["P_power"].append(ppow)
        if (not results["AF"]["sigma_c_PR"] or not results["SR"]["sigma_c_PR"] or
            not results["AF"]["P_power"] or not results["SR"]["P_power"]):
            return {"id": record_id, "excluded": True, "reason": "no_valid_segments"}
        return {
            "id": record_id, "excluded": False,
            "n_AF_seg": len(af), "n_SR_seg": len(sr),
            "PR": {
                "sigma_c_AF": float(np.mean(results["AF"]["sigma_c_PR"])),
                "sigma_c_SR": float(np.mean(results["SR"]["sigma_c_PR"])),
                "kappa_AF": float(np.mean(results["AF"]["kappa_PR"])) if results["AF"]["kappa_PR"] else float('nan'),
                "kappa_SR": float(np.mean(results["SR"]["kappa_PR"])) if results["SR"]["kappa_PR"] else float('nan'),
                "delta": float(np.mean(results["AF"]["sigma_c_PR"]) - np.mean(results["SR"]["sigma_c_PR"]))
            },
            "PW": {
                "P_power_AF": float(np.mean(results["AF"]["P_power"])),
                "P_power_SR": float(np.mean(results["SR"]["P_power"])),
                "delta": float(np.mean(results["AF"]["P_power"]) - np.mean(results["SR"]["P_power"]))
            }
        }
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


def report_paired(label, deltas, threshold_d, threshold_p, alternative="two-sided"):
    deltas = np.asarray([d for d in deltas if np.isfinite(d)])
    n = len(deltas)
    if n < 3:
        print(f"  {label}: insufficient n ({n})", flush=True)
        return {"n": n, "insufficient": True}
    mean_d = float(deltas.mean())
    sd_d = float(deltas.std(ddof=1))
    cohens_d = mean_d / sd_d if sd_d > 0 else float('nan')
    try:
        w, p = wilcoxon(deltas, alternative=alternative)
        w, p = float(w), float(p)
    except Exception:
        w, p = float('nan'), float('nan')
    n_pos = int((deltas > 0).sum())
    pass_test = abs(cohens_d) >= threshold_d and p < threshold_p
    print(f"  {label}: n={n}, mean Δ={mean_d:+.4f}, SD={sd_d:.4f}, "
          f"d={cohens_d:+.3f}, Wilcoxon W={w:.1f} p={p:.4f}, dir+/-={n_pos}/{n-n_pos}, "
          f"pass(|d|≥{threshold_d}, p<{threshold_p}, {alternative}): {'JA' if pass_test else 'NEIN'}",
          flush=True)
    return {"n": n, "mean_delta": mean_d, "sd_delta": sd_d, "cohens_d": cohens_d,
            "wilcoxon_W": w, "wilcoxon_p": p, "n_pos": n_pos, "pass": pass_test,
            "alternative": alternative, "threshold_d": threshold_d, "threshold_p": threshold_p}


def main():
    pn_dir = "ltafdb"
    recs = wfdb.get_record_list(pn_dir)
    print(f"H_PR1 + H_PW1: PR-Variabilität-σ_c + P-Wave-Power, ltafdb, n={len(recs)}", flush=True)
    print(f"  PR-Window-Achse: {PR_WINDOWS_BEATS.tolist()} Beats", flush=True)
    print(f"  P-Window: [R−{P_PRE_MS}ms, R−{P_POST_MS}ms]", flush=True)
    results = []
    t0 = time.time()
    for r in recs:
        tt = time.time()
        res = analyze_subject(r, pn_dir)
        if res.get("excluded"):
            print(f"  {r}: EXCL ({res.get('reason')})", flush=True)
        else:
            print(f"  {r}: PR σ_AF={res['PR']['sigma_c_AF']:.1f}b σ_SR={res['PR']['sigma_c_SR']:.1f}b "
                  f"Δ={res['PR']['delta']:+.1f}b | "
                  f"P_pow AF={res['PW']['P_power_AF']:.4f} SR={res['PW']['P_power_SR']:.4f} "
                  f"Δ={res['PW']['delta']:+.4f} ({time.time()-tt:.0f}s)", flush=True)
        results.append(res)
    valid = [r for r in results if not r.get("excluded")]
    print(f"\nValid records: {len(valid)}/{len(results)}", flush=True)
    print("\n=== H_PR1 (PR-Variabilität-σ_c, two-sided, |d|≥0.5, p<0.01) ===", flush=True)
    pr_deltas = [r["PR"]["delta"] for r in valid]
    pr_summary = report_paired("PR σ_c (AF − SR)", pr_deltas,
                                threshold_d=0.5, threshold_p=0.01, alternative="two-sided")
    print("\n=== H_PW1 (P-Wave-Power, einseitig AF<SR, |d|≥0.8, p<0.001) ===", flush=True)
    pw_deltas = [r["PW"]["delta"] for r in valid]  # AF - SR; expect <0 → "less"
    pw_summary = report_paired("P-Power (AF − SR)", pw_deltas,
                                threshold_d=0.8, threshold_p=0.001, alternative="less")
    out = OUT / "pr_and_pwave_h1_results.json"
    with open(out, "w") as f:
        json.dump(to_py({
            "results": results,
            "summary": {"n_valid": len(valid), "H_PR1": pr_summary, "H_PW1": pw_summary}
        }), f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
