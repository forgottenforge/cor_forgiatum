"""
H_PR2: PR-Variabilität-σ_c on afpdb pc-records (p-patient SR) vs nc-records (n-patient SR).
Between-subject MWU. Pre-registriert in PRE_REGISTRATION_PR_PWPOWER.md.

Hypothese: subklinisches atriales Substrat (atriale Kardiomyopathie) bei p-Patienten
manifestiert sich in PR-Variabilitäts-σ_c auch im SR — d.h. selbst wenn aktuell
kein AF läuft, ist die AV-Konduktions-Skalen-Struktur anders als bei n-Patienten.
"""
import wfdb, numpy as np, json, time
from scipy import signal as scisig
from scipy.stats import mannwhitneyu
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"

P_PRE_MS = 250
P_POST_MS = 80
PR_WINDOWS_BEATS = np.array([4, 8, 16, 32, 64, 128, 256])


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
    sos = scisig.butter(4, [1, 20], btype="band", fs=fs, output="sos")
    return scisig.sosfiltfilt(sos, x)


def locate_p_peaks(x_pband, r_peaks, fs):
    pre = int(P_PRE_MS / 1000 * fs)
    post = int(P_POST_MS / 1000 * fs)
    p_peaks = []
    for r in r_peaks:
        s = r - pre; e = r - post
        if s < 0 or e >= len(x_pband) or e - s < 3:
            p_peaks.append(np.nan); continue
        win = np.abs(x_pband[s:e])
        rel = int(np.argmax(win))
        p_peaks.append(s + rel)
    return np.array(p_peaks, dtype=float)


def compute_pr_intervals(r_peaks, p_peaks, fs):
    valid = ~np.isnan(p_peaks)
    pr = np.full(len(r_peaks), np.nan)
    pr[valid] = (r_peaks[valid] - p_peaks[valid].astype(int)) / fs
    return pr


def compute_pr_variability_observable(pr, windows):
    pr_clean = pr[~np.isnan(pr)]
    n = len(pr_clean)
    O = np.full(len(windows), np.nan)
    for i, w in enumerate(windows):
        n_blocks = n // w
        if n_blocks < 2: continue
        blocks = pr_clean[:n_blocks * w].reshape(n_blocks, w)
        O[i] = float(blocks.std(axis=1, ddof=1).mean())
    return O


def sigma_c_protocol(O, axis_values):
    log_s = np.log10(axis_values.astype(float))
    n = len(O); chi = np.full(n, np.nan)
    for i in range(1, n - 1):
        if np.isnan(O[i+1]) or np.isnan(O[i-1]): continue
        chi[i] = abs(O[i+1] - O[i-1]) / (log_s[i+1] - log_s[i-1])
    valid = ~np.isnan(chi)
    if valid.sum() < 3: return None
    interior = chi.copy(); interior[np.isnan(interior)] = -np.inf
    peak_idx = int(np.argmax(interior))
    if not np.isfinite(interior[peak_idx]) or interior[peak_idx] < 0: return None
    peak_val = float(chi[peak_idx])
    others = valid.copy(); others[peak_idx] = False
    if not others.any(): return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0 or not np.isfinite(median_others):
        return {"sigma_c": float(axis_values[peak_idx]), "kappa": float('nan')}
    return {"sigma_c": float(axis_values[peak_idx]), "kappa": peak_val/median_others}


def analyze_record(rec, pn_dir):
    try:
        hdr = wfdb.rdheader(rec, pn_dir=pn_dir)
        fs = hdr.fs
        sig, _ = wfdb.rdsamp(rec, sampfrom=0, sampto=hdr.sig_len, pn_dir=pn_dir, channels=[0])
        x = preprocess(sig.flatten(), fs=fs)
        r_peaks = detect_r_peaks(x, fs)
        if len(r_peaks) < 50: return {"id": rec, "error": "too_few_R_peaks"}
        x_pband = p_band_signal(x, fs)
        p_peaks = locate_p_peaks(x_pband, r_peaks, fs)
        pr = compute_pr_intervals(r_peaks, p_peaks, fs)
        O_PR = compute_pr_variability_observable(pr, PR_WINDOWS_BEATS)
        sc = sigma_c_protocol(O_PR, PR_WINDOWS_BEATS)
        if sc is None: return {"id": rec, "error": "no_sigma_c"}
        return {"id": rec, "sigma_c": sc["sigma_c"], "kappa": sc["kappa"], "n_beats": int(len(r_peaks))}
    except Exception as e:
        return {"id": rec, "error": f"{type(e).__name__}: {str(e)[:120]}"}


def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, list): return [to_py(v) for v in o]
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray): return [to_py(v) for v in o.tolist()]
    return o


def main():
    pn_dir = "afpdb"
    print("H_PR2: PR-Variabilität-σ_c, afpdb between-subject p-control SR vs n-control SR", flush=True)
    print(f"  PR-Window-Achse: {PR_WINDOWS_BEATS.tolist()} Beats", flush=True)
    print(f"  Records: pc01..pc50 vs nc01..nc50\n", flush=True)
    t0 = time.time()
    pc_results, nc_results = [], []
    print("=== p-Kontrollen (p##c, SR-Phase eines AF-Patienten) ===", flush=True)
    for num in range(1, 51):
        rec = f"p{num:02d}c"
        tt = time.time()
        res = analyze_record(rec, pn_dir)
        if "error" in res:
            print(f"  {rec}: SKIP ({res['error']})", flush=True)
        else:
            print(f"  {rec}: σ_c={res['sigma_c']:.1f}b κ={res['kappa']:.2f} (n_beats={res['n_beats']}, {time.time()-tt:.0f}s)", flush=True)
            pc_results.append(res)
    print("\n=== n-Kontrollen (n##c, SR-Phase eines Nicht-AF-Patienten) ===", flush=True)
    for num in range(1, 51):
        rec = f"n{num:02d}c"
        tt = time.time()
        res = analyze_record(rec, pn_dir)
        if "error" in res:
            print(f"  {rec}: SKIP ({res['error']})", flush=True)
        else:
            print(f"  {rec}: σ_c={res['sigma_c']:.1f}b κ={res['kappa']:.2f} (n_beats={res['n_beats']}, {time.time()-tt:.0f}s)", flush=True)
            nc_results.append(res)
    print("\n" + "=" * 70, flush=True)
    print("H_PR2 STATISTIK (between-subject MWU)", flush=True)
    print("=" * 70, flush=True)
    pc_sigma = np.array([r["sigma_c"] for r in pc_results])
    nc_sigma = np.array([r["sigma_c"] for r in nc_results])
    summary = {"n_pc": int(len(pc_sigma)), "n_nc": int(len(nc_sigma))}
    if len(pc_sigma) >= 5 and len(nc_sigma) >= 5:
        m_p, m_n = float(pc_sigma.mean()), float(nc_sigma.mean())
        sd_p, sd_n = float(pc_sigma.std(ddof=1)), float(nc_sigma.std(ddof=1))
        sd_pooled = float(np.sqrt(((len(pc_sigma)-1)*sd_p**2 + (len(nc_sigma)-1)*sd_n**2) / (len(pc_sigma)+len(nc_sigma)-2)))
        cohens_d = (m_p - m_n) / sd_pooled if sd_pooled > 0 else float('nan')
        try:
            U, pval = mannwhitneyu(pc_sigma, nc_sigma, alternative="two-sided")
            U, pval = float(U), float(pval)
        except Exception:
            U, pval = float('nan'), float('nan')
        print(f"\n  pc (p-control SR): n={len(pc_sigma)}, mean σ_c={m_p:.2f}b, SD={sd_p:.2f}", flush=True)
        print(f"  nc (n-control SR): n={len(nc_sigma)}, mean σ_c={m_n:.2f}b, SD={sd_n:.2f}", flush=True)
        print(f"  Mean diff (pc − nc): {m_p-m_n:+.2f}b", flush=True)
        print(f"  Cohen's d (pooled): {cohens_d:+.3f}", flush=True)
        print(f"  Mann-Whitney U={U:.1f}, p={pval:.4f}", flush=True)
        passed = abs(cohens_d) >= 0.3 and pval < 0.05
        print(f"\n  H_PR2 (|d| ≥ 0.3 AND p < 0.05, two-sided): {'JA' if passed else 'NEIN'}", flush=True)
        summary.update({
            "mean_pc": m_p, "mean_nc": m_n, "mean_diff": m_p-m_n,
            "sd_pc": sd_p, "sd_nc": sd_n,
            "cohens_d": cohens_d, "mwu_U": U, "mwu_p": pval, "pass": passed
        })
    else:
        print(f"\n  insufficient data (pc={len(pc_sigma)}, nc={len(nc_sigma)})", flush=True)
        summary["insufficient"] = True
    out = OUT / "h_pr2_afpdb_results.json"
    with open(out, "w") as f:
        json.dump(to_py({"pc": pc_results, "nc": nc_results, "summary": summary}), f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
