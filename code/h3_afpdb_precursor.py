"""
H3: σ_c temporaler Precursor in afpdb.
Pre-registriert in PRE_REGISTRATION_H2_H3.md.

afpdb-Struktur:
  n## = no-AF Patient (Kontrolle)
  p## = pre-AF Patient (Aufzeichnung endet bei AF-Onset)
"""
import wfdb, numpy as np, pywt, json, time
from scipy import signal as scisig
from scipy.stats import mannwhitneyu, spearmanr
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"

FS = 128
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)
SCALES = CENTER_FREQ * FS * PERIODS_S


def preprocess(x, fs=128):
    sos = scisig.butter(4, [0.5, 40], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    return (y - y.mean()) / (y.std() + 1e-12)


def compute_observable(x, scales, fs=128):
    coeffs, _ = pywt.cwt(x, scales, WAVELET, sampling_period=1.0/fs)
    power = np.abs(coeffs) ** 2
    return np.var(power, axis=1, ddof=1)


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


def analyze_record(rec, pn_dir, n_windows=11, win_minutes=5):
    """Sliding window: 11 5-min windows, stride 2.5 min, covering 30 min."""
    try:
        sig, fields = wfdb.rdsamp(rec, pn_dir=pn_dir, channels=[0])
        x = sig.flatten()
        fs = fields["fs"]
        x = preprocess(x, fs=fs)
        win_samples = int(win_minutes * 60 * fs)
        if len(x) < win_samples: return None
        starts = np.linspace(0, len(x) - win_samples, n_windows).astype(int)
        sigma_c_traj = []
        kappa_traj = []
        for s in starts:
            seg = x[s:s+win_samples]
            O = compute_observable(seg, SCALES, fs=fs)
            sc = sigma_c_protocol(O, PERIODS_S)
            if sc is None:
                sigma_c_traj.append(np.nan); kappa_traj.append(np.nan); continue
            sigma_c_traj.append(sc["sigma_c"])
            kappa_traj.append(sc["kappa"])
        # Bewege time-axis: 0 = Anfang, 1 = Ende
        t = np.linspace(0, 1, n_windows)
        valid_mask = ~np.isnan(sigma_c_traj)
        sc_arr = np.array(sigma_c_traj)
        if valid_mask.sum() < 5: return None
        # Spearman: korreliert sigma_c mit Position?
        rho, p_sp = spearmanr(t[valid_mask], sc_arr[valid_mask])
        return {"id": rec, "sigma_c_trajectory": sigma_c_traj, "kappa_trajectory": kappa_traj,
                "spearman_rho": float(rho), "spearman_p": float(p_sp),
                "mean_sigma_c": float(np.nanmean(sc_arr)),
                "n_valid_windows": int(valid_mask.sum())}
    except Exception as e:
        return {"id": rec, "error": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    pn_dir = "afpdb"
    recs = wfdb.get_record_list(pn_dir)
    # Klassifiziere nach n/p
    n_recs = [r for r in recs if r.startswith("n") and not r.endswith("c")]
    p_recs = [r for r in recs if r.startswith("p") and not r.endswith("c")]
    print(f"H3: afpdb sliding-window σ_c precursor", flush=True)
    print(f"  n-records (no-AF): {len(n_recs)}", flush=True)
    print(f"  p-records (pre-AF): {len(p_recs)}", flush=True)
    # Limit zu 50 jeder Klasse fuer compute
    np.random.seed(0)
    n_sample = list(np.random.choice(n_recs, min(50, len(n_recs)), replace=False))
    p_sample = list(np.random.choice(p_recs, min(50, len(p_recs)), replace=False))
    print(f"\n  Analyse: {len(n_sample)} n-records + {len(p_sample)} p-records", flush=True)

    results_n = []; results_p = []
    t0 = time.time()
    for rec in n_sample:
        tt = time.time()
        res = analyze_record(rec, pn_dir)
        if res and "error" not in res:
            print(f"  n {rec}: ρ={res['spearman_rho']:+.3f} p={res['spearman_p']:.3f} "
                  f"σ_c-mean={res['mean_sigma_c']:.3f} ({time.time()-tt:.1f}s)", flush=True)
            results_n.append(res)
        else:
            print(f"  n {rec}: SKIP", flush=True)
    for rec in p_sample:
        tt = time.time()
        res = analyze_record(rec, pn_dir)
        if res and "error" not in res:
            print(f"  p {rec}: ρ={res['spearman_rho']:+.3f} p={res['spearman_p']:.3f} "
                  f"σ_c-mean={res['mean_sigma_c']:.3f} ({time.time()-tt:.1f}s)", flush=True)
            results_p.append(res)
        else:
            print(f"  p {rec}: SKIP", flush=True)

    rho_n = np.array([r["spearman_rho"] for r in results_n])
    rho_p = np.array([r["spearman_rho"] for r in results_p])
    print(f"\nValid n-records: {len(rho_n)}, p-records: {len(rho_p)}", flush=True)
    if len(rho_n) >= 5 and len(rho_p) >= 5:
        try:
            u, mw_p = mannwhitneyu(rho_n, rho_p, alternative="two-sided")
            print(f"\n  Mean Spearman ρ:  n={rho_n.mean():+.3f}  p={rho_p.mean():+.3f}", flush=True)
            print(f"  Mann-Whitney U: U={u:.1f}, p={mw_p:.4f}", flush=True)
            print(f"\n  H3 (Mann-Whitney p < 0.01): {'JA' if mw_p < 0.01 else 'NEIN'}", flush=True)
        except Exception as e:
            print(f"  MWU fail: {e}", flush=True)
            mw_p = float('nan')
    else:
        mw_p = float('nan')

    out = OUT / "h3_results.json"
    with open(out, "w") as f:
        json.dump({"results_n": results_n, "results_p": results_p,
                    "summary": {"n_valid_n": len(rho_n), "n_valid_p": len(rho_p),
                                "mean_rho_n": float(rho_n.mean()) if len(rho_n) else None,
                                "mean_rho_p": float(rho_p.mean()) if len(rho_p) else None,
                                "mw_p": float(mw_p) if not np.isnan(mw_p) else None}}, f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
