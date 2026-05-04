"""
Stage 1b: Re-test substrate hypotheses (H3', H_PR2) on afpdb with
Stridh-Sörnmo cancellation.

If our null findings on substrate detection (H3', H_P1, H_PR2) were a
methodology artifact (median-template QRS cancellation attenuating subtle
F-wave or P-wave variability), the σ_c-SS retest could overturn the
ESUS-substrate falsification.

Pipeline:
  - Fetch afpdb p-records (last 5 min — pre-AF onset window)
  - Fetch afpdb pc-records (5 min control, same patient)
  - Fetch afpdb n-records (5 min from non-AF cohort)
  - Apply Stridh-Sörnmo cancellation
  - Compute σ_c-SS, σ_c-med (for comparison), σ_dyn-v1, krummen_oi, pnn50
  - Test:
      * H3' v2: within-subject paired p_end vs pc, σ_c-SS
      * H_PR2 v2: between-subject pc vs nc, σ_c-SS
      * Plus all metrics for completeness
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig
from scipy.fft import rfft, rfftfreq
from scipy.stats import wilcoxon, mannwhitneyu
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"

PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"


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


def median_qrs_cancel(x, peaks, fs, half_ms=200):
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
    B = np.array(beats)
    mu = B.mean(axis=0)
    Bc = B - mu
    try:
        U, S, Vt = np.linalg.svd(Bc, full_matrices=False)
    except Exception:
        return None
    K = min(n_components, len(S))
    Bqrs = U[:, :K] @ np.diag(S[:K]) @ Vt[:K, :] + mu
    out = x.copy()
    for i, p in enumerate(valid_peaks):
        out[p-half:p+half] -= Bqrs[i]
    return out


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
            "kappa": peak_val/median_others}


def compute_sigma_c(x, fs, wavelet=WAVELET, periods=PERIODS_S):
    central = pywt.central_frequency(wavelet)
    scales = central * fs * periods
    coeffs, _ = pywt.cwt(x, scales, wavelet, sampling_period=1.0/fs)
    O = np.var(np.abs(coeffs)**2, axis=1, ddof=1)
    return sigma_c_protocol_full(O, periods)


def sigma_dyn_v1(rr_intervals):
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
    gamma = float(np.exp(np.mean(log_r)))
    return D * gamma


def krummen_oi(aa_signal, fs, freq_lo=3.0, freq_hi=12.0):
    if len(aa_signal) < 4 * int(fs):
        return None
    nperseg = min(len(aa_signal), int(4 * fs))
    nperseg = max(nperseg, 64)
    f, psd = scisig.welch(aa_signal, fs=fs, nperseg=nperseg,
                           noverlap=nperseg // 2)
    mask = (f >= freq_lo) & (f <= freq_hi)
    if mask.sum() < 5:
        return None
    band = psd[mask]
    return float(band.max() / (band.sum() + 1e-12))


def classical_pnn50(rr):
    if len(rr) < 5:
        return None
    diffs = np.diff(rr)
    return float(np.mean(np.abs(diffs) > 50) * 100)


def analyze_signal(x, fs):
    """Run all analyses on a preprocessed segment."""
    out = {}
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 15:
        return None
    out["n_peaks"] = int(len(peaks))
    rr = np.diff(peaks) / fs * 1000.0
    # σ_c on raw
    sc_raw = compute_sigma_c(x, fs)
    out["sigma_c_raw"] = sc_raw["sigma_c"] if sc_raw else None
    # σ_c on median-cancelled
    x_med = median_qrs_cancel(x, peaks, fs)
    if x_med is not None:
        sc_med = compute_sigma_c(x_med, fs)
        out["sigma_c_med"] = sc_med["sigma_c"] if sc_med else None
    else:
        out["sigma_c_med"] = None
    # σ_c on SS-cancelled
    x_ss = stridh_sornmo_cancel(x, peaks, fs)
    if x_ss is not None:
        sc_ss = compute_sigma_c(x_ss, fs)
        out["sigma_c_ss"] = sc_ss["sigma_c"] if sc_ss else None
        out["krummen_oi_ss"] = krummen_oi(x_ss, fs)
    else:
        out["sigma_c_ss"] = None
        out["krummen_oi_ss"] = None
    # σ_dyn
    out["sigma_dyn_v1"] = sigma_dyn_v1(rr)
    # Classical
    out["pnn50"] = classical_pnn50(rr)
    return out


def fetch_segment(record, pn_dir, sampfrom, sampto, channel=0):
    sig, fields = wfdb.rdsamp(record, sampfrom=sampfrom, sampto=sampto,
                                pn_dir=pn_dir, channels=[channel])
    return sig.flatten(), fields["fs"]


def process_paired_record(num, pn_dir="afpdb"):
    """Process p-record (last 5 min) and pc-record (full 5 min)."""
    out = {"num": num}
    try:
        # p-record: 30 min, take last 5 min (immediately before AF onset)
        p_name = f"p{num:02d}"
        pc_name = f"p{num:02d}c"
        hdr = wfdb.rdheader(p_name, pn_dir=pn_dir)
        fs = hdr.fs
        five_min = int(5 * 60 * fs)
        p_start = hdr.sig_len - five_min
        p_sig, _ = fetch_segment(p_name, pn_dir, p_start, hdr.sig_len)
        x_p = preprocess(p_sig, fs)
        res_p = analyze_signal(x_p, fs)
        # pc-record: 5 min total
        hdr_c = wfdb.rdheader(pc_name, pn_dir=pn_dir)
        pc_sig, _ = fetch_segment(pc_name, pn_dir, 0, hdr_c.sig_len)
        x_pc = preprocess(pc_sig, fs)
        res_pc = analyze_signal(x_pc, fs)
        if res_p is None or res_pc is None:
            return {"num": num, "error": "analyze_failed"}
        out["p_end"] = res_p
        out["pc"] = res_pc
        # Compute deltas
        for k in ("sigma_c_raw", "sigma_c_med", "sigma_c_ss",
                   "sigma_dyn_v1", "krummen_oi_ss", "pnn50"):
            if res_p.get(k) is not None and res_pc.get(k) is not None:
                out[f"delta_{k}"] = res_p[k] - res_pc[k]
        return out
    except Exception as e:
        return {"num": num, "error": f"{type(e).__name__}: {str(e)[:100]}"}


def process_n_record(num, pn_dir="afpdb"):
    """Process nc-record (5-min SR control of n-patient)."""
    out = {"num": num}
    try:
        nc_name = f"n{num:02d}c"
        hdr = wfdb.rdheader(nc_name, pn_dir=pn_dir)
        sig, _ = fetch_segment(nc_name, pn_dir, 0, hdr.sig_len)
        x = preprocess(sig, hdr.fs)
        res = analyze_signal(x, hdr.fs)
        if res is None:
            return {"num": num, "error": "analyze_failed"}
        out.update(res)
        return out
    except Exception as e:
        return {"num": num, "error": f"{type(e).__name__}: {str(e)[:100]}"}


def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, list): return [to_py(v) for v in o]
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray): return [to_py(v) for v in o.tolist()]
    return o


def cohens_d(deltas):
    deltas = np.asarray([d for d in deltas if np.isfinite(d)])
    if len(deltas) < 3:
        return float("nan")
    sd = deltas.std(ddof=1)
    return float(deltas.mean() / sd) if sd > 0 else float("nan")


def main():
    print("Stage 1b: afpdb substrate retest with Stridh-Sörnmo", flush=True)
    print("=" * 70, flush=True)

    # 50 paired (p, pc) records
    p_results = []
    print("\nProcessing p-patients (1..50) ...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(process_paired_record, i): i for i in range(1, 51)}
        for fut in as_completed(futures):
            res = fut.result()
            p_results.append(res)
            if "error" in res:
                print(f"  p{res['num']:02d}: SKIP ({res['error']})", flush=True)

    valid_p = [r for r in p_results if "error" not in r]
    print(f"\n  p-patients valid: {len(valid_p)}/50  ({time.time()-t0:.0f}s)",
          flush=True)

    # 50 n-control records
    print("\nProcessing n-patients (control records nc01..nc50) ...", flush=True)
    n_results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(process_n_record, i): i for i in range(1, 51)}
        for fut in as_completed(futures):
            res = fut.result()
            n_results.append(res)
            if "error" in res:
                print(f"  nc{res['num']:02d}: SKIP ({res['error']})", flush=True)
    valid_n = [r for r in n_results if "error" not in r]
    print(f"  n-patients valid: {len(valid_n)}/50  ({time.time()-t0:.0f}s)",
          flush=True)

    # ----- H3' v2 retest -----
    print("\n" + "=" * 70, flush=True)
    print("H3' v2: within-subject paired p_end vs pc on σ_c-SS", flush=True)
    print("=" * 70, flush=True)
    print(f"{'Metric':28s}  {'n':>3s}  {'mean Δ':>10s}  {'d':>7s}  "
          f"{'Wilcoxon p':>12s}  {'Dir':>10s}", flush=True)
    print("-" * 80, flush=True)
    for label, key, sign in [
        ("σ_c (raw)", "delta_sigma_c_raw", -1),
        ("σ_c (median) [old]", "delta_sigma_c_med", -1),
        ("σ_c (Stridh-Sörnmo) [NEW]", "delta_sigma_c_ss", -1),
        ("σ_dyn-v1 (D·γ)", "delta_sigma_dyn_v1", -1),
        ("Krummen OI", "delta_krummen_oi_ss", +1),
        ("pNN50", "delta_pnn50", +1),
    ]:
        deltas = [r.get(key) for r in valid_p
                  if r.get(key) is not None and np.isfinite(r.get(key))]
        if len(deltas) < 5:
            print(f"  {label}: insufficient", flush=True); continue
        deltas = np.array(deltas)
        d = cohens_d(deltas)
        try:
            w, p = wilcoxon(deltas)
        except Exception:
            w, p = float("nan"), float("nan")
        n_dir = int((deltas < 0).sum() if sign < 0 else (deltas > 0).sum())
        print(f"  {label:28s}  {len(deltas):>3d}  {deltas.mean():>+10.4f}  "
              f"{d:>+7.3f}  {p:>12.4g}  {n_dir}/{len(deltas)}", flush=True)

    # ----- H_PR2 v2 retest (between-subject pc vs nc) -----
    print("\n" + "=" * 70, flush=True)
    print("H_PR2 v2: between-subject pc (n=50) vs nc (n=50) — substrate test",
          flush=True)
    print("=" * 70, flush=True)
    print(f"{'Metric':28s}  {'n_pc':>4s} {'n_nc':>4s}  {'pc mean':>10s}  "
          f"{'nc mean':>10s}  {'d':>7s}  {'MWU p':>12s}", flush=True)
    print("-" * 90, flush=True)
    for label, key in [
        ("σ_c-pc (median) [old]", "sigma_c_med"),
        ("σ_c-pc (Stridh-Sörnmo) [NEW]", "sigma_c_ss"),
        ("σ_c-pc (raw)", "sigma_c_raw"),
        ("σ_dyn-v1", "sigma_dyn_v1"),
        ("Krummen OI", "krummen_oi_ss"),
        ("pNN50", "pnn50"),
    ]:
        pc_v = np.array([r["pc"].get(key) for r in valid_p
                         if r.get("pc") is not None and r["pc"].get(key) is not None
                         and np.isfinite(r["pc"].get(key))], dtype=float)
        nc_v = np.array([r.get(key) for r in valid_n
                         if r.get(key) is not None and np.isfinite(r.get(key))],
                        dtype=float)
        if len(pc_v) < 5 or len(nc_v) < 5:
            print(f"  {label}: insufficient", flush=True); continue
        sd_pooled = np.sqrt(((len(pc_v)-1)*pc_v.var(ddof=1)
                              + (len(nc_v)-1)*nc_v.var(ddof=1))
                             / (len(pc_v) + len(nc_v) - 2))
        d = (pc_v.mean() - nc_v.mean()) / sd_pooled if sd_pooled > 0 else float("nan")
        try:
            U, p = mannwhitneyu(pc_v, nc_v, alternative="two-sided")
        except Exception:
            U, p = float("nan"), float("nan")
        print(f"  {label:28s}  {len(pc_v):>4d} {len(nc_v):>4d}  "
              f"{pc_v.mean():>+10.4f}  {nc_v.mean():>+10.4f}  "
              f"{d:>+7.3f}  {p:>12.4g}", flush=True)

    out = RES / "substrate_ss_rerun.json"
    with open(out, "w") as f:
        json.dump(to_py({"p_results": valid_p, "n_results": valid_n}), f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
