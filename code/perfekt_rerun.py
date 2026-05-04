"""
Stage 2 + 3 (perfektioniert): wavelet-based P-detection (Martínez-style) and
σ_dyn with fixed population-level reference centroid.

Targeted hypotheses:
  - H_PR1 v2: within-subject AF vs SR on ltafdb with proper P-detection
  - H_PR2 v2: between-subject pc vs nc on afpdb with proper P-detection
  - σ_dyn-v3 with fixed reference (800ms, 800ms) — paper5-style anchored

Methods:
  Wavelet P-detection (Martínez-simplified):
    1. CWT with cmor1.5-1.0 at scales corresponding to P-wave frequency band
       (3–10 Hz, periods 100–333 ms).
    2. Per-beat: find maximum modulus in P-window [R−250 ms, R−80 ms].
    3. P-peak = location of maximum modulus.
    4. Validation: peak modulus > 0.1 × max in segment (to skip noise picks).

  σ_dyn-v3:
    - Reference centroid: (800 ms, 800 ms) in (RR_i, RR_{i+1}) space
      (population-level healthy SR mean).
    - Distances d_i = ||x_i − c_ref||
    - Same D·γ formula as v1 but trajectory measured against fixed attractor.
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig
from scipy.stats import wilcoxon, mannwhitneyu
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"

WAVELET = "cmor1.5-1.0"
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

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


def stridh_sornmo_cancel(x, peaks, fs, half_ms=200, n_components=4):
    half = int(half_ms / 1000 * fs)
    beats, valid_peaks = [], []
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


# ---------------------------------------------------------------------------
# Stage 2: Wavelet-based P-peak detection (Martínez-style)
# ---------------------------------------------------------------------------

def wavelet_p_detection(x, r_peaks, fs):
    """Martínez 2004-style P-peak detection via wavelet modulus maxima.

    Returns array of detected P-peaks (sample indices), aligned 1-to-1 with
    r_peaks. Returns NaN for beats where no valid P-peak found.

    Parameters fixed per Martínez:
      P-wave frequency band: ~3–10 Hz (cmor scale corresponding to 5 Hz center)
      P-window: [R−250 ms, R−80 ms]
      Modulus threshold: 0.1 × maximum modulus in segment
    """
    if len(r_peaks) < 1:
        return np.array([])
    p_pre = int(0.250 * fs)
    p_post = int(0.080 * fs)

    # Single-scale CWT at P-wave frequency band
    central = pywt.central_frequency(WAVELET)
    target_freq = 5.0  # Hz, P-wave centroid
    scale = central * fs / target_freq  # scale for cmor at 5 Hz
    coeffs, _ = pywt.cwt(x, [scale], WAVELET, sampling_period=1.0/fs)
    modulus = np.abs(coeffs[0])
    threshold = 0.1 * np.max(modulus)

    p_peaks = []
    for r in r_peaks:
        s = r - p_pre
        e = r - p_post
        if s < 0 or e >= len(modulus) or e - s < 3:
            p_peaks.append(np.nan)
            continue
        win_mod = modulus[s:e]
        local_max = win_mod.max()
        if local_max < threshold:
            p_peaks.append(np.nan)
            continue
        rel_peak = int(np.argmax(win_mod))
        p_peaks.append(s + rel_peak)
    return np.array(p_peaks, dtype=float)


def compute_pr_intervals(r_peaks, p_peaks, fs):
    """PR intervals in ms, NaN where p-peak invalid."""
    valid = ~np.isnan(p_peaks)
    pr = np.full(len(r_peaks), np.nan)
    pr[valid] = (r_peaks[valid] - p_peaks[valid].astype(int)) / fs * 1000.0
    return pr


def pr_variability_sigma_c(pr_intervals, windows=(4, 8, 16, 32, 64, 128, 256)):
    """σ_c on PR-variability windowed sweep."""
    pr_clean = pr_intervals[~np.isnan(pr_intervals)]
    n = len(pr_clean)
    O = np.full(len(windows), np.nan)
    for i, w in enumerate(windows):
        n_blocks = n // w
        if n_blocks < 2:
            continue
        blocks = pr_clean[:n_blocks * w].reshape(n_blocks, w)
        O[i] = float(blocks.std(axis=1, ddof=1).mean())
    # sigma_c protocol on log10 axis
    log_w = np.log10(np.array(windows, dtype=float))
    n2 = len(O)
    chi = np.full(n2, np.nan)
    for i in range(1, n2 - 1):
        if np.isnan(O[i+1]) or np.isnan(O[i-1]):
            continue
        chi[i] = abs(O[i+1] - O[i-1]) / (log_w[i+1] - log_w[i-1])
    valid = ~np.isnan(chi)
    if valid.sum() < 2:
        return None
    interior = chi.copy()
    interior[np.isnan(interior)] = -np.inf
    peak_idx = int(np.argmax(interior))
    if not np.isfinite(interior[peak_idx]) or interior[peak_idx] < 0:
        return None
    peak_val = float(chi[peak_idx])
    others = valid.copy(); others[peak_idx] = False
    if not others.any():
        return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0:
        return {"sigma_c": float(windows[peak_idx]), "kappa": float("nan")}
    return {"sigma_c": float(windows[peak_idx]),
            "kappa": peak_val / median_others}


# ---------------------------------------------------------------------------
# Stage 3: σ_dyn-v3 with fixed reference
# ---------------------------------------------------------------------------

REF_CENTROID = (800.0, 800.0)  # population-level healthy SR mean


def sigma_dyn_v3_fixed(rr_intervals, ref_centroid=REF_CENTROID):
    """σ_dyn = D·γ with fixed reference centroid.

    Distance is measured from each Poincaré point to the population-level
    SR mean (800ms, 800ms), not to the segment's own centroid. This makes
    the trajectory's contraction relative to a *physiological attractor*,
    aligning with paper5's native-state reference.
    """
    if len(rr_intervals) < 6:
        return None
    x = np.column_stack([rr_intervals[:-1], rr_intervals[1:]])
    if len(x) < 5:
        return None
    c = np.array(ref_centroid)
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
    return {"sigma_dyn_v3": D * gamma, "D_v3": D, "gamma_v3": gamma,
            "mean_d_v3": float(d.mean())}


# ---------------------------------------------------------------------------
# Per-segment analysis
# ---------------------------------------------------------------------------

def analyze_segment_full(x, fs):
    out = {}
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 15:
        return None
    rr = np.diff(peaks) / fs * 1000.0
    out["n_peaks"] = int(len(peaks))

    # Wavelet-based PR detection + σ_c
    p_peaks_wavelet = wavelet_p_detection(x, peaks, fs)
    pr_wavelet = compute_pr_intervals(peaks, p_peaks_wavelet, fs)
    pr_wv_valid = pr_wavelet[~np.isnan(pr_wavelet)]
    out["n_pr_wavelet"] = int(len(pr_wv_valid))
    if len(pr_wv_valid) >= 8:
        sc_pr_wv = pr_variability_sigma_c(pr_wavelet)
        out["sigma_c_PR_wavelet"] = sc_pr_wv["sigma_c"] if sc_pr_wv else None
        out["pr_wv_mean"] = float(np.mean(pr_wv_valid))
        out["pr_wv_std"] = float(np.std(pr_wv_valid, ddof=1))
    else:
        out["sigma_c_PR_wavelet"] = None
        out["pr_wv_mean"] = None
        out["pr_wv_std"] = None

    # σ_dyn-v3 with fixed reference
    v3 = sigma_dyn_v3_fixed(rr)
    if v3:
        out["sigma_dyn_v3"] = v3["sigma_dyn_v3"]
        out["D_v3"] = v3["D_v3"]
        out["gamma_v3"] = v3["gamma_v3"]
        out["mean_d_v3"] = v3["mean_d_v3"]
    return out


def fetch_and_analyze_ltafdb(record_id, max_segments=3):
    """Process ltafdb record: extract AF and SR segments, analyze each."""
    pn_dir = "ltafdb"
    out = {"id": record_id, "AF": [], "SR": []}
    try:
        hdr = wfdb.rdheader(record_id, pn_dir=pn_dir)
        ann = wfdb.rdann(record_id, "atr", pn_dir=pn_dir)
        rc = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
              if ann.aux_note[i] and ann.aux_note[i].strip()]
        # Find rhythm episodes ≥ 5 min
        rc_sorted = sorted(rc, key=lambda x: x[0])
        eps = []
        for i, (s, r) in enumerate(rc_sorted):
            e = rc_sorted[i+1][0] if i+1 < len(rc_sorted) else hdr.sig_len
            dur_s = (e - s) / hdr.fs
            if dur_s < 300:
                continue
            if "AFIB" in r:
                eps.append((s, e, "AF"))
            elif r.strip() in ["(N", "N"]:
                eps.append((s, e, "SR"))
        af_eps = [e for e in eps if e[2] == "AF"][:max_segments]
        sr_eps = [e for e in eps if e[2] == "SR"][:max_segments]
        if not af_eps or not sr_eps:
            return {"id": record_id, "skip": "no_paired_episodes"}

        for ep_start, ep_end, state in af_eps + sr_eps:
            seg_start = ep_start + int(30 * hdr.fs)
            seg_end = seg_start + int(300 * hdr.fs)
            if seg_end > ep_end:
                continue
            sig, _ = wfdb.rdsamp(record_id, sampfrom=seg_start,
                                  sampto=seg_end, pn_dir=pn_dir,
                                  channels=[0])
            x = preprocess(sig.flatten(), hdr.fs)
            res = analyze_segment_full(x, hdr.fs)
            if res is not None:
                out[state].append(res)
        if not out["AF"] or not out["SR"]:
            return {"id": record_id, "skip": "analyze_failed"}
        return out
    except Exception as e:
        return {"id": record_id,
                "skip": f"{type(e).__name__}: {str(e)[:80]}"}


def fetch_and_analyze_afpdb_paired(num):
    """Process afpdb p (last 5 min) and pc (full 5 min) for one patient."""
    pn_dir = "afpdb"
    p_name = f"p{num:02d}"; pc_name = f"p{num:02d}c"
    out = {"num": num}
    try:
        hdr = wfdb.rdheader(p_name, pn_dir=pn_dir)
        fs = hdr.fs
        p_start = hdr.sig_len - int(5 * 60 * fs)
        p_sig, _ = wfdb.rdsamp(p_name, sampfrom=p_start, sampto=hdr.sig_len,
                                pn_dir=pn_dir, channels=[0])
        x_p = preprocess(p_sig.flatten(), fs)
        res_p = analyze_segment_full(x_p, fs)
        hdr_c = wfdb.rdheader(pc_name, pn_dir=pn_dir)
        pc_sig, _ = wfdb.rdsamp(pc_name, sampfrom=0, sampto=hdr_c.sig_len,
                                 pn_dir=pn_dir, channels=[0])
        x_pc = preprocess(pc_sig.flatten(), fs)
        res_pc = analyze_segment_full(x_pc, fs)
        if res_p is None or res_pc is None:
            return {"num": num, "skip": "analyze_failed"}
        out["p_end"] = res_p; out["pc"] = res_pc
        return out
    except Exception as e:
        return {"num": num, "skip": f"{type(e).__name__}: {str(e)[:80]}"}


def fetch_and_analyze_afpdb_n(num):
    pn_dir = "afpdb"
    nc_name = f"n{num:02d}c"
    try:
        hdr = wfdb.rdheader(nc_name, pn_dir=pn_dir)
        sig, _ = wfdb.rdsamp(nc_name, sampfrom=0, sampto=hdr.sig_len,
                              pn_dir=pn_dir, channels=[0])
        x = preprocess(sig.flatten(), hdr.fs)
        res = analyze_segment_full(x, hdr.fs)
        if res is None:
            return {"num": num, "skip": "analyze_failed"}
        res["num"] = num
        return res
    except Exception as e:
        return {"num": num, "skip": f"{type(e).__name__}: {str(e)[:80]}"}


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
    print("Stage 2 + 3 perfekt rerun: Wavelet P-detection + σ_dyn-v3 fixed", flush=True)
    print("=" * 70, flush=True)
    t0 = time.time()

    # ---- ltafdb (H_PR1 v2) ----
    print("\nltafdb processing for H_PR1 v2 (within-subject AF vs SR) ...",
          flush=True)
    ltaf_recs = wfdb.get_record_list("ltafdb")
    ltaf_results = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(fetch_and_analyze_ltafdb, r): r for r in ltaf_recs}
        last = t0; done = 0
        for fut in as_completed(futures):
            r = fut.result()
            ltaf_results.append(r)
            done += 1
            now = time.time()
            if now - last > 30:
                print(f"  ltafdb progress: {done}/{len(ltaf_recs)}  "
                      f"({(now-t0):.0f}s)", flush=True)
                last = now

    valid_ltaf = [r for r in ltaf_results if "skip" not in r]
    print(f"  ltafdb valid: {len(valid_ltaf)}/{len(ltaf_recs)}", flush=True)

    # H_PR1 v2 paired test
    print("\n" + "=" * 70, flush=True)
    print("H_PR1 v2: within-subject AF vs SR with WAVELET P-detection (ltafdb)",
          flush=True)
    print("=" * 70, flush=True)
    print(f"{'Metric':32s}  {'n':>3s}  {'mean Δ':>8s}  {'d':>7s}  "
          f"{'Wilcoxon p':>12s}  {'Dir':>10s}", flush=True)
    print("-" * 90, flush=True)
    for label, key, sign in [
        ("σ_c-PR (wavelet P-detect) [NEW]", "sigma_c_PR_wavelet", -1),
        ("PR-mean (wavelet)", "pr_wv_mean", -1),
        ("PR-std (wavelet)", "pr_wv_std", +1),
        ("σ_dyn-v3 (fixed ref) [NEW]", "sigma_dyn_v3", -1),
        ("D-v3 (fixed ref)", "D_v3", -1),
        ("γ-v3 (fixed ref)", "gamma_v3", -1),
        ("mean d-v3 to (800,800)", "mean_d_v3", +1),
    ]:
        deltas = []
        for r in valid_ltaf:
            af_v = [s.get(key) for s in r["AF"]
                    if s.get(key) is not None and np.isfinite(s.get(key))]
            sr_v = [s.get(key) for s in r["SR"]
                    if s.get(key) is not None and np.isfinite(s.get(key))]
            if af_v and sr_v:
                deltas.append(np.mean(af_v) - np.mean(sr_v))
        deltas = np.array([d for d in deltas if np.isfinite(d)])
        if len(deltas) < 5:
            print(f"  {label:32s}  insufficient", flush=True); continue
        d_es = cohens_d(deltas)
        try:
            w, p = wilcoxon(deltas)
        except Exception:
            w, p = float("nan"), float("nan")
        n_dir = int((deltas < 0).sum() if sign < 0 else (deltas > 0).sum())
        print(f"  {label:32s}  {len(deltas):>3d}  {deltas.mean():>+8.3f}  "
              f"{d_es:>+7.3f}  {p:>12.4g}  {n_dir}/{len(deltas)}", flush=True)

    # ---- afpdb (H_PR2 v2) ----
    print("\nafpdb processing for H_PR2 v2 (within-subject p_end vs pc) ...",
          flush=True)
    afpdb_paired = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(fetch_and_analyze_afpdb_paired, i): i
                   for i in range(1, 51)}
        for fut in as_completed(futures):
            r = fut.result()
            afpdb_paired.append(r)
    valid_pp = [r for r in afpdb_paired if "skip" not in r]
    print(f"  afpdb p paired valid: {len(valid_pp)}/50", flush=True)

    afpdb_n = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(fetch_and_analyze_afpdb_n, i): i
                   for i in range(1, 51)}
        for fut in as_completed(futures):
            r = fut.result()
            afpdb_n.append(r)
    valid_n = [r for r in afpdb_n if "skip" not in r]
    print(f"  afpdb nc valid: {len(valid_n)}/50", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("H_PR2 v2 within-subject: p_end vs pc with wavelet-P + σ_dyn-v3",
          flush=True)
    print("=" * 70, flush=True)
    print(f"{'Metric':32s}  {'n':>3s}  {'mean Δ':>8s}  {'d':>7s}  "
          f"{'Wilcoxon p':>12s}  {'Dir':>10s}", flush=True)
    print("-" * 90, flush=True)
    for label, key, sign in [
        ("σ_c-PR (wavelet P) [NEW]", "sigma_c_PR_wavelet", -1),
        ("PR-mean (wavelet)", "pr_wv_mean", -1),
        ("PR-std (wavelet)", "pr_wv_std", +1),
        ("σ_dyn-v3 (fixed ref) [NEW]", "sigma_dyn_v3", -1),
        ("D-v3 (fixed ref)", "D_v3", -1),
        ("mean d-v3", "mean_d_v3", +1),
    ]:
        deltas = []
        for r in valid_pp:
            v_p = r["p_end"].get(key)
            v_pc = r["pc"].get(key)
            if v_p is not None and v_pc is not None \
                  and np.isfinite(v_p) and np.isfinite(v_pc):
                deltas.append(v_p - v_pc)
        deltas = np.array([d for d in deltas if np.isfinite(d)])
        if len(deltas) < 5:
            print(f"  {label:32s}  insufficient", flush=True); continue
        d_es = cohens_d(deltas)
        try:
            w, p = wilcoxon(deltas)
        except Exception:
            w, p = float("nan"), float("nan")
        n_dir = int((deltas < 0).sum() if sign < 0 else (deltas > 0).sum())
        print(f"  {label:32s}  {len(deltas):>3d}  {deltas.mean():>+8.3f}  "
              f"{d_es:>+7.3f}  {p:>12.4g}  {n_dir}/{len(deltas)}", flush=True)

    # ---- Pathology sweep enhancement: σ_dyn-v3 on AFL vs SR ----
    # Use already-computed results; skip for now, do later
    out = RES / "perfekt_rerun.json"
    with open(out, "w") as f:
        json.dump(to_py({
            "ltafdb": valid_ltaf,
            "afpdb_paired": valid_pp,
            "afpdb_n": valid_n,
        }), f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
