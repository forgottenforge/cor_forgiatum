"""
Aggressive pathology sweep — pull all AFL episodes ≥20s, all AF/SR with
multiple non-overlapping segments per record, plus VT from vfdb if available.

Compared to pathology_sweep.py:
  - min_duration_s reduced (60 → 20 for AFL/VT, 30 for SR/AF)
  - max_segments_per_record_per_path: 3 → 10
  - segment_duration: 60 → 30 (shorter, captures AFL bursts)
  - Adds vfdb (CU Vent Tachyarrhythmia DB) for ventricular pathology
  - Re-scans ltafdb for AFL annotations missed in earlier sweep
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig

OUT = Path(__file__).parent.parent / "resultate"

PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)


def is_af(note):  return "AFIB" in note
def is_afl(note): return "AFL" in note and "AFIB" not in note
def is_sr(note):
    s = note.strip().upper()
    return s in ["(N", "N", "(NSR", "NSR"]
def is_vt(note):  return "VT" in note.upper() or "VFIB" in note.upper()
def is_bigeminy(note):
    s = note.strip().upper()
    return s == "(B"
def is_svta(note): return "SVT" in note.upper()


# Aggressive cohort config
COHORTS = {
    "afdb":   {"min_dur": 20, "seg_dur": 30, "max_per_path": 15,
               "paths": {"AF": is_af, "AFL": is_afl, "SR": is_sr}},
    "mitdb":  {"min_dur": 20, "seg_dur": 30, "max_per_path": 8,
               "paths": {"AF": is_af, "AFL": is_afl, "SR": is_sr,
                          "BIGEMINY": is_bigeminy, "VT": is_vt}},
    "ltafdb": {"min_dur": 30, "seg_dur": 60, "max_per_path": 5,
               "paths": {"AF": is_af, "AFL": is_afl, "SR": is_sr}},
    "vfdb":   {"min_dur": 10, "seg_dur": 20, "max_per_path": 5,
               "paths": {"VT": is_vt, "SR": is_sr}},
}


# ---------------------------------------------------------------------------
# Signal processing pieces (identical to earlier scripts)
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
    others = valid.copy(); others[peak_idx] = False
    if not others.any():
        return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0:
        return {"sigma_c": float(periods[peak_idx]), "kappa": float("nan")}
    return {"sigma_c": float(periods[peak_idx]),
            "kappa": peak_val/median_others}


def compute_sigma_dyn(r_peaks, fs):
    if len(r_peaks) < 8:
        return None
    rr = np.diff(r_peaks) / fs * 1000.0
    if len(rr) < 6:
        return None
    x = np.column_stack([rr[:-1], rr[1:]])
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
    sigma_dyn = D * gamma
    return {"sigma_dyn": sigma_dyn, "D": D, "gamma": gamma,
            "n_rr": int(len(rr)), "mean_rr": float(rr.mean()),
            "sd_rr": float(rr.std(ddof=1) if len(rr)>1 else 0)}


def compute_classical(r_peaks, fs):
    if len(r_peaks) < 5:
        return {"rmssd": float("nan"), "pnn50": float("nan"),
                "rr_entropy": float("nan")}
    rr = np.diff(r_peaks) / fs * 1000.0
    diffs = np.diff(rr)
    rmssd = float(np.sqrt(np.mean(diffs**2)))
    pnn50 = float(np.mean(np.abs(diffs) > 50) * 100)
    hist, _ = np.histogram(rr, bins=12, range=(200, 1500))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    rr_entropy = float(-(p * np.log2(p)).sum())
    return {"rmssd": rmssd, "pnn50": pnn50, "rr_entropy": rr_entropy}


# ---------------------------------------------------------------------------
# Episode finder with non-overlapping segment sampling
# ---------------------------------------------------------------------------

def find_eps_general(rc, sample_max, fs, paths, min_dur_s):
    eps = []
    if not rc:
        return eps
    rc = sorted(rc, key=lambda x: x[0])
    for i, (s, r) in enumerate(rc):
        e = rc[i+1][0] if i+1 < len(rc) else sample_max
        dur = (e - s) / fs
        if dur < min_dur_s:
            continue
        for label, fn in paths.items():
            if fn(r):
                eps.append((s, e, label))
                break
    return eps


def sample_segments(eps, fs, seg_dur_s, max_per_path):
    """For each episode produce up to floor(dur/seg_dur) non-overlapping segments,
    capped by max_per_path globally per pathology label."""
    counts = {}
    out = []
    seg_n = int(seg_dur_s * fs)
    for ep_start, ep_end, label in eps:
        cap = max_per_path - counts.get(label, 0)
        if cap <= 0:
            continue
        ep_dur = ep_end - ep_start
        n_full = ep_dur // seg_n
        # Skip first 5 seconds (transition artifacts) where possible
        skip = min(int(5 * fs), n_full * seg_n // 2 if n_full > 1 else 0)
        if n_full == 0:
            continue
        # Take min(n_full, cap) segments, evenly spaced
        n_take = min(n_full, cap)
        for k in range(n_take):
            s = ep_start + skip + k * seg_n
            e = s + seg_n
            if e > ep_end:
                break
            out.append((s, e, label))
            counts[label] = counts.get(label, 0) + 1
    return out


def analyze_segment(record_id, pn_dir, seg_start, seg_end, fs, label):
    sig, _ = wfdb.rdsamp(record_id, sampfrom=seg_start, sampto=seg_end,
                         pn_dir=pn_dir, channels=[0])
    x = preprocess(sig.flatten(), fs)
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 15:
        return None
    template, half = median_qrs_template(x, peaks, fs)
    if template is None:
        return None
    x_canceled = cancel_qrs(x, peaks, template, half)
    scales = CENTER_FREQ * fs * PERIODS_S
    O = compute_observable(x_canceled, scales, fs)
    sc = sigma_c_protocol(O, PERIODS_S)
    if sc is None:
        return None
    dyn = compute_sigma_dyn(peaks, fs)
    if dyn is None:
        return None
    cm = compute_classical(peaks, fs)
    return {
        "record_id": record_id,
        "pathology": label,
        "sigma_c": float(sc["sigma_c"]),
        "kappa_c": float(sc["kappa"]) if np.isfinite(sc["kappa"]) else None,
        "sigma_dyn": dyn["sigma_dyn"],
        "D": dyn["D"],
        "gamma": dyn["gamma"],
        "n_rr": dyn["n_rr"],
        "mean_rr": dyn["mean_rr"],
        "sd_rr": dyn["sd_rr"],
        "rmssd": cm["rmssd"],
        "pnn50": cm["pnn50"],
        "rr_entropy": cm["rr_entropy"],
        "fs": fs,
        "seg_start": int(seg_start),
        "seg_end": int(seg_end),
    }


def process_record(db, rid, cfg):
    out = []
    try:
        hdr = wfdb.rdheader(rid, pn_dir=db)
        ann = wfdb.rdann(rid, "atr", pn_dir=db)
        rc = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
              if ann.aux_note[i] and ann.aux_note[i].strip()]
        eps = find_eps_general(rc, hdr.sig_len, hdr.fs, cfg["paths"], cfg["min_dur"])
        segs = sample_segments(eps, hdr.fs, cfg["seg_dur"], cfg["max_per_path"])
        for s, e, label in segs:
            try:
                r = analyze_segment(rid, db, s, e, hdr.fs, label)
                if r is not None:
                    r["db"] = db
                    out.append(r)
            except Exception as ex:
                pass
        return out
    except Exception as e:
        return [{"db": db, "record_id": rid, "error": f"{type(e).__name__}: {str(e)[:80]}"}]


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
    print("Aggressive pathology sweep across afdb / mitdb / ltafdb / vfdb",
          flush=True)
    t0 = time.time()
    all_segments = []
    errors = []
    for db, cfg in COHORTS.items():
        try:
            recs = wfdb.get_record_list(db)
        except Exception as e:
            print(f"  {db}: {e}", flush=True)
            continue
        print(f"\n=== {db}: {len(recs)} records "
              f"(min_dur={cfg['min_dur']}s, seg_dur={cfg['seg_dur']}s, "
              f"max_per_path={cfg['max_per_path']}) ===", flush=True)
        for r in recs:
            tt = time.time()
            segs = process_record(db, r, cfg)
            n_ok = sum(1 for s in segs if "error" not in s)
            paths = {}
            for s in segs:
                if "error" not in s:
                    paths[s["pathology"]] = paths.get(s["pathology"], 0) + 1
            paths_str = ", ".join(f"{k}:{v}" for k, v in paths.items()) or "-"
            print(f"  {db}/{r}: {n_ok} segs ({paths_str})  ({time.time()-tt:.0f}s)",
                  flush=True)
            for s in segs:
                if "error" in s:
                    errors.append(s)
                else:
                    all_segments.append(s)

    # Summary
    print(f"\n=== Total segments: {len(all_segments)}  errors: {len(errors)}  "
          f"({time.time()-t0:.0f}s) ===", flush=True)
    counts = {}
    for s in all_segments:
        key = (s["db"], s["pathology"])
        counts[key] = counts.get(key, 0) + 1
    print("\nSegments per (DB, pathology):", flush=True)
    for k in sorted(counts.keys()):
        print(f"  {k[0]:8s} {k[1]:12s}  n={counts[k]}", flush=True)

    out = OUT / "aggressive_pathology_sweep.json"
    with open(out, "w") as f:
        json.dump(to_py({"segments": all_segments, "errors": errors,
                          "elapsed_s": time.time()-t0}), f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
