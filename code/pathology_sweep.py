"""
Pathology sweep: σ_c + σ_dyn + classical metrics across multiple cardiac
pathologies, on multiple PhysioNet databases.

Pathologies and databases:
  - afdb (MIT-BIH AF): AF, AFL, SR (AFL is the critical test — pNN50 expected weak)
  - mitdb (MIT-BIH Arrhythmia): Bigeminy, Trigeminy, VT — ventricular pathology
  - nsr2db (Normal Sinus Rhythm 2): healthy SR baseline
  - ltafdb (already covered by contraction_dyn.py): AF, SR — included for cross-DB
    consistency check on SR baseline

For each (database, record, pathology), extract up to 3 segments, compute:
  - σ_c (H2 protocol, QRS-cancelled wavelet)
  - σ_dyn = D·γ (Poincaré-RR contraction index)
  - D, γ, log_var, lag1_ac (auxiliary)
  - pNN50, RMSSD, RR-Entropy (classical comparators)

Output:
  - resultate/pathology_sweep.json: long-format records with all features
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig
from concurrent.futures import ProcessPoolExecutor, as_completed

OUT = Path(__file__).parent.parent / "resultate"

PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)


# ---------------------------------------------------------------------------
# Database / pathology configuration
# ---------------------------------------------------------------------------

# Annotation patterns vary slightly across databases; provide functions per DB.

def is_af(note):
    return "AFIB" in note

def is_afl(note):
    return "AFL" in note and "AFIB" not in note

def is_sr(note):
    s = note.strip().upper()
    return s in ["(N", "N", "(NSR", "NSR"]

def is_bigeminy(note):
    s = note.strip().upper()
    return s == "(B"

def is_trigeminy(note):
    s = note.strip().upper()
    return s == "(T"

def is_vt(note):
    return "VT" in note.upper()

def is_svt(note):
    return "SVT" in note.upper() or "SVTA" in note.upper()


PATHOLOGY_CONFIG = {
    "afdb": {
        "min_duration_s": 60,
        "segment_duration_s": 60,
        "pathologies": {
            "AF": is_af,
            "AFL": is_afl,
            "SR": is_sr,
        },
        "max_segments_per_path": 3,
    },
    "mitdb": {
        "min_duration_s": 30,
        "segment_duration_s": 30,
        "pathologies": {
            "AF": is_af,
            "AFL": is_afl,
            "SR": is_sr,
            "BIGEMINY": is_bigeminy,
            "TRIGEMINY": is_trigeminy,
            "VT": is_vt,
            "SVT": is_svt,
        },
        "max_segments_per_path": 3,
    },
    "nsr2db": {
        "min_duration_s": 300,
        "segment_duration_s": 300,
        "pathologies": {
            "SR_HEALTHY": lambda note: True,
        },
        "max_segments_per_path": 2,
        "force_pathology": "SR_HEALTHY",  # all of nsr2db is healthy SR
    },
}


# ---------------------------------------------------------------------------
# Shared signal-processing pieces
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
    others = valid.copy()
    others[peak_idx] = False
    if not others.any():
        return None
    median_others = float(np.median(chi[others]))
    if median_others <= 0:
        return {"sigma_c": float(periods[peak_idx]), "kappa": float("nan")}
    return {"sigma_c": float(periods[peak_idx]),
            "kappa": peak_val/median_others}


def compute_sigma_dyn_rr(r_peaks, fs):
    if len(r_peaks) < 10:
        return None
    rr = np.diff(r_peaks) / fs * 1000.0
    if len(rr) < 8:
        return None
    x = np.column_stack([rr[:-1], rr[1:]])
    if len(x) < 6:
        return None
    c = np.median(x, axis=0)
    d = np.linalg.norm(x - c, axis=1)
    if len(d) < 5:
        return None
    eps = 1e-9
    r = d[1:] / (d[:-1] + eps)
    valid = np.isfinite(r) & (r > 0) & (d[:-1] > eps)
    r = r[valid]
    if len(r) < 4:
        return None
    log_r = np.log(r)
    D = float((r < 1.0).mean())
    gamma = float(np.exp(np.mean(log_r)))
    sigma_dyn = D * gamma
    log_var = float(np.var(log_r, ddof=1)) if len(log_r) > 1 else float("nan")
    if len(d) > 3:
        d0 = d - d.mean()
        denom = (d0 ** 2).sum()
        lag1_ac = float((d0[:-1] * d0[1:]).sum() / denom) if denom > 0 else float("nan")
    else:
        lag1_ac = float("nan")
    return {"sigma_dyn": sigma_dyn, "D": D, "gamma": gamma,
            "log_var": log_var, "lag1_ac": lag1_ac, "n_rr": int(len(rr)),
            "mean_rr": float(rr.mean()), "sd_rr": float(rr.std(ddof=1) if len(rr)>1 else 0)}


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
# Episode discovery and segment extraction
# ---------------------------------------------------------------------------

def find_episodes_for_pathologies(rhythm_changes, sample_max, fs,
                                   pathology_filters, min_duration_s):
    """Yield (start, end, pathology_label) triples for each rhythm-segment
    that matches any pathology filter and is at least min_duration_s long."""
    eps = []
    if not rhythm_changes:
        return eps
    rc = sorted(rhythm_changes, key=lambda x: x[0])
    for i, (s, r) in enumerate(rc):
        e = rc[i+1][0] if i+1 < len(rc) else sample_max
        if (e - s) / fs < min_duration_s:
            continue
        for label, fn in pathology_filters.items():
            if fn(r):
                eps.append((s, e, label))
                break
    return eps


def analyze_segment(record_id, pn_dir, seg_start, seg_end, fs, pathology):
    sig, _ = wfdb.rdsamp(record_id, sampfrom=seg_start, sampto=seg_end,
                         pn_dir=pn_dir, channels=[0])
    x = preprocess(sig.flatten(), fs)
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 30:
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
    dyn = compute_sigma_dyn_rr(peaks, fs)
    if dyn is None:
        return None
    cm = compute_classical(peaks, fs)
    return {
        "record_id": record_id,
        "pathology": pathology,
        "sigma_c": float(sc["sigma_c"]),
        "kappa_c": float(sc["kappa"]) if np.isfinite(sc["kappa"]) else None,
        "sigma_dyn": dyn["sigma_dyn"],
        "D": dyn["D"],
        "gamma": dyn["gamma"],
        "log_var": dyn["log_var"],
        "lag1_ac": dyn["lag1_ac"],
        "mean_rr": dyn["mean_rr"],
        "sd_rr": dyn["sd_rr"],
        "n_rr": dyn["n_rr"],
        "rmssd": cm["rmssd"],
        "pnn50": cm["pnn50"],
        "rr_entropy": cm["rr_entropy"],
        "fs": fs,
    }


# ---------------------------------------------------------------------------
# Per-record processing
# ---------------------------------------------------------------------------

def process_record(args):
    db_name, record_id = args
    cfg = PATHOLOGY_CONFIG[db_name]
    pn_dir = db_name
    out_segs = []
    try:
        hdr = wfdb.rdheader(record_id, pn_dir=pn_dir)
        fs = hdr.fs
        seg_dur = cfg["segment_duration_s"]
        force = cfg.get("force_pathology")
        if force is not None:
            # nsr2db: no annotation needed, just sample 1-2 segments
            seg_n = cfg.get("max_segments_per_path", 2)
            offsets = []
            stay_dur = hdr.sig_len / fs
            if stay_dur < seg_dur * 1.5:
                return out_segs
            # Take segments at 25 % and 75 % of the recording (avoid boundaries)
            for frac in (0.25, 0.55, 0.85)[:seg_n]:
                start = int(frac * hdr.sig_len)
                end = start + int(seg_dur * fs)
                if end >= hdr.sig_len:
                    continue
                offsets.append((start, end, force))
            for s, e, p in offsets:
                res = analyze_segment(record_id, pn_dir, s, e, fs, p)
                if res is not None:
                    res["db"] = db_name
                    out_segs.append(res)
            return out_segs
        else:
            ann = wfdb.rdann(record_id, "atr", pn_dir=pn_dir)
            rc = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
                  if ann.aux_note[i] and ann.aux_note[i].strip()]
            eps = find_episodes_for_pathologies(rc, hdr.sig_len, fs,
                                                  cfg["pathologies"],
                                                  cfg["min_duration_s"])
            # Group by pathology, take first max_segments per pathology
            max_per = cfg["max_segments_per_path"]
            counts = {p: 0 for p in cfg["pathologies"].keys()}
            for s, e, label in eps:
                if counts.get(label, 0) >= max_per:
                    continue
                seg_start = s + int(min(30, (e-s)/fs/4) * fs)
                seg_end = seg_start + int(seg_dur * fs)
                if seg_end > e or seg_end > hdr.sig_len:
                    continue
                res = analyze_segment(record_id, pn_dir, seg_start, seg_end, fs, label)
                if res is not None:
                    res["db"] = db_name
                    out_segs.append(res)
                    counts[label] = counts.get(label, 0) + 1
            return out_segs
    except Exception as e:
        return [{"db": db_name, "record_id": record_id,
                  "error": f"{type(e).__name__}: {str(e)[:120]}"}]


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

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
    print("Pathology sweep across afdb / mitdb / nsr2db", flush=True)
    t0 = time.time()
    all_segments = []
    errors = []

    for db in ("afdb", "mitdb", "nsr2db"):
        try:
            recs = wfdb.get_record_list(db)
        except Exception as e:
            print(f"  {db}: cannot list records — {e}", flush=True)
            continue
        print(f"\n=== {db}: {len(recs)} records ===", flush=True)
        tasks = [(db, r) for r in recs]

        # Sequential processing (parallel via WFDB-net is fragile)
        for i, task in enumerate(tasks):
            tt = time.time()
            try:
                segs = process_record(task)
            except Exception as e:
                segs = [{"db": db, "record_id": task[1],
                          "error": f"outer: {type(e).__name__}: {str(e)[:80]}"}]
            n_ok = sum(1 for s in segs if "error" not in s)
            n_err = sum(1 for s in segs if "error" in s)
            paths = {}
            for s in segs:
                if "error" not in s:
                    paths[s["pathology"]] = paths.get(s["pathology"], 0) + 1
            paths_str = ", ".join(f"{k}:{v}" for k, v in paths.items()) if paths else "none"
            print(f"  {db}/{task[1]}: {n_ok} segs ({paths_str})  "
                  f"errors={n_err}  ({time.time()-tt:.0f}s)", flush=True)
            for s in segs:
                if "error" in s:
                    errors.append(s)
                else:
                    all_segments.append(s)

    print(f"\n=== Total: {len(all_segments)} segments, {len(errors)} errors "
          f"(elapsed {time.time()-t0:.0f}s) ===", flush=True)

    # Per-pathology summary
    paths = {}
    for s in all_segments:
        key = (s["db"], s["pathology"])
        paths.setdefault(key, []).append(s)
    print("\nSegments per (DB, pathology):", flush=True)
    for k, segs in sorted(paths.items()):
        print(f"  {k[0]:8s} {k[1]:14s}  n={len(segs)}", flush=True)

    # Save
    out = OUT / "pathology_sweep.json"
    with open(out, "w") as f:
        json.dump(to_py({"segments": all_segments, "errors": errors,
                          "total_time_s": time.time()-t0}), f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
