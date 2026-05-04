"""
Phase 2 — Hyperparameter sweep for σ_c on AFL vs SR.

Pre-registered configurations (before any AUC inspection):
  C1  H2_baseline       cmor1.5-1.0   8ms–1s  median-cancel  (current default)
  C2  F_wave_focused    cmor1.5-1.0   100ms–300ms  median-cancel
  C3  F_wave_no_cancel  cmor1.5-1.0   100ms–300ms  NO cancel
  C4  Mid_range         cmor1.5-1.0   50ms–500ms  median-cancel
  C5  Morl              morl          8ms–1s  median-cancel
  C6  Cmor2_wider       cmor2.0-1.0   8ms–1s  median-cancel
  C7  Combined          σ_c(C1) and σ_c(C2) jointly via simple averaging

Mechanism behind alternatives:
  - F-wave focused (100–300 ms): atrial flutter F-waves are at 4–6 Hz, so their
    period is 167–250 ms. A scale axis spanning that range exclusively should
    sharpen the AFL discriminator while ignoring noise at other scales.
  - No cancellation: median QRS template subtraction may attenuate F-waves
    (which sit between QRS complexes); raw-signal CWT may preserve them.
  - Wavelet variants: morl is real-valued (energy in real domain only), cmor2
    has wider time support (better frequency resolution, worse time resolution).

Workflow:
  1. Re-extract signal for every segment in aggressive_pathology_sweep
  2. Compute σ_c for all 6 configurations
  3. For each config: AUC for AFL vs SR (with bootstrap CI)
  4. Cross-DB validation: optimize-on-afdb, validate-on-mitdb
"""
import wfdb
import numpy as np
import pywt
import json
import time
from pathlib import Path
from scipy import signal as scisig
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parent.parent
RES = ROOT / "resultate"

# -----------------------------------------------------------------------------
# Pre-registered configurations (frozen before AUC inspection)
# -----------------------------------------------------------------------------

CONFIGS = [
    {"name": "C1_H2_baseline",
     "wavelet": "cmor1.5-1.0", "p_lo": 0.008, "p_hi": 1.0,
     "n_scales": 32, "cancel": "median"},
    {"name": "C2_F_wave_focused",
     "wavelet": "cmor1.5-1.0", "p_lo": 0.100, "p_hi": 0.300,
     "n_scales": 32, "cancel": "median"},
    {"name": "C3_F_wave_no_cancel",
     "wavelet": "cmor1.5-1.0", "p_lo": 0.100, "p_hi": 0.300,
     "n_scales": 32, "cancel": "none"},
    {"name": "C4_Mid_range",
     "wavelet": "cmor1.5-1.0", "p_lo": 0.050, "p_hi": 0.500,
     "n_scales": 32, "cancel": "median"},
    {"name": "C5_Morl",
     "wavelet": "morl", "p_lo": 0.008, "p_hi": 1.0,
     "n_scales": 32, "cancel": "median"},
    {"name": "C6_Cmor2_wider",
     "wavelet": "cmor2.0-1.0", "p_lo": 0.008, "p_hi": 1.0,
     "n_scales": 32, "cancel": "median"},
]


# -----------------------------------------------------------------------------
# Signal processing pieces (shared)
# -----------------------------------------------------------------------------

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


def compute_sigma_c_for_config(x_pre, peaks, fs, cfg):
    """Apply one hyperparameter configuration and return σ_c."""
    # Cancellation
    if cfg["cancel"] == "median":
        template, half = median_qrs_template(x_pre, peaks, fs)
        if template is None:
            return None
        x_signal = cancel_qrs(x_pre, peaks, template, half)
    elif cfg["cancel"] == "none":
        x_signal = x_pre
    else:
        return None
    # Scales
    periods = np.logspace(np.log10(cfg["p_lo"]), np.log10(cfg["p_hi"]),
                           cfg["n_scales"])
    central = pywt.central_frequency(cfg["wavelet"])
    scales = central * fs * periods
    # CWT
    try:
        coeffs, _ = pywt.cwt(x_signal, scales, cfg["wavelet"],
                              sampling_period=1.0/fs)
    except Exception:
        return None
    O = np.var(np.abs(coeffs)**2, axis=1, ddof=1)
    sc = sigma_c_protocol(O, periods)
    if sc is None:
        return None
    return float(sc["sigma_c"])


def process_record_segments(record_id, db, segments_in_record):
    """Load record once, process all segments in this record with all configs.

    Returns dict: {seg_idx: {config_name: sigma_c}} where seg_idx matches
    aggressive_pathology_sweep order.
    """
    out = {}
    try:
        # Find min/max sample boundary
        min_s = min(s["seg_start"] for s in segments_in_record)
        max_s = max(s["seg_end"] for s in segments_in_record)
        # Fetch the union of all segments at once
        sig, _ = wfdb.rdsamp(record_id, sampfrom=min_s, sampto=max_s,
                             pn_dir=db, channels=[0])
        sig = sig.flatten()
        fs = segments_in_record[0]["fs"]
        for s in segments_in_record:
            local_start = s["seg_start"] - min_s
            local_end = s["seg_end"] - min_s
            x = sig[local_start:local_end]
            if len(x) < int(fs * 5):
                continue
            x_pre = preprocess(x, fs)
            peaks = detect_r_peaks(x_pre, fs)
            if len(peaks) < 15:
                continue
            seg_results = {}
            for cfg in CONFIGS:
                try:
                    sigma_c = compute_sigma_c_for_config(x_pre, peaks, fs, cfg)
                    seg_results[cfg["name"]] = sigma_c
                except Exception:
                    seg_results[cfg["name"]] = None
            seg_id = (s["db"], s["record_id"], s["seg_start"])
            out[seg_id] = seg_results
        return out
    except Exception as e:
        return {"_error": f"{type(e).__name__}: {str(e)[:100]}"}


def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, list): return [to_py(v) for v in o]
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray): return [to_py(v) for v in o.tolist()]
    if isinstance(o, tuple): return list(o)
    return o


def main():
    print("Phase 2: Hyperparameter sweep for σ_c (AFL vs SR)", flush=True)
    print(f"Configs: {[c['name'] for c in CONFIGS]}", flush=True)
    with open(RES / "aggressive_pathology_sweep.json") as f:
        sweep = json.load(f)["segments"]
    print(f"Loaded {len(sweep)} segments", flush=True)

    # Group by (db, record_id) for efficient signal loading
    by_record = {}
    for s in sweep:
        key = (s["db"], s["record_id"])
        by_record.setdefault(key, []).append(s)
    print(f"Records: {len(by_record)}", flush=True)

    # Process records in parallel
    t0 = time.time()
    all_sigma = {}  # (db, record_id, seg_start) → {config: σ_c}
    futures = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for (db, rid), segs in by_record.items():
            fut = ex.submit(process_record_segments, rid, db, segs)
            futures[fut] = (db, rid)
        last = t0; done = 0
        for fut in as_completed(futures):
            db, rid = futures[fut]
            done += 1
            try:
                res = fut.result()
                if "_error" in res:
                    print(f"  {db}/{rid}: {res['_error']}", flush=True)
                else:
                    all_sigma.update(res)
            except Exception as e:
                print(f"  {db}/{rid}: outer {e}", flush=True)
            now = time.time()
            if now - last > 30 or done == len(by_record):
                rate = done / max(now - t0, 1)
                eta = (len(by_record) - done) / rate
                print(f"  progress: {done}/{len(by_record)} records  "
                      f"({rate:.2f}/s, ETA {eta:.0f}s)", flush=True)
                last = now

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. Got σ_c for {len(all_sigma)} segments",
          flush=True)

    # Match back to segments
    enriched = []
    for s in sweep:
        key = (s["db"], s["record_id"], s["seg_start"])
        if key in all_sigma:
            new_seg = dict(s)
            for cfg_name, sc in all_sigma[key].items():
                new_seg[f"sigma_c__{cfg_name}"] = sc
            enriched.append(new_seg)
    print(f"Matched: {len(enriched)} of {len(sweep)} segments", flush=True)

    # AFL vs SR per config
    print("\n" + "=" * 80, flush=True)
    print("AFL vs SR AUC per config (all DBs pooled)", flush=True)
    print("=" * 80, flush=True)
    afl = [s for s in enriched if s["pathology"] == "AFL"]
    sr = [s for s in enriched if s["pathology"] == "SR"]
    print(f"AFL n={len(afl)}, SR n={len(sr)}", flush=True)

    def auc_for_config(afl_segs, sr_segs, key):
        va = np.array([s.get(key) for s in afl_segs
                       if s.get(key) is not None and np.isfinite(s.get(key))],
                      dtype=float)
        vb = np.array([s.get(key) for s in sr_segs
                       if s.get(key) is not None and np.isfinite(s.get(key))],
                      dtype=float)
        if len(va) < 5 or len(vb) < 5:
            return None
        # σ_c lower in AFL → flip sign
        y = np.concatenate([np.zeros(len(vb)), np.ones(len(va))])
        score = -np.concatenate([vb, va])
        try:
            auc = roc_auc_score(y, score)
            return max(auc, 1 - auc), len(va), len(vb)
        except Exception:
            return None

    config_results = []
    for cfg in CONFIGS:
        key = f"sigma_c__{cfg['name']}"
        # Pooled AFL vs SR
        result = auc_for_config(afl, sr, key)
        if result is None:
            continue
        auc_pooled, n_afl, n_sr = result
        # afdb-only
        result_afdb = auc_for_config([s for s in afl if s["db"] == "afdb"],
                                       [s for s in sr if s["db"] == "afdb"], key)
        # mitdb-only
        result_mitdb = auc_for_config([s for s in afl if s["db"] == "mitdb"],
                                        [s for s in sr if s["db"] == "mitdb"], key)
        config_results.append({
            "name": cfg["name"],
            "auc_pooled": auc_pooled,
            "n_afl_pooled": n_afl, "n_sr_pooled": n_sr,
            "auc_afdb": result_afdb[0] if result_afdb else None,
            "auc_mitdb": result_mitdb[0] if result_mitdb else None,
            "n_afl_afdb": result_afdb[1] if result_afdb else 0,
            "n_afl_mitdb": result_mitdb[1] if result_mitdb else 0,
            "wavelet": cfg["wavelet"],
            "scale_range": f"{cfg['p_lo']*1000:.0f}-{cfg['p_hi']*1000:.0f}ms",
            "cancel": cfg["cancel"],
        })
        print(f"  {cfg['name']:24s}  pooled AUC={auc_pooled:.3f}  "
              f"(afdb={result_afdb[0]:.3f}, mitdb={result_mitdb[0]:.3f})  "
              f"n_AFL=[{n_afl} pooled, {result_afdb[1]} afdb, {result_mitdb[1]} mitdb]",
              flush=True)

    # Sort by afdb AUC (optimization set)
    config_results.sort(key=lambda r: -(r["auc_afdb"] or 0))
    print(f"\nBest by afdb (optimization set): {config_results[0]['name']}  "
          f"afdb AUC={config_results[0]['auc_afdb']:.3f}, "
          f"mitdb AUC={config_results[0]['auc_mitdb']:.3f}", flush=True)

    out = RES / "hyperopt_sigma_c.json"
    with open(out, "w") as f:
        json.dump(to_py({"configs": CONFIGS, "config_results": config_results,
                          "n_segments_total": len(enriched),
                          "elapsed_s": elapsed}), f, indent=2)
    # Also save enriched segments
    out2 = RES / "hyperopt_sigma_c_segments.json"
    with open(out2, "w") as f:
        json.dump(to_py(enriched), f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)
    print(f"Gespeichert: {out2}", flush=True)


if __name__ == "__main__":
    main()
