"""
Stage 4a: Multi-channel σ_c-SS test.

For every segment in aggressive_pathology_sweep, fetch BOTH channels (0 and 1
where available), apply Stridh-Sörnmo cancellation per channel, compute σ_c.

Test:
  - Channel 0 (current default)
  - Channel 1 (alternative — V1 in some mitdb records)
  - max(both) — pick best per segment
  - mean(both) — average

Compare AUC for AFL vs SR per option. Report cross-DB sensitivities.

Hypothesis: AFL detection benefits from V1-like leads where F-wave amplitude
is highest. Database channel layouts:
  afdb : ECG1, ECG2 (modified Holter — neither standard 12-lead V1)
  mitdb: MLII, V1/V2/V4/V5 depending on record (V1 often present)
  ltafdb: Holter modifications
  vfdb : variable

Mostly a robustness/sensitivity check. If no improvement → SS-default is locked.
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

WAVELET = "cmor1.5-1.0"
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)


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
    B = np.array(beats); mu = B.mean(axis=0); Bc = B - mu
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


def sigma_c_protocol(O, periods):
    log_s = np.log10(periods)
    n = len(O); chi = np.full(n, np.nan)
    for i in range(1, n - 1):
        chi[i] = abs(O[i+1] - O[i-1]) / (log_s[i+1] - log_s[i-1])
    valid = ~np.isnan(chi)
    if valid.sum() < 4:
        return None
    interior = chi.copy()
    mask = np.zeros_like(chi, dtype=bool); mask[2:-2] = valid[2:-2]
    if not mask.any():
        return None
    interior[~mask] = -np.inf
    peak_idx = int(np.argmax(interior))
    if not np.isfinite(interior[peak_idx]):
        return None
    return float(periods[peak_idx])


def compute_sigma_c_ss(x, fs):
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 15:
        return None
    x_ss = stridh_sornmo_cancel(x, peaks, fs)
    if x_ss is None:
        return None
    central = pywt.central_frequency(WAVELET)
    scales = central * fs * PERIODS_S
    coeffs, _ = pywt.cwt(x_ss, scales, WAVELET, sampling_period=1.0/fs)
    O = np.var(np.abs(coeffs)**2, axis=1, ddof=1)
    return sigma_c_protocol(O, PERIODS_S)


def process_segment(seg):
    """Re-fetch each segment, get channel 0 AND 1, compute σ_c-SS for each."""
    out = {"db": seg["db"], "record_id": seg["record_id"],
           "pathology": seg["pathology"], "seg_start": seg["seg_start"],
           "fs": seg["fs"]}
    try:
        # Channel 0
        sig0, _ = wfdb.rdsamp(seg["record_id"], sampfrom=seg["seg_start"],
                                sampto=seg["seg_end"], pn_dir=seg["db"],
                                channels=[0])
        x0 = preprocess(sig0.flatten(), seg["fs"])
        out["sigma_c_ch0"] = compute_sigma_c_ss(x0, seg["fs"])
        # Channel 1 (try)
        try:
            sig1, _ = wfdb.rdsamp(seg["record_id"], sampfrom=seg["seg_start"],
                                    sampto=seg["seg_end"], pn_dir=seg["db"],
                                    channels=[1])
            x1 = preprocess(sig1.flatten(), seg["fs"])
            out["sigma_c_ch1"] = compute_sigma_c_ss(x1, seg["fs"])
        except Exception:
            out["sigma_c_ch1"] = None
        return out
    except Exception as e:
        return {"db": seg["db"], "record_id": seg["record_id"],
                "error": f"{type(e).__name__}: {str(e)[:80]}"}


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
    print("Stage 4a: Multi-channel σ_c-SS test", flush=True)
    with open(RES / "aggressive_pathology_sweep.json") as f:
        sweep = json.load(f)["segments"]
    print(f"Loaded {len(sweep)} segments", flush=True)
    t0 = time.time()
    results = []
    futures = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for seg in sweep:
            fut = ex.submit(process_segment, seg)
            futures[fut] = seg
        last = t0; done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"  failure: {e}", flush=True)
            now = time.time()
            if now - last > 30 or done == len(sweep):
                rate = done / max(now - t0, 1)
                eta = (len(sweep) - done) / rate
                print(f"  progress: {done}/{len(sweep)}  rate={rate:.1f}/s "
                      f"ETA={eta:.0f}s", flush=True)
                last = now

    valid = [r for r in results if "error" not in r]
    print(f"\nValid: {len(valid)}/{len(results)}  ({time.time()-t0:.0f}s)",
          flush=True)
    n_ch1 = sum(1 for r in valid if r.get("sigma_c_ch1") is not None)
    print(f"With channel 1: {n_ch1}/{len(valid)}", flush=True)

    # AUC analysis: AFL vs SR per option
    afl = [r for r in valid if r["pathology"] == "AFL"]
    sr = [r for r in valid if r["pathology"] == "SR"]
    print(f"\nAFL: {len(afl)}, SR: {len(sr)}", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("AFL vs SR pool AUC per channel option", flush=True)
    print("=" * 80, flush=True)
    print(f"{'Option':30s}  {'AUC':>5s}  {'n_AFL':>6s}  {'n_SR':>6s}", flush=True)
    print("-" * 60, flush=True)

    afl_sr = afl + sr
    y = np.array([1 if r["pathology"] == "AFL" else 0 for r in afl_sr])

    options = [
        ("Channel 0 only (default)", lambda r: r.get("sigma_c_ch0")),
        ("Channel 1 only", lambda r: r.get("sigma_c_ch1")),
        ("max(ch0, ch1)",
            lambda r: max(r.get("sigma_c_ch0") or 0, r.get("sigma_c_ch1") or 0)
                      if r.get("sigma_c_ch0") and r.get("sigma_c_ch1") else None),
        ("min(ch0, ch1) — pick shorter",
            lambda r: min(r.get("sigma_c_ch0") or 1e9, r.get("sigma_c_ch1") or 1e9)
                      if r.get("sigma_c_ch0") and r.get("sigma_c_ch1") else None),
        ("mean(ch0, ch1)",
            lambda r: 0.5*(r.get("sigma_c_ch0") + r.get("sigma_c_ch1"))
                      if r.get("sigma_c_ch0") and r.get("sigma_c_ch1") else None),
    ]
    for label, getter in options:
        v = np.array([getter(r) for r in afl_sr], dtype=float)
        valid_mask = np.isfinite(v) & np.isfinite(y)
        if valid_mask.sum() < 30:
            print(f"  {label:30s}  insufficient data ({valid_mask.sum()})",
                  flush=True); continue
        v = v[valid_mask]; ys = y[valid_mask]
        # σ_c lower in AFL, flip
        score = -v
        auc = roc_auc_score(ys, score); auc = max(auc, 1 - auc)
        n_a = int((ys == 1).sum()); n_s = int((ys == 0).sum())
        print(f"  {label:30s}  {auc:>5.3f}  {n_a:>6d}  {n_s:>6d}", flush=True)

    # Per-DB breakdown
    print("\n" + "=" * 80, flush=True)
    print("AUC per DB (channel 0 vs channel 1)", flush=True)
    print("=" * 80, flush=True)
    for db in ("afdb", "ltafdb", "mitdb"):
        afl_db = [r for r in afl if r["db"] == db]
        sr_db = [r for r in sr if r["db"] == db]
        if len(afl_db) < 3 or len(sr_db) < 5:
            continue
        for ch_label, ch_key in [("Channel 0", "sigma_c_ch0"),
                                    ("Channel 1", "sigma_c_ch1")]:
            v_a = [r.get(ch_key) for r in afl_db
                   if r.get(ch_key) is not None]
            v_s = [r.get(ch_key) for r in sr_db
                   if r.get(ch_key) is not None]
            if len(v_a) < 3 or len(v_s) < 5:
                continue
            yy = np.concatenate([np.zeros(len(v_s)), np.ones(len(v_a))])
            ss = -np.concatenate([v_s, v_a])
            try:
                auc = max(roc_auc_score(yy, ss),
                          1 - roc_auc_score(yy, ss))
            except Exception:
                continue
            print(f"  {db:8s}  {ch_label:10s}  AUC={auc:.3f}  "
                  f"(n_AFL={len(v_a)}, n_SR={len(v_s)})", flush=True)

    out = RES / "stage4_multichannel.json"
    with open(out, "w") as f:
        json.dump(to_py({"segments": valid, "n_total": len(results)}),
                  f, indent=2)
    print(f"\nGespeichert: {out}", flush=True)


if __name__ == "__main__":
    main()
