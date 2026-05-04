"""
B+C: mitdb Replikation (O13, O20, O5) + neues Morphologie-Observable (O11 ST-Drift).
Pre-registriert in PRE_REGISTRATION_BC.md.
"""
import wfdb, numpy as np, json, time
from scipy import signal as scisig
from scipy.stats import wilcoxon
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"

# mitdb AF records aus Inventur
MITDB_AF_RECORDS = ["201", "203", "210", "217", "219", "221", "222"]
MIN_SEGMENT_S = 30  # mitdb segments are shorter than ltafdb


def find_segments(rhythm_changes, sample_max, fs, min_duration_s=30):
    eps = []
    if not rhythm_changes: return eps
    rc = sorted(rhythm_changes, key=lambda x: x[0])
    for i, (s, r) in enumerate(rc):
        e = rc[i+1][0] if i+1 < len(rc) else sample_max
        if (e - s) / fs < min_duration_s: continue
        # Strip null bytes from rhythm string
        r_clean = r.replace('\x00', '').strip()
        if "AFIB" in r_clean: eps.append((s, e, "AF"))
        elif r_clean in ["(N", "N", "(NSR"]: eps.append((s, e, "SR"))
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
    peaks, _ = scisig.find_peaks(ma, height=threshold, distance=int(0.2 * fs))
    return peaks


def get_rr_from_signal(x, fs):
    peaks = detect_r_peaks(x, fs)
    if len(peaks) < 30: return None, peaks
    rr = np.diff(peaks) / fs
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    if len(rr) < 30: return None, peaks
    return rr, peaks


def sigma_c_protocol(O, sigmas):
    log_s = np.log10(np.asarray(sigmas, dtype=float))
    n = len(O)
    chi = np.full(n, np.nan)
    for i in range(1, n - 1):
        if np.isnan(O[i-1]) or np.isnan(O[i+1]): continue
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
        return {"sigma_c": float(sigmas[peak_idx]), "kappa": float('nan')}
    return {"sigma_c": float(sigmas[peak_idx]), "kappa": peak_val/median_others}


# =============== O5: SampEn(m)-Sweep ===============
def sample_entropy(x, m, r):
    x = np.asarray(x, float); N = len(x)
    if N <= m: return float('nan')
    if N > 1500:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(N, 1500, replace=False))
        x = x[idx]; N = len(x)
    def cnt(m_):
        T = np.array([x[i:i+m_] for i in range(N - m_)])
        c = 0
        for i in range(len(T)):
            d = np.max(np.abs(T[i+1:] - T[i]), axis=1)
            c += (d <= r).sum()
        return c
    A, B = cnt(m+1), cnt(m)
    return float(-np.log(A / B)) if (A > 0 and B > 0) else float('nan')


def observable_O5(rr):
    m_values = np.array([1, 2, 3, 4, 5, 6, 8, 10])
    r = 0.2 * rr.std()
    O = np.array([sample_entropy(rr, m, r) for m in m_values])
    if np.all(np.isnan(O)): return None, None
    return O, m_values.astype(float)


# =============== O11: ST-Level-Drift vs Window ===============
def st_level(x, peaks, fs, j_offset_ms=80):
    """ST-Level pro Beat: Voltage bei R-Peak + j_offset_ms."""
    j_off = int(j_offset_ms / 1000 * fs)
    levels = []
    for p in peaks:
        idx = p + j_off
        if idx < 0 or idx >= len(x): continue
        levels.append(float(x[idx]))
    return np.array(levels)


def observable_O11(x, peaks, fs):
    levels = st_level(x, peaks, fs)
    if len(levels) < 64: return None, None
    windows = np.array([8, 16, 32, 64, 128])
    valid_w = windows[windows < len(levels) // 2]
    if len(valid_w) < 4: return None, None
    O = []
    for w in valid_w:
        n_blocks = len(levels) // w
        if n_blocks < 2: O.append(np.nan); continue
        block_vars = [np.var(levels[i*w:(i+1)*w], ddof=1) for i in range(n_blocks)]
        O.append(np.mean(block_vars))
    return np.array(O), valid_w.astype(float)


# =============== O13: MI between Leads vs Lag ===============
def mutual_information(x, y, bins=16):
    x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y = (y - y.min()) / (y.max() - y.min() + 1e-12)
    xb = np.minimum((x * bins).astype(int), bins - 1)
    yb = np.minimum((y * bins).astype(int), bins - 1)
    joint = np.zeros((bins, bins))
    for a, b in zip(xb, yb): joint[a, b] += 1
    joint /= joint.sum()
    px = joint.sum(axis=1); py = joint.sum(axis=0)
    mi = 0.0
    for i in range(bins):
        for j in range(bins):
            if joint[i, j] > 0:
                mi += joint[i, j] * np.log(joint[i, j] / (px[i] * py[j] + 1e-12))
    return float(mi)


def observable_O13(lead1, lead2):
    lags = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])
    valid_lags = lags[lags < len(lead1) // 4]
    O = []
    for lag in valid_lags:
        mi = mutual_information(lead1[:-lag], lead2[lag:])
        O.append(mi)
    if len(O) < 4: return None, None
    return np.array(O), valid_lags.astype(float)


# =============== O20: DC vs Phasenraum-Tiefe ===============
def deceleration_capacity(rr, s):
    rr = np.asarray(rr, float); N = len(rr)
    anchors = [i for i in range(s, N - s) if rr[i] > rr[i-1]]
    if len(anchors) < 5: return float('nan')
    vals = [(rr[a:a+s].mean() - rr[a-s:a].mean()) for a in anchors if a-s >= 0 and a+s < N]
    return float(np.mean(vals)) if vals else float('nan')


def observable_O20(rr):
    s_values = np.array([1, 2, 3, 4, 5, 6, 8, 10])
    O = np.array([deceleration_capacity(rr, s) for s in s_values])
    if np.all(np.isnan(O)): return None, None
    return O, s_values.astype(float)


# =============== Hauptanalyse pro Record ===============

def analyze_record(rec, pn_dir):
    try:
        hdr = wfdb.rdheader(rec, pn_dir=pn_dir)
        ann = wfdb.rdann(rec, "atr", pn_dir=pn_dir)
        rc = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
               if ann.aux_note[i] and ann.aux_note[i].strip()]
        eps = find_segments(rc, hdr.sig_len, hdr.fs, MIN_SEGMENT_S)
        af = [e for e in eps if e[2] == "AF"]
        sr = [e for e in eps if e[2] == "SR"]
        # Begrenze auf max 5 Segmente pro Zustand für Compute
        af = af[:5]; sr = sr[:5]
        if not af or not sr:
            return {"id": rec, "excluded": True, "reason": f"AF={len(af)} SR={len(sr)}"}
        per_obs = {"AF": {"O5": [], "O11": [], "O13": [], "O20": []},
                   "SR": {"O5": [], "O11": [], "O13": [], "O20": []}}
        for s, e, state in af + sr:
            sig, _ = wfdb.rdsamp(rec, sampfrom=s, sampto=e, pn_dir=pn_dir, channels=[0, 1])
            x1 = sig[:, 0]; x2 = sig[:, 1] if sig.shape[1] > 1 else x1
            fs = hdr.fs
            # Bandpass + z-norm
            sos = scisig.butter(4, [0.5, 40], btype="band", fs=fs, output="sos")
            x1 = scisig.sosfiltfilt(sos, x1); x2 = scisig.sosfiltfilt(sos, x2)
            x1 = (x1 - x1.mean()) / (x1.std() + 1e-12)
            x2 = (x2 - x2.mean()) / (x2.std() + 1e-12)
            # RR + peaks
            rr, peaks = get_rr_from_signal(x1, fs)
            if rr is None: continue
            # O5
            O, sigmas = observable_O5(rr)
            if O is not None:
                sc = sigma_c_protocol(O, sigmas)
                if sc: per_obs[state]["O5"].append(sc)
            # O11
            O, sigmas = observable_O11(x1, peaks, fs)
            if O is not None:
                sc = sigma_c_protocol(O, sigmas)
                if sc: per_obs[state]["O11"].append(sc)
            # O13
            O, sigmas = observable_O13(x1, x2)
            if O is not None:
                sc = sigma_c_protocol(O, sigmas)
                if sc: per_obs[state]["O13"].append(sc)
            # O20
            O, sigmas = observable_O20(rr)
            if O is not None:
                sc = sigma_c_protocol(O, sigmas)
                if sc: per_obs[state]["O20"].append(sc)
        # Aggregate
        agg = {}
        for obs in ["O5", "O11", "O13", "O20"]:
            if not per_obs["AF"][obs] or not per_obs["SR"][obs]: continue
            agg[obs] = {
                "sigma_c_AF": float(np.mean([r["sigma_c"] for r in per_obs["AF"][obs]])),
                "sigma_c_SR": float(np.mean([r["sigma_c"] for r in per_obs["SR"][obs]])),
                "kappa_AF": float(np.mean([r["kappa"] for r in per_obs["AF"][obs] if not np.isnan(r["kappa"])])),
                "kappa_SR": float(np.mean([r["kappa"] for r in per_obs["SR"][obs] if not np.isnan(r["kappa"])])),
            }
            agg[obs]["delta"] = agg[obs]["sigma_c_AF"] - agg[obs]["sigma_c_SR"]
        if not agg: return {"id": rec, "excluded": True, "reason": "no obs valid"}
        return {"id": rec, "excluded": False, "n_AF_seg": len(af), "n_SR_seg": len(sr), "obs": agg}
    except Exception as e:
        return {"id": rec, "excluded": True, "reason": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    pn_dir = "mitdb"
    print(f"B+C: mitdb-Replikation (O5, O11, O13, O20) + neue Morphologie\n", flush=True)
    print(f"AF-Records: {MITDB_AF_RECORDS}\n", flush=True)
    results = []
    t0 = time.time()
    for rec in MITDB_AF_RECORDS:
        tt = time.time()
        res = analyze_record(rec, pn_dir)
        if res.get("excluded"):
            print(f"  {rec}: EXCL ({res.get('reason')})", flush=True)
        else:
            obs = res["obs"]
            line = f"  {rec}: "
            for o in ["O5", "O11", "O13", "O20"]:
                if o in obs:
                    line += f"{o}(Δ={obs[o]['delta']:+.3f},κ_AF={obs[o]['kappa_AF']:.1f}) "
                else:
                    line += f"{o}(--) "
            line += f"({time.time()-tt:.0f}s)"
            print(line, flush=True)
        results.append(res)

    # Statistik
    print("\n" + "=" * 90, flush=True)
    print("REPLIKATIONS-STATISTIK (mitdb, n=7 records)", flush=True)
    print("=" * 90, flush=True)
    summary = {}
    for obs in ["O5", "O11", "O13", "O20"]:
        deltas = []
        kappa_AF = []; kappa_SR = []
        for r in results:
            if r.get("excluded"): continue
            o = r["obs"].get(obs)
            if not o: continue
            deltas.append(o["delta"])
            if not np.isnan(o["kappa_AF"]): kappa_AF.append(o["kappa_AF"])
            if not np.isnan(o["kappa_SR"]): kappa_SR.append(o["kappa_SR"])
        if len(deltas) < 3:
            print(f"\n{obs}: insufficient n ({len(deltas)})", flush=True)
            summary[obs] = {"n": len(deltas), "insufficient": True}
            continue
        deltas = np.array(deltas)
        try:
            w, p = wilcoxon(deltas)
        except Exception:
            w, p = float('nan'), float('nan')
        sd = deltas.std(ddof=1)
        d = deltas.mean() / sd if sd > 0 else float('nan')
        print(f"\n{obs}: n={len(deltas)}", flush=True)
        print(f"  Mean Δ: {deltas.mean():+.4f}  Median Δ: {np.median(deltas):+.4f}  SD: {sd:.4f}", flush=True)
        print(f"  Direction (Δ>0): {int((deltas>0).sum())}/{len(deltas)}", flush=True)
        print(f"  Wilcoxon p={p:.4f}; Cohen's d={d:.3f}", flush=True)
        if kappa_AF:
            print(f"  Median κ_AF={np.median(kappa_AF):.2f}, κ_SR={np.median(kappa_SR):.2f}", flush=True)
        passes_replication = (abs(d) >= 0.3 and p < 0.05) if not np.isnan(p) else False
        print(f"  Pre-Reg-Replikation (|d|≥0.3 AND p<0.05): {'JA' if passes_replication else 'NEIN'}", flush=True)
        summary[obs] = {"n": int(len(deltas)),
                          "mean_delta": float(deltas.mean()),
                          "wilcoxon_p": float(p) if not np.isnan(p) else None,
                          "cohens_d": float(d) if not np.isnan(d) else None,
                          "n_positive_direction": int((deltas>0).sum()),
                          "passes_replication": bool(passes_replication)}

    out = OUT / "replication_bc_results.json"
    # Konvertiere alles zu pure-Python types
    def to_py(o):
        if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
        if isinstance(o, list): return [to_py(x) for x in o]
        if isinstance(o, (np.bool_, bool)): return bool(o)
        if isinstance(o, (np.integer, int)): return int(o)
        if isinstance(o, (np.floating, float)): return float(o)
        return o
    with open(out, "w") as f:
        json.dump(to_py({"summary": summary, "per_record": results}), f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
