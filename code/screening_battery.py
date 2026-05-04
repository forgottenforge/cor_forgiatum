"""
Screening-Batterie: vier weitere Observables auf ltafdb AF vs SR within-subject.
Pre-registriert in PRE_REGISTRATION_SCREENING.md.
"""
import wfdb, numpy as np, json, time
from scipy import signal as scisig
from scipy.stats import wilcoxon
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"


# =================== Generische Werkzeuge ===================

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


def get_rr_from_segment(record_id, sampfrom, sampto, pn_dir):
    """Lade RR-Intervalle in einem Segment via QRS detection on raw signal."""
    sig, fields = wfdb.rdsamp(record_id, sampfrom=sampfrom, sampto=sampto, pn_dir=pn_dir, channels=[0])
    x = sig.flatten()
    fs = fields["fs"]
    # Bandpass + Pan-Tompkins-style
    sos = scisig.butter(4, [5, 15], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    dy = np.diff(y, prepend=y[0])
    sq = dy ** 2
    win = max(int(0.15 * fs), 5)
    ma = np.convolve(sq, np.ones(win)/win, mode='same')
    threshold = 0.4 * np.max(ma)
    if threshold <= 0: return None
    peaks, _ = scisig.find_peaks(ma, height=threshold, distance=int(0.2 * fs))
    if len(peaks) < 50: return None
    rr = np.diff(peaks) / fs
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    return rr


def sigma_c_protocol(O, sigmas):
    """Paper-faithful χ via central diff on log-σ axis."""
    log_s = np.log10(sigmas)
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


# =================== O4: Multifractal Singularity Spectrum ===================

def mfdfa_tau(rr, q_values, scales=None):
    """Kantelhardt 2002 MF-DFA tau(q) Skalierungsfunktion."""
    if scales is None:
        scales = np.array([8, 12, 16, 24, 32, 48, 64], dtype=int)
    rr = np.asarray(rr, float)
    if len(rr) < max(scales) * 2: return None
    y = np.cumsum(rr - rr.mean())
    Fq = []
    for q in q_values:
        Fs = []
        for n in scales:
            n_seg = len(y) // n
            if n_seg < 2: continue
            F2 = []
            for i in range(n_seg):
                seg = y[i*n:(i+1)*n]
                t = np.arange(n)
                poly = np.polyfit(t, seg, 1)
                F2.append(np.mean((seg - np.polyval(poly, t))**2))
            F2 = np.array(F2)
            if q == 0:
                Fq_n = np.exp(0.5 * np.mean(np.log(F2 + 1e-12)))
            else:
                Fq_n = np.mean(F2 ** (q/2)) ** (1/q)
            Fs.append(Fq_n)
        if len(Fs) < 3: return None
        # h(q) = slope of log Fs vs log scales
        log_n = np.log(scales[:len(Fs)])
        log_F = np.log(np.array(Fs) + 1e-12)
        h_q, _ = np.polyfit(log_n, log_F, 1)
        Fq.append(h_q)
    return np.array(Fq)


def observable_O4(rr):
    """O(q) = h(q) (Holder-Exponent als Funktion von q)."""
    q_values = np.linspace(-4, 4, 17)
    h = mfdfa_tau(rr, q_values)
    if h is None: return None, None
    return h, q_values


# =================== O5: SampEn(m)-Sweep ===================

def sample_entropy(x, m, r):
    x = np.asarray(x, float)
    N = len(x)
    if N <= m: return float('nan')
    if N > 2000:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(N, 2000, replace=False))
        x = x[idx]
        N = len(x)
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
    """O(m) = SampEn(rr, m, r=0.2*SD) für m=1..8, 10."""
    m_values = np.array([1, 2, 3, 4, 5, 6, 8, 10])
    r = 0.2 * rr.std()
    O = np.array([sample_entropy(rr, m, r) for m in m_values])
    return O, m_values.astype(float)


# =================== O13: Mutual Info between Leads vs Lag ===================

def mutual_information(x, y, bins=16):
    """Schaetz MI mit Histogramm."""
    x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y = (y - y.min()) / (y.max() - y.min() + 1e-12)
    xb = np.minimum((x * bins).astype(int), bins - 1)
    yb = np.minimum((y * bins).astype(int), bins - 1)
    joint = np.zeros((bins, bins))
    for a, b in zip(xb, yb):
        joint[a, b] += 1
    joint /= joint.sum()
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)
    mi = 0.0
    for i in range(bins):
        for j in range(bins):
            if joint[i, j] > 0:
                mi += joint[i, j] * np.log(joint[i, j] / (px[i] * py[j] + 1e-12))
    return float(mi)


def observable_O13(record_id, sampfrom, sampto, pn_dir, fs):
    """O(lag) = MI(lead1[t], lead2[t+lag])."""
    try:
        sig, _ = wfdb.rdsamp(record_id, sampfrom=sampfrom, sampto=sampto, pn_dir=pn_dir, channels=[0, 1])
        if sig.shape[1] < 2: return None, None
    except Exception:
        return None, None
    lead1 = sig[:, 0]
    lead2 = sig[:, 1]
    lags = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256])  # samples
    O = []
    for lag in lags:
        if lag >= len(lead1): O.append(np.nan); continue
        mi = mutual_information(lead1[:-lag], lead2[lag:])
        O.append(mi)
    return np.array(O), lags.astype(float)


# =================== O20: DC vs Phasenraum-Tiefe ===================

def deceleration_capacity(rr, T):
    """Bauer 2006 PRSA-DC mit anchor depth T."""
    rr = np.asarray(rr, float)
    N = len(rr)
    s = T  # window length around anchor
    anchors = []
    for i in range(s, N - s):
        if rr[i] > rr[i-1]: anchors.append(i)
    if len(anchors) < 5: return float('nan')
    vals = []
    for a in anchors:
        if a-s < 0 or a+s >= N: continue
        # PRSA windows of length 2s+1 around anchor
        # DC = (X(0) + X(1) - X(-1) - X(-2)) / 4 mit T=2 als Standard
        # Für variable T: gemittelte Differenz innerhalb T-Window
        vals.append((rr[a:a+s].mean() - rr[a-s:a].mean()))
    return float(np.mean(vals)) if vals else float('nan')


def observable_O20(rr):
    """O(s) = DC mit anchor-window Tiefe s."""
    s_values = np.array([1, 2, 3, 4, 5, 6, 8, 10])
    O = np.array([deceleration_capacity(rr, s) for s in s_values])
    return O, s_values.astype(float)


# =================== Hauptanalyse ===================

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
            return {"id": record_id, "excluded": True}
        # Pro Segment: jedes der vier Observables
        results = {"AF": {"O4": [], "O5": [], "O13": [], "O20": []},
                   "SR": {"O4": [], "O5": [], "O13": [], "O20": []}}
        for s, e, state in af + sr:
            seg_start = s + int(30 * hdr.fs)
            sampto = seg_start + int(300 * hdr.fs)
            # Get RR for O4, O5, O20
            rr = get_rr_from_segment(record_id, seg_start, sampto, pn_dir)
            if rr is None: continue
            # O4
            O4, q_vals = observable_O4(rr)
            if O4 is not None:
                sc = sigma_c_protocol(O4, q_vals + 5)  # shift to positive for log
                if sc: results[state]["O4"].append(sc)
            # O5
            O5, m_vals = observable_O5(rr)
            if O5 is not None and not np.all(np.isnan(O5)):
                sc = sigma_c_protocol(O5, m_vals)
                if sc: results[state]["O5"].append(sc)
            # O13
            O13, lag_vals = observable_O13(record_id, seg_start, sampto, pn_dir, hdr.fs)
            if O13 is not None and not np.all(np.isnan(O13)):
                sc = sigma_c_protocol(O13, lag_vals)
                if sc: results[state]["O13"].append(sc)
            # O20
            O20, s_vals = observable_O20(rr)
            if O20 is not None and not np.all(np.isnan(O20)):
                sc = sigma_c_protocol(O20, s_vals)
                if sc: results[state]["O20"].append(sc)
        # Aggregate per observable
        aggregated = {}
        for obs in ["O4", "O5", "O13", "O20"]:
            if not results["AF"][obs] or not results["SR"][obs]: continue
            sc_AF = float(np.mean([r["sigma_c"] for r in results["AF"][obs]]))
            sc_SR = float(np.mean([r["sigma_c"] for r in results["SR"][obs]]))
            kappa_AF = float(np.mean([r["kappa"] for r in results["AF"][obs] if not np.isnan(r["kappa"])]))
            kappa_SR = float(np.mean([r["kappa"] for r in results["SR"][obs] if not np.isnan(r["kappa"])]))
            aggregated[obs] = {"sigma_c_AF": sc_AF, "sigma_c_SR": sc_SR,
                               "kappa_AF": kappa_AF, "kappa_SR": kappa_SR,
                               "delta": sc_AF - sc_SR}
        if not aggregated: return {"id": record_id, "excluded": True, "reason": "no obs valid"}
        return {"id": record_id, "excluded": False, "obs": aggregated}
    except Exception as e:
        return {"id": record_id, "excluded": True, "reason": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    pn_dir = "ltafdb"
    recs = wfdb.get_record_list(pn_dir)
    print(f"Screening: 4 zusätzliche Observables auf ltafdb (n={len(recs)})\n", flush=True)
    results = []
    t0 = time.time()
    for r in recs:
        tt = time.time()
        res = analyze_subject(r, pn_dir)
        if res.get("excluded"):
            print(f"  {r}: EXCL", flush=True)
        else:
            obs = res["obs"]
            line = f"  {r}: "
            for o in ["O4", "O5", "O13", "O20"]:
                if o in obs:
                    line += f"{o}(σ_c-AF={obs[o]['sigma_c_AF']:.3f},Δ={obs[o]['delta']:+.3f},κ_AF={obs[o]['kappa_AF']:.1f}) "
                else:
                    line += f"{o}(--) "
            line += f"({time.time()-tt:.0f}s)"
            print(line, flush=True)
        results.append(res)

    # Aggregate per observable
    print("\n" + "=" * 90, flush=True)
    print("STATISTIK pro Observable", flush=True)
    print("=" * 90, flush=True)
    summary = {}
    for obs in ["O4", "O5", "O13", "O20"]:
        deltas = []
        kappa_AF_list = []; kappa_SR_list = []
        for r in results:
            if r.get("excluded"): continue
            o = r["obs"].get(obs)
            if not o: continue
            deltas.append(o["delta"])
            if not np.isnan(o["kappa_AF"]): kappa_AF_list.append(o["kappa_AF"])
            if not np.isnan(o["kappa_SR"]): kappa_SR_list.append(o["kappa_SR"])
        if len(deltas) < 5:
            print(f"\n{obs}: insufficient n ({len(deltas)})")
            continue
        deltas = np.array(deltas)
        try:
            w, p = wilcoxon(deltas)
        except Exception:
            w, p = float('nan'), float('nan')
        sd = deltas.std(ddof=1)
        d = deltas.mean() / sd if sd > 0 else float('nan')
        n_pos = int((deltas > 0).sum())
        med_kappa_AF = np.median(kappa_AF_list) if kappa_AF_list else float('nan')
        med_kappa_SR = np.median(kappa_SR_list) if kappa_SR_list else float('nan')
        print(f"\n{obs}: n={len(deltas)}", flush=True)
        print(f"  Mean Δ: {deltas.mean():+.4f}  Median Δ: {np.median(deltas):+.4f}  SD: {sd:.4f}", flush=True)
        print(f"  Direction (Δ>0): {n_pos}/{len(deltas)}", flush=True)
        print(f"  Wilcoxon p={p:.4f}; Cohen's d={d:.3f}", flush=True)
        print(f"  Median κ_AF={med_kappa_AF:.2f}, κ_SR={med_kappa_SR:.2f}", flush=True)
        # Bonferroni-Schwelle: p < 0.0025
        passes_bonferroni = abs(d) >= 0.5 and p < 0.0025
        print(f"  Pre-Reg (|d|≥0.5 AND p<0.0025): {'JA' if passes_bonferroni else 'NEIN'}", flush=True)
        summary[obs] = {"n": len(deltas), "mean_delta": float(deltas.mean()),
                          "wilcoxon_p": float(p) if not np.isnan(p) else None,
                          "cohens_d": float(d) if not np.isnan(d) else None,
                          "median_kappa_AF": float(med_kappa_AF),
                          "median_kappa_SR": float(med_kappa_SR),
                          "passes_bonferroni": passes_bonferroni}

    out = OUT / "screening_battery_results.json"
    with open(out, "w") as f:
        json.dump({"summary": summary, "per_subject": results}, f, indent=2)
    print(f"\nGespeichert: {out}, total: {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
