"""
Pilot: σ_c on raw EKG wavelet, ltafdb AF vs SR, within-subject design.

Pre-registered in PRE_REGISTRATION.md, hypothesis H1:
  paired Cohen's d (σ_c_AF − σ_c_SR) >= 0.5 with Wilcoxon p < 0.01.
"""
import wfdb
import numpy as np
import pywt
import json
import time
from scipy import signal as scisig
from scipy.stats import wilcoxon
from pathlib import Path

OUT = Path(__file__).parent.parent / "resultate"
OUT.mkdir(exist_ok=True)

# Wavelet-Skalen-Grid: 32 log-spaced Skalen, Periode 8ms bis 1s
# Bei fs=128, scale entspricht ungefähr fs/freq für Morlet.
# Wir definieren scales als period_target * fs / center_freq_morlet
FS = 128
PERIODS_S = np.logspace(np.log10(0.008), np.log10(1.0), 32)
# Morlet center frequency for cmor1.5-1.0
WAVELET = "cmor1.5-1.0"
CENTER_FREQ = pywt.central_frequency(WAVELET)  # in normalized units
SCALES = CENTER_FREQ * FS * PERIODS_S  # converts target period to scale param

print(f"Wavelet: {WAVELET}, center_freq = {CENTER_FREQ:.4f}")
print(f"Period grid (s): {PERIODS_S[0]:.3f} ... {PERIODS_S[-1]:.3f}, n={len(PERIODS_S)}")


def find_episodes(rhythm_changes, sample_max, fs, min_duration_s=300):
    """Identifiziere AF und SR Episoden aus Rhythmus-Annotationen.
    Returns: list of (start, end, rhythm)"""
    episodes = []
    if not rhythm_changes: return episodes
    rhythm_changes = sorted(rhythm_changes, key=lambda x: x[0])
    for i, (s, r) in enumerate(rhythm_changes):
        if i + 1 < len(rhythm_changes):
            e = rhythm_changes[i+1][0]
        else:
            e = sample_max
        duration = (e - s) / fs
        if duration < min_duration_s: continue
        # Klassifiziere
        if "AFIB" in r:
            episodes.append((s, e, "AF"))
        elif r in ["(N", "N"]:
            episodes.append((s, e, "SR"))
        # andere (VT, etc.) ueberspringen
    return episodes


def extract_5min_segment(record_id, pn_dir, sample_start, fs):
    """Extrahiere 5-min-Segment ab sample_start, Kanal 0."""
    sampto = sample_start + int(300 * fs)
    sig, _ = wfdb.rdsamp(record_id, sampfrom=sample_start, sampto=sampto, pn_dir=pn_dir, channels=[0])
    return sig.flatten()


def preprocess(x, fs=128):
    """Bandpass 0.5-40 Hz, z-normalize."""
    sos = scisig.butter(4, [0.5, 40], btype="band", fs=fs, output="sos")
    y = scisig.sosfiltfilt(sos, x)
    y = (y - y.mean()) / (y.std() + 1e-12)
    return y


def compute_observable(x, scales, wavelet=WAVELET, fs=128):
    """O(σ) = Var_t[|W(σ,t)|²] auf CWT-Koeffizienten."""
    coeffs, freqs = pywt.cwt(x, scales, wavelet, sampling_period=1.0/fs)
    power = np.abs(coeffs) ** 2  # shape (n_scales, n_samples)
    O = np.var(power, axis=1, ddof=1)
    return O, freqs


def sigma_c_protocol(O, periods):
    """Paper-faithful: chi via central diff, sigma_c = argmax interior, kappa."""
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
    return {"sigma_c": float(periods[peak_idx]), "kappa": peak_val/median_others,
            "chi_peak": peak_val, "peak_idx": peak_idx}


def analyze_subject(record_id, pn_dir, max_segments_per_state=3):
    """Pro Subjekt: extrahiere bis zu 3 AF + 3 SR 5-min-Segmente,
    berechne σ_c je Segment, Mittelwert pro Zustand."""
    try:
        hdr = wfdb.rdheader(record_id, pn_dir=pn_dir)
        ann = wfdb.rdann(record_id, "atr", pn_dir=pn_dir)
        rhythm_changes = [(ann.sample[i], ann.aux_note[i]) for i in range(len(ann.sample))
                           if ann.aux_note[i] not in ("", None) and ann.aux_note[i].strip()]
        episodes = find_episodes(rhythm_changes, hdr.sig_len, hdr.fs, min_duration_s=300)
        af_eps = [e for e in episodes if e[2] == "AF"]
        sr_eps = [e for e in episodes if e[2] == "SR"]
        if len(af_eps) < 1 or len(sr_eps) < 1:
            return {"id": record_id, "excluded": True, "reason": "no_AF_or_no_SR_eligible"}

        # Sortiere nach Dauer absteigend, nimm bis zu n
        af_eps.sort(key=lambda e: -(e[1]-e[0]))
        sr_eps.sort(key=lambda e: -(e[1]-e[0]))
        af_eps = af_eps[:max_segments_per_state]
        sr_eps = sr_eps[:max_segments_per_state]

        results_state = {"AF": [], "SR": []}
        for episode in af_eps + sr_eps:
            s, e, state = episode
            # Mitte nehmen: 5-min-Segment ab s + 30s buffer
            seg_start = s + int(30 * hdr.fs)
            x = extract_5min_segment(record_id, pn_dir, seg_start, hdr.fs)
            if len(x) < int(300 * hdr.fs):
                continue
            x = preprocess(x, fs=hdr.fs)
            O, freqs = compute_observable(x, SCALES, fs=hdr.fs)
            sc = sigma_c_protocol(O, PERIODS_S)
            if sc is None: continue
            results_state[state].append(sc)

        if not results_state["AF"] or not results_state["SR"]:
            return {"id": record_id, "excluded": True, "reason": "no_valid_segments"}

        sigma_c_AF = float(np.mean([r["sigma_c"] for r in results_state["AF"]]))
        sigma_c_SR = float(np.mean([r["sigma_c"] for r in results_state["SR"]]))
        kappa_AF = float(np.mean([r["kappa"] for r in results_state["AF"] if not np.isnan(r["kappa"])]))
        kappa_SR = float(np.mean([r["kappa"] for r in results_state["SR"] if not np.isnan(r["kappa"])]))
        return {"id": record_id, "excluded": False,
                "n_AF_segments": len(results_state["AF"]),
                "n_SR_segments": len(results_state["SR"]),
                "sigma_c_AF": sigma_c_AF, "sigma_c_SR": sigma_c_SR,
                "kappa_AF": kappa_AF, "kappa_SR": kappa_SR,
                "delta_sigma_c": sigma_c_AF - sigma_c_SR}
    except Exception as e:
        return {"id": record_id, "excluded": True, "reason": f"{type(e).__name__}: {str(e)[:100]}"}


def main():
    pn_dir = "ltafdb"
    recs = wfdb.get_record_list(pn_dir)
    print(f"\nltafdb: {len(recs)} Patienten — vollstaendiger Lauf\n", flush=True)

    results = []
    t0 = time.time()
    for r in recs:
        tt = time.time()
        res = analyze_subject(r, pn_dir)
        if res.get("excluded"):
            print(f"  {r}: EXCL ({res.get('reason')})")
        else:
            print(f"  {r}: σ_c_AF={res['sigma_c_AF']:.4f}s "
                  f"σ_c_SR={res['sigma_c_SR']:.4f}s  Δ={res['delta_sigma_c']:+.4f}s  "
                  f"κ_AF={res['kappa_AF']:.2f} κ_SR={res['kappa_SR']:.2f}  "
                  f"({time.time()-tt:.0f}s)")
        results.append(res)

    valid = [r for r in results if not r.get("excluded")]
    print(f"\nValid: {len(valid)}/{len(results)}")
    if len(valid) >= 3:
        deltas = np.array([r["delta_sigma_c"] for r in valid])
        print(f"Mean Δσ_c (AF − SR): {deltas.mean():+.4f}s")
        print(f"Direction (AF > SR?): {(deltas > 0).sum()}/{len(deltas)}")
        if len(deltas) >= 3:
            try:
                w, p = wilcoxon(deltas)
                print(f"Wilcoxon (paired): W={w}, p={p:.4f}")
            except Exception as e:
                print(f"Wilcoxon error: {e}")

    out = OUT / "pilot_results.json"
    with open(out, "w") as f:
        json.dump({"pilot_results": results, "config": {"wavelet": WAVELET,
                    "n_periods": int(len(PERIODS_S)),
                    "period_min": float(PERIODS_S[0]),
                    "period_max": float(PERIODS_S[-1])}}, f, indent=2)
    print(f"\nSaved: {out}, total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
