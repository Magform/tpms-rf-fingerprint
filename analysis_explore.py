#!/usr/bin/env python3
"""
Task 1 - test candidate fingerprint features on the bursts already captured.

For every labelled burst (ground-truth sensor ID from the decode) it measures,
besides the carrier offset already used:
  * deviation_hz   - FSK tone spacing (modulator)
  * baud_hz        - symbol/clock rate, from the edge-rate spectral line
                     (driven by the MCU timing, not the radio crystal)
  * tone_asym_hz   - upper-tone width minus lower-tone width (modulator)

Then, per feature, it reports how useful it is for telling sensors apart:
  ratio = (std of per-sensor means) / (mean within-sensor std)
A ratio >> 1 means the feature separates sensors; a feature only helps on top
of CFO if it ALSO has low |correlation| with CFO (adds a new dimension).

Only sensors heard >= 2 times contribute a within-sensor std.
NOTE: with the present data that is a handful of sensors, all bursts seconds
apart, so this ranks candidates - it does not prove across-day stability.

  python3 analysis_explore.py
  python3 analysis_explore.py --features results/analysis/all/features.csv
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import rf_dna  # noqa: E402


def tone_stats(burst, rate):
    """Per-tone centre and spectral width for an FSK burst.
    Returns (c_lo, c_hi, width_lo, width_hi) in Hz, or None if not two-tone."""
    nper = min(4096, 1 << int(np.log2(max(len(burst), 64))))
    fr, p = rf_dna.signal.welch(burst, fs=rate, nperseg=nper,
                                return_onesided=False)
    fr, p = np.fft.fftshift(fr), np.fft.fftshift(p)
    p[np.abs(fr) < 2e3] = 0
    ps = np.convolve(p, np.ones(5) / 5, "same")
    i1 = int(np.argmax(ps))
    far = (np.abs(fr - fr[i1]) > 15e3) & (np.abs(fr - fr[i1]) < 200e3)
    i2 = int(np.argmax(np.where(far, ps, 0)))
    if ps[i2] < 0.25 * ps[i1]:
        return None
    out = []
    for i in (i1, i2):
        m = np.abs(fr - fr[i]) < 10e3
        w = p[m] / (p[m].sum() + 1e-30)
        c = float((fr[m] * w).sum())
        width = float(np.sqrt(((fr[m] - c) ** 2 * w).sum()))
        out.append((c, width))
    out.sort()                                   # by centre: low tone first
    (c_lo, w_lo), (c_hi, w_hi) = out
    return c_lo, c_hi, w_lo, w_hi


def baud_hz(burst, rate, cfo, mod):
    """Symbol/clock rate from the spectral line of the edge-impulse train.

    Demodulate to a +/-1 symbol stream (FSK: side of carrier; ASK: side of
    half-amplitude), place an impulse at every transition, and take the
    strongest spectral line in 2-60 kHz. Robust to random payload data."""
    amp = np.abs(burst)
    steady = np.median(amp[len(amp) // 4:])
    if mod == "FSK":
        f = rf_dna.inst_freq(burst, rate)
        s = np.sign(f - cfo)
    else:
        s = np.sign(amp - 0.5 * steady)[1:]      # align length with inst_freq
    strong = amp[1:] > 0.4 * steady
    s = np.where(strong, s, 0)
    e = (np.abs(np.diff(s)) > 0).astype(float)
    if e.sum() < 5:
        return float("nan")
    E = np.abs(np.fft.rfft(e - e.mean()))
    fr = np.fft.rfftfreq(len(e), 1 / rate)
    band = (fr > 2e3) & (fr < 60e3)
    if not band.any():
        return float("nan")
    return float(fr[band][np.argmax(E[band])])


def measure(path):
    iq, rate, fc = rf_dna.load_iq(path)
    start, end, env, noise = rf_dna.segment(iq, rate)
    burst = iq[start:end]
    if len(burst) < int(rate * 200e-6):
        return None
    cfo, dev, mod = rf_dna.cfo_psd(burst, rate)
    row = {"cfo_hz": cfo, "deviation_hz": dev, "mod": mod,
           "baud_hz": baud_hz(burst, rate, cfo, mod)}
    ts = tone_stats(burst, rate) if mod == "FSK" else None
    row["tone_asym_hz"] = (ts[3] - ts[2]) if ts else float("nan")
    return row


def ratio_report(rows, feats):
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    multi = {k: v for k, v in by.items() if len(v) >= 2}
    print(f"{len(rows)} labelled bursts, {len(by)} sensors, "
          f"{len(multi)} with >=2 bursts\n")
    print(f"{'feature':14s} {'between_std':>12s} {'within_std':>11s} "
          f"{'ratio':>7s} {'corr_cfo':>9s}  n_sensors")
    cfo_means = None
    for f in feats:
        means, withins, allv, cfov = [], [], [], []
        for k, v in by.items():
            x = np.array([r[f] for r in v], float)
            x = x[~np.isnan(x)]
            if len(x):
                means.append(x.mean())
                c = np.array([r["cfo_hz"] for r in v], float)
                allv.append(x.mean())
                cfov.append(np.nanmean(c))
            if k in multi and len(x) >= 2:
                withins.append(np.std(x))
        between = np.std(means) if len(means) > 1 else float("nan")
        within = np.mean(withins) if withins else float("nan")
        corr = (np.corrcoef(allv, cfov)[0, 1]
                if len(allv) > 2 and np.std(allv) > 0 else float("nan"))
        print(f"{f:14s} {between:12.0f} {within:11.0f} "
              f"{between / within if within else float('nan'):7.1f} "
              f"{corr:9.2f}  {len(means)}")
    print("\nratio = separation power (higher better); a feature adds a NEW "
          "axis\nbeyond CFO only when |corr_cfo| is also low.")


def fsk_only(rows):
    return [r for r in rows if r.get("mod") == "FSK"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=os.path.join(
        REPO, "results", "analysis", "all", "features.csv"))
    ap.add_argument("--data", default=os.path.join(REPO, "results", "tpms_data"))
    ap.add_argument("--out", default=os.path.join(
        REPO, "results", "analysis", "explore_features.csv"))
    a = ap.parse_args()

    src = list(csv.DictReader(open(a.features)))
    rows = []
    for r in src:
        if not r.get("label"):
            continue
        path = os.path.join(a.data, r["file"])
        if not os.path.exists(path):
            continue
        m = measure(path)
        if m:
            m["label"] = r["label"]
            m["file"] = r["file"]
            rows.append(m)

    with open(a.out, "w", newline="") as f:
        cols = ["file", "label", "mod", "cfo_hz", "deviation_hz", "baud_hz",
                "tone_asym_hz"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("=== ALL labelled bursts ===")
    ratio_report(rows, ["cfo_hz", "deviation_hz", "baud_hz"])
    print("\n=== FSK bursts only (tone_asym defined) ===")
    ratio_report(fsk_only(rows),
                 ["cfo_hz", "deviation_hz", "baud_hz", "tone_asym_hz"])
    print(f"\nper-burst values -> {a.out}")


if __name__ == "__main__":
    main()
