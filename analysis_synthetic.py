#!/usr/bin/env python3
"""
Check the CFO estimators of rf_dna.py on synthetic bursts with a known carrier:
Manchester CPFSK (spectral midpoint vs decision-directed fit) and OOK frames
(longest pulse vs whole frame).

  python3 analysis_synthetic.py      -> results/analysis/synthetic.json
"""
import json
import os
import sys

import numpy as np
from scipy import signal

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import rf_dna as R  # noqa: E402

OUT = os.path.join(REPO, "results", "analysis", "synthetic.json")
RATE = 2.048e6


def nrz_exact(chips, chip_rate, jitter_s, rng):
    """Mean NRZ level over each sample interval, with continuous-time chip edges."""
    lev = np.where(np.asarray(chips) > 0, 1.0, -1.0)
    edges = np.arange(len(lev) + 1) * RATE / chip_rate
    edges = edges + rng.normal(0, jitter_s * RATE, len(edges))
    n = int(np.floor(edges[-1]))
    cum = np.r_[0.0, np.cumsum(lev * np.diff(edges))]
    t = np.arange(n + 1, dtype=float)
    j = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(lev) - 1)
    return np.diff(cum[j] + lev[j] * (t - edges[j]))


def manchester(rng, n_bits=64):
    bits = rng.integers(0, 2, n_bits)
    return np.r_[np.tile([1, 0], 16), [1, 1, 1, 0, 0, 0],
                 [c for b in bits for c in ((1, 0) if b else (0, 1))]]


def place(sig, snr_db, rng, dc=0.02):
    pad = int(2e-3 * RATE)
    x = np.zeros(len(sig) + 2 * pad, complex)
    x[pad:pad + len(sig)] = sig
    p = np.mean(np.abs(sig) ** 2)
    noise = (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x))) \
        * np.sqrt(p * 10 ** (-snr_db / 10) / 2)
    return (x + noise + dc).astype(np.complex64)


def fsk_burst(rng, cfo, snr_db, jitter_s=0.0, dev=40.4e3, chip_rate=19230.0):
    nrz = nrz_exact(manchester(rng), chip_rate, jitter_s, rng)
    g = signal.windows.gaussian(49, 6)
    f = cfo + dev * np.convolve(nrz, g / g.sum(), "same")
    return place(np.exp(2j * np.pi * np.cumsum(f) / RATE), snr_db, rng)


def ook_frame(rng, cfo, snr_db, chip_rate=8200.0, n_bits=110):
    on = (nrz_exact(manchester(rng, n_bits), chip_rate, 0.0, rng) + 1) / 2
    env = np.convolve(on, np.ones(5) / 5, "same")
    ph = 2 * np.pi * cfo * np.arange(len(env)) / RATE
    return place(env * np.exp(1j * ph), snr_db, rng)


def stats(err):
    err = np.asarray(err)
    return {"bias": float(err.mean()), "std": float(err.std()), "n": int(len(err))}


def main(trials=25):
    out = {"fsk": {}, "ook": {}}
    for jit in (0.0, 50e-9):
        for snr in (12, 18, 25):
            rng = np.random.default_rng(9)
            e_spec, e_da = [], []
            for _ in range(trials):
                cfo = rng.uniform(-20e3, 20e3)
                iq = fsk_burst(rng, cfo, snr, jit)
                seg = R.segment(iq, RATE, "FSK")
                b = R.remove_dc(iq, seg["noise_mask"])[seg["start"]:seg["end"]]
                e_spec.append(R.cfo_psd(iq[seg["start"]:seg["end"]], RATE, "FSK")[0] - cfo)
                e_da.append(R.fsk_estimate(b, RATE)[0] - cfo)
            key = f"jitter{int(jit * 1e9)}ns_snr{snr}"
            out["fsk"][key] = {"spectral": stats(e_spec), "data_aided": stats(e_da)}
            print(f"FSK {key:20s} spectral {np.mean(e_spec):+7.1f} +/- {np.std(e_spec):5.1f} Hz | "
                  f"data-aided {np.mean(e_da):+6.2f} +/- {np.std(e_da):5.2f} Hz")
    for snr in (12, 18, 25):
        rng = np.random.default_rng(4)
        e_pulse, e_frame = [], []
        for _ in range(trials):
            cfo = rng.uniform(-15e3, 15e3)
            iq = ook_frame(rng, cfo, snr)
            s1 = R.segment(iq, RATE, "FSK")                 # longest single pulse
            e_pulse.append(R.cfo_psd(iq[s1["start"]:s1["end"]], RATE, "ASK")[0] - cfo)
            s2 = R.segment(iq, RATE, "ASK")                 # whole frame
            b = R.remove_dc(iq, s2["noise_mask"])[s2["start"]:s2["end"]]
            on = s2["env"][s2["start"]:s2["end"]] > s2["thr"]
            e_frame.append(R.ask_estimate(b, on, RATE)[0] - cfo)
        out["ook"][f"snr{snr}"] = {"longest_pulse": stats(e_pulse), "whole_frame": stats(e_frame)}
        print(f"OOK snr{snr:2d}  longest pulse {np.mean(e_pulse):+8.1f} +/- {np.std(e_pulse):6.1f} Hz | "
              f"whole frame {np.mean(e_frame):+6.2f} +/- {np.std(e_frame):5.2f} Hz")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
