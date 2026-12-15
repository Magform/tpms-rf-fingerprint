#!/usr/bin/env python3
"""
RF fingerprinting of TPMS bursts from their raw I/Q samples.

The decoded ID is only used as ground truth. Features per burst: cfo_hz,
deviation_hz, chip_rate_hz, obw_hz, rise_us, drift_hz and tone_asym_hz. CFO,
deviation and chip rate are corrected with <session>/rx_cal.json.

  python3 rf_dna.py features <session or folder> [-o features.csv]
  python3 rf_dna.py analyze  <features.csv or folder>
  python3 rf_dna.py inspect  <burst.cs16> [--save burst.png]
  python3 rf_dna.py calibrate ref.cfile --ref-freq <Hz> --center <Hz> --samp-rate <S/s> -c <session>
  python3 rf_dna.py synth -o synth_caps

Reads .cs16, .cu8 and .cf32/.cfile; sample rate and centre frequency come
from the file name (g001_433.92M_2048k.cs16).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy import signal
from scipy.cluster.vq import kmeans2


# ----------------------------------------------------------------- I/O
def parse_meta(name):
    """Sample rate and centre frequency (Hz) from a file name, or None."""
    rate = None
    m = re.search(r"_(\d+(?:\.\d+)?)k[._]", name)
    if m:
        rate = float(m.group(1)) * 1e3
    fc = None
    m = re.search(r"_(\d+(?:\.\d+)?)M_", name)
    if m:
        fc = float(m.group(1)) * 1e6
    return rate, fc


def load_iq(path, rate_override=None):
    name = os.path.basename(path)
    ext = name.rsplit(".", 1)[-1].lower()
    if ext == "cs16":
        raw = np.fromfile(path, dtype=np.int16).astype(np.float32)
        iq = (raw[0::2] + 1j * raw[1::2]) / 32768.0
    elif ext == "cu8":
        raw = np.fromfile(path, dtype=np.uint8).astype(np.float32)
        iq = ((raw[0::2] - 127.5) + 1j * (raw[1::2] - 127.5)) / 127.5
    elif ext in ("cf32", "fc32", "cfile"):
        raw = np.fromfile(path, dtype=np.float32)
        iq = raw[0::2] + 1j * raw[1::2]
    else:
        raise ValueError(f"unknown IQ format: .{ext}")
    rate, fc = parse_meta(name)
    rate = rate_override or rate or 1_024_000.0
    return iq.astype(np.complex64), rate, fc


# ----------------------------------------------------------------- DSP basics
def smooth(x, n):
    n = max(1, int(n))
    if n == 1:
        return x
    return np.convolve(x, np.ones(n, dtype=np.float32) / n, mode="same")


def inst_freq(iq, rate):
    return np.diff(np.unwrap(np.angle(iq))) / (2 * np.pi) * rate


OOK_GAP_S = 300e-6     # OOK frame: OFF gaps shorter than this stay in the frame
FSK_GAP_S = 20e-6      # FSK burst (constant envelope): split at longer gaps


def segment(iq, rate, mod=""):
    """Find the burst in a capture window.

    Threshold on the envelope, 25 % of the way from the noise floor to the peak.
    FSK: longest run above it. OOK: gaps shorter than OOK_GAP_S are bridged so
    the whole frame is kept, not just one pulse.
    Returns dict(start, end, env, thr, noise, noise_mask); noise_mask marks
    samples under the threshold and at least 1 ms from the burst.
    """
    env = smooth(np.abs(iq), rate * 3e-6)
    noise = float(np.percentile(env, 10))
    peak = float(np.percentile(env, 99.5))
    thr = noise + 0.25 * (peak - noise)
    start, end = 0, len(iq)
    idx = np.where(env > thr)[0]
    if peak >= 2 * noise and len(idx):
        gap = OOK_GAP_S if mod == "ASK" else FSK_GAP_S
        runs = np.split(idx, np.where(np.diff(idx) > rate * gap)[0] + 1)
        run = max(runs, key=len)
        start, end = int(run[0]), int(run[-1]) + 1
    guard = int(rate * 1e-3)
    nm = env < thr
    nm[max(0, start - guard):end + guard] = False
    return {"start": start, "end": end, "env": env, "thr": thr,
            "noise": noise, "noise_mask": nm}


def remove_dc(iq, noise_mask):
    """Subtract the DC / LO leakage, estimated on noise-only samples."""
    if noise_mask.sum() < 256:
        return iq
    return iq - iq[noise_mask].mean()


# ----------------------------------------------------------------- spectral FSK
def cfo_psd(burst, rate, mod_hint=""):
    """Spectral estimate: midpoint of the two tone centroids (FSK) or the peak (ASK).

    The tone centroids depend on the payload, so this is only the starting point
    of fsk_estimate() and the modulation guess. Returns (cfo, deviation, mod).
    """
    nper = min(4096, 1 << int(np.log2(max(len(burst), 64))))
    fr, p = signal.welch(burst, fs=rate, nperseg=nper, return_onesided=False)
    fr, p = np.fft.fftshift(fr), np.fft.fftshift(p)
    p[np.abs(fr) < 2e3] = 0                            # LO leakage / DC
    ps = np.convolve(p, np.ones(5) / 5, "same")
    df = fr[1] - fr[0]

    def refine(i):
        if 0 < i < len(ps) - 1:
            y0, y1, y2 = np.log(ps[i - 1:i + 2] + 1e-30)
            return fr[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30) * df
        return fr[i]

    def centroid(f0):
        m = np.abs(fr - f0) < 10e3
        return float(np.sum(fr[m] * p[m]) / (np.sum(p[m]) + 1e-30))

    i1 = int(np.argmax(ps))
    far = (np.abs(fr - fr[i1]) > 15e3) & (np.abs(fr - fr[i1]) < 200e3)
    i2 = int(np.argmax(np.where(far, ps, 0)))
    if mod_hint in ("FSK", "ASK"):
        mod = mod_hint
    else:                                   # 2nd tone >= 1/4 of the 1st -> FSK
        mod = "FSK" if ps[i2] >= 0.25 * ps[i1] else "ASK"
    if mod == "FSK":
        c1, c2 = centroid(refine(i1)), centroid(refine(i2))
        return (c1 + c2) / 2, abs(c2 - c1) / 2, "FSK"
    return float(refine(i1)), 0.0, "ASK"


def tone_asymmetry(burst, rate):
    """Spectral width of the upper tone minus that of the lower tone (Hz)."""
    nper = min(4096, 1 << int(np.log2(max(len(burst), 64))))
    fr, p = signal.welch(burst, fs=rate, nperseg=nper, return_onesided=False)
    fr, p = np.fft.fftshift(fr), np.fft.fftshift(p)
    p[np.abs(fr) < 2e3] = 0
    ps = np.convolve(p, np.ones(5) / 5, "same")
    i1 = int(np.argmax(ps))
    far = (np.abs(fr - fr[i1]) > 15e3) & (np.abs(fr - fr[i1]) < 200e3)
    i2 = int(np.argmax(np.where(far, ps, 0)))
    if ps[i2] < 0.25 * ps[i1]:
        return float("nan")
    out = []
    for i in (i1, i2):
        m = np.abs(fr - fr[i]) < 10e3
        w = p[m] / (p[m].sum() + 1e-30)
        c = float((fr[m] * w).sum())
        out.append((c, float(np.sqrt(((fr[m] - c) ** 2 * w).sum()))))
    (_, w_lo), (_, w_hi) = sorted(out)
    return w_hi - w_lo


# ----------------------------------------------------------------- chip timing
def crossings(v, thr):
    """Sub-sample crossings of thr by v, with direction (+1 up, -1 down)."""
    a, b = v[:-1] - thr, v[1:] - thr
    k = np.where((np.sign(a) != np.sign(b)) & (a != b))[0]
    return k + a[k] / (a[k] - b[k]), np.where(b[k] > a[k], 1.0, -1.0)


def chip_period(t, rate, tmin_us=8.0, tmax_us=150.0):
    """Coarse chip period and phase (in samples) from the transition times."""
    if len(t) < 10:
        return np.nan, np.nan
    Ts = np.arange(tmin_us, tmax_us, 0.05) * rate * 1e-6
    z = np.abs(np.exp(2j * np.pi * t[None, :] / Ts[:, None]).mean(1))
    T = Ts[np.where(z >= 0.8 * z.max())[0].max()]
    for _ in range(4):
        t0 = np.angle(np.exp(2j * np.pi * t / T).mean()) * T / (2 * np.pi)
        m = np.round((t - t0) / T)
        (t0, T), *_ = np.linalg.lstsq(np.column_stack([np.ones_like(m), m]), t,
                                      rcond=None)
    return float(T), float(t0)


def edge_model(t, sgn, rate, deg=2, edge_bias=False):
    """Fit the chip edges as t_k = P(m_k) [+ s_k * b].

    P is a polynomial in the chip index (clock drift during the burst), b an
    optional offset between rising and falling edges (OOK threshold). Returns
    (P, m_lo, m_hi, mean chip period in samples) or None.
    """
    T, t0 = chip_period(t, rate)
    if not np.isfinite(T):
        return None
    m = np.round((t - t0) / T)
    ok = np.abs(t - (t0 + m * T)) < 0.25 * T
    for _ in range(3):
        if ok.sum() < deg + 4:
            return None
        sc = max(1.0, float(np.abs(m[ok]).max()))
        A = np.vander(m / sc, deg + 1, increasing=True)
        if edge_bias:
            A = np.column_stack([A, sgn])
        cf, *_ = np.linalg.lstsq(A[ok], t[ok], rcond=None)
        ok = np.abs(t - A @ cf) < 0.25 * T
    p = cf[:deg + 1]
    poly = lambda mm: np.vander(np.atleast_1d(mm) / sc, deg + 1,
                                increasing=True) @ p
    m_lo, m_hi = float(m[ok].min()), float(m[ok].max())
    if m_hi <= m_lo:
        return None
    period = (poly(m_hi)[0] - poly(m_lo)[0]) / (m_hi - m_lo)
    return poly, m_lo, m_hi, float(period)


# ----------------------------------------------------------------- FSK estimator
def fsk_da(x, rate, cfo0, dev0, half_taps=16, skip_us=100.0, lp_extra=40e3):
    """One pass of the decision-directed FSK estimator.

    Decide the chips, then fit the unwrapped phase as
        phi[n] = a + (2 pi / rate) * (c * n + sum_k h_k D[n - k])
    with D the running sum of the +/-1 chip waveform and h a short FIR for the
    tone transitions. c is the carrier and sum(h) the deviation.
    Returns (cfo, deviation, chip_rate) in baseband Hz, or NaNs.
    """
    nan3 = (np.nan, np.nan, np.nan)
    n = np.arange(len(x))
    y = x * np.exp(-2j * np.pi * cfo0 * n / rate)
    y = signal.filtfilt(signal.firwin(129, dev0 + lp_extra, fs=rate), 1, y)
    sk = int(rate * skip_us * 1e-6)
    y = y[sk:len(y) - sk]
    if len(y) < 1000:
        return nan3
    ph = np.unwrap(np.angle(y))
    f = np.diff(ph) * rate / (2 * np.pi)
    t, sgn = crossings(smooth(f, rate * 2e-6), 0.0)
    em = edge_model(t, sgn, rate, deg=2)
    if em is None:
        return nan3
    poly, m_lo, m_hi, period = em
    bnds = poly(np.arange(m_lo - 1, m_hi + 2))
    nrz = np.zeros(len(f))
    for a, b in zip(bnds[:-1], bnds[1:]):
        if b <= 0 or a >= len(f) - 1:
            continue
        L = b - a
        c0, c1 = int(np.ceil(a + 0.25 * L)), int(np.floor(b - 0.25 * L))
        if c1 <= c0 or c0 < 0 or c1 > len(f):
            continue
        level = 1.0 if f[c0:c1].mean() > 0 else -1.0
        seg = np.arange(max(int(np.floor(a)), 0), min(int(np.floor(b)) + 1, len(f)))
        nrz[seg] += level * np.clip(np.minimum(seg + 1 - a, b - seg), 0, 1)
    D = np.r_[0.0, np.cumsum(nrz)]
    K, N = half_taps, len(ph)
    lo, hi = int(np.ceil(bnds[1])) + K + 1, int(np.floor(bnds[-2])) - K - 1
    rows = np.arange(max(K, lo), min(N - K, hi))
    if len(rows) < 500:
        return nan3
    A = np.column_stack([np.ones(len(rows)), rows.astype(float)]
                        + [D[rows - k] for k in range(-K, K + 1)])
    coef, *_ = np.linalg.lstsq(A, ph[rows], rcond=None)
    s = rate / (2 * np.pi)
    return cfo0 + coef[1] * s, float(coef[2:].sum() * s), float(rate / period)


def fsk_estimate(burst, rate, iters=3):
    """(cfo, deviation, chip_rate, method) of an FSK burst, baseband Hz.

    Starts from cfo_psd() and repeats fsk_da() so the edge threshold ends up on
    the tone midpoint. Falls back to the spectral estimate if the fit fails or
    moves by more than 3 kHz.
    """
    c0, d0, _ = cfo_psd(burst, rate, "FSK")
    c, d, cr = c0, d0, np.nan
    for _ in range(iters):
        cn, dn, crn = fsk_da(burst, rate, c, d)
        if not np.isfinite(cn) or abs(cn - c0) > 3e3:
            return c0, d0, np.nan, "spectral"
        c, cr = cn, crn
        if 0.5 * d0 < dn < 2 * d0:
            d = dn
    return c, d, cr, "data-aided"


# ----------------------------------------------------------------- ASK estimator
def ask_estimate(burst, on, rate, nfft=1 << 22, dc_excl=1e3, search=100e3):
    """(cfo, chip_rate) of an OOK frame, baseband Hz.

    CFO: peak of the zero-padded spectrum of the ON samples (the phase is
    continuous between pulses), skipping +/- dc_excl around 0 Hz. Chip rate:
    from the envelope edges.
    """
    xg = np.where(on, burst, 0)
    S = np.abs(np.fft.fft(xg, nfft)) ** 2
    fr = np.fft.fftfreq(nfft, 1 / rate)
    band = (np.abs(fr) < search) & (np.abs(fr) > dc_excl)
    i = np.where(band)[0][np.argmax(S[band])]
    y0, y1, y2 = np.log(S[[i - 1, i, (i + 1) % nfft]] + 1e-30)
    cfo = fr[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (rate / nfft)
    env = smooth(np.abs(burst), rate * 2e-6)
    t, sgn = crossings(env, 0.5 * np.median(env[on]))
    em = edge_model(t, sgn, rate, deg=2, edge_bias=True)
    chip = rate / em[3] if em else np.nan
    return float(cfo), float(chip)


def obw_noise_subtracted(burst, noise, rate, center, frac=0.99, span=300e3):
    """Bandwidth holding `frac` of the burst power, after subtracting the noise spectrum."""
    nper = min(1024, len(burst))
    fr, pb = signal.welch(burst, fs=rate, nperseg=nper, return_onesided=False)
    if len(noise) >= nper:
        _, pn = signal.welch(noise, fs=rate, nperseg=nper, return_onesided=False)
    else:
        pn = np.zeros_like(pb)
    fr, pb, pn = np.fft.fftshift(fr), np.fft.fftshift(pb), np.fft.fftshift(pn)
    m = np.abs(fr - center) < span
    ps = np.clip(pb[m] - pn[m], 0, None)
    if ps.sum() <= 0:
        return float("nan")
    c = np.cumsum(ps) / ps.sum()
    lo = fr[m][np.searchsorted(c, (1 - frac) / 2)]
    hi = fr[m][min(np.searchsorted(c, 1 - (1 - frac) / 2), m.sum() - 1)]
    return float(hi - lo)


# ----------------------------------------------------------------- features
def extract_features(iq, rate, mod_hint=""):
    """Hardware features of one capture window (uncorrected, baseband Hz), or None.

    mod_hint ('FSK'/'ASK') comes from the decoder; without it the modulation is
    guessed from the spectrum.
    """
    seg = segment(iq, rate, mod_hint)
    mod = mod_hint
    if mod not in ("FSK", "ASK"):
        _, _, mod = cfo_psd(iq[seg["start"]:seg["end"]], rate)
        if mod == "ASK":
            seg = segment(iq, rate, "ASK")
    start, end, env, thr = seg["start"], seg["end"], seg["env"], seg["thr"]
    if end - start < int(rate * 200e-6):
        return None
    clean = remove_dc(iq, seg["noise_mask"])
    burst = clean[start:end]
    on = env[start:end] > thr
    amp = np.abs(burst)
    steady = float(np.median(amp[on])) if on.any() else float(np.median(amp))
    snr = 20 * np.log10((steady + 1e-9) / (seg["noise"] + 1e-9))

    if mod == "FSK":
        cfo_spec, _, _ = cfo_psd(burst, rate, "FSK")
        cfo, dev, chip, method = fsk_estimate(burst, rate)
        asym = tone_asymmetry(burst, rate)
    else:
        cfo, chip = ask_estimate(burst, on, rate)
        cfo_spec, dev, method, asym = cfo_psd(burst, rate, "ASK")[0], 0.0, "ook-frame", np.nan

    noise = clean[seg["noise_mask"]]
    obw = obw_noise_subtracted(burst, noise, rate, cfo)

    # turn-on transient
    s0 = max(0, start - int(rate * 50e-6))
    onset = smooth(np.abs(iq[s0:start + int(rate * 80e-6)]), rate * 1e-6)
    rise_us = float("nan")
    above = np.where(onset > 0.9 * steady)[0]
    if steady > 0 and len(above):
        below = np.where(onset[:above[0]] <= 0.1 * steady)[0]
        if len(below):
            rise_us = (above[0] - below[-1]) / rate * 1e6
    # FSK bursts start on the midpoint or on a tone: use the nearest one
    f = inst_freq(burst[:int(rate * 15e-6) + 1], rate)
    first = float(np.median(f)) if len(f) else np.nan
    targets = (cfo - dev, cfo, cfo + dev) if mod == "FSK" else (cfo,)
    drift = min((first - c for c in targets), key=abs)

    return {"cfo_hz": float(cfo), "cfo_spec_hz": float(cfo_spec),
            "cfo_method": method, "mod_est": mod,
            "deviation_hz": float(dev), "chip_rate_hz": float(chip),
            "obw_hz": obw, "rise_us": rise_us, "drift_hz": float(drift),
            "tone_asym_hz": float(asym),
            "env_cv": float(np.std(amp) / (np.mean(amp) + 1e-9)),
            "dur_us": (end - start) / rate * 1e6, "snr_db": float(snr),
            "n_samp": int(end - start)}


# ----------------------------------------------------------------- labelling
_PKG_CACHE = {}


def _packages(segdir):
    """Decoded packages of one rtl_433 run, in order: one per unique 'time'.
    rtl_433 -S saves one g###_ file per package, in the same order."""
    if segdir in _PKG_CACHE:
        return _PKG_CACHE[segdir]
    pkgs, p = [], os.path.join(segdir, "decodes.json")
    if os.path.exists(p):
        for line in open(p):
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if pkgs and pkgs[-1]["time"] == rec.get("time"):
                pkgs[-1]["recs"].append(rec)
            else:
                pkgs.append({"time": rec.get("time"), "recs": [rec]})
    _PKG_CACHE[segdir] = pkgs
    return pkgs


def decode_record(path):
    """The live decode record of a saved burst, or None if it cannot be
    matched safely (number of files != number of packages in that run)."""
    m = re.match(r"g(\d+)_", os.path.basename(path))
    if not m:
        return None
    segdir = os.path.dirname(path)
    pkgs = _packages(segdir)
    n_files = len(glob.glob(os.path.join(segdir, "g*_*.c*")))
    k = int(m.group(1)) - 1
    if not pkgs or n_files != len(pkgs) or k >= len(pkgs):
        return None
    return pick_record(pkgs[k]["recs"])


def plausible(rec):
    """Reject impossible pressures or temperatures (decoder false positives, e.g.
    'Truck' at 2548 kPa / 129 C from a shifted Citroen packet).
    """
    kpa = rec.get("pressure_kPa")
    if kpa is None and rec.get("pressure_PSI") is not None:
        kpa = rec["pressure_PSI"] * 6.895
    if kpa is not None and not 0 <= kpa <= 900:
        return False
    tc = rec.get("temperature_C")
    if tc is None and rec.get("temperature_F") is not None:
        tc = (rec["temperature_F"] - 32) / 1.8
    return tc is None or -60 <= tc <= 150


def pick_record(recs):
    """One trustworthy decode out of a package's records, or None.

    Keeps integrity-checked, plausible records and prefers a CRC to a checksum.
    One packet can pass two decoders (we saw Renault-0435R and Abarth-124Spider):
    if different IDs remain, the burst is refused.
    """
    ok = [r for r in recs if "id" in r and r.get("mic") and plausible(r)]
    for level in ("CRC", None):
        cand = [r for r in ok if level is None or r.get("mic") == level]
        if cand:
            ids = {f"{r.get('model', '?')}:{r['id']}" for r in cand}
            return cand[0] if len(ids) == 1 else None
    return None


# ---------------------------------------------------------------- ID aliases
# decodes.json in the public data has aliased IDs (<model>:S###).
# id_aliases.json maps sha256("<model>:<id>") to the alias, so labels from
# replaying the raw I/Q get the same alias. With a table, unknown IDs are
# dropped instead of written out.
_ALIASES = None
ALIAS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "results", "tpms_data", "id_aliases.json")


def alias(label):
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = json.load(open(ALIAS_FILE)) if os.path.exists(ALIAS_FILE) else {}
    if not label:
        return label
    if re.fullmatch(r"[^:]+:S\d{3}", label):            # already an alias
        return label
    if not _ALIASES:                                     # private copy: real IDs
        return label
    out = _ALIASES.get(hashlib.sha256(label.encode()).hexdigest(), "")
    if not out:
        print("  ID not in the alias table, burst left unlabelled", file=sys.stderr)
    return out


def _record_label(rec):
    return alias(f"{rec.get('model', '?')}:{rec['id']}") if rec else ""


REPLAY_OPTS = ["-Y", "minlevel=-50", "-Y", "magest", "-M", "level"]


def replay_record(path):
    """Decode the stored burst again with rtl_433 and pick a record (or None).

    minlevel=-50 because file replay does not adapt its level; -M level adds
    the 'mod' field.
    """
    from car_rf import TPMS_PROTOCOLS     # same decoder set as the capture
    cmd = ["rtl_433", "-r", path, "-R", "0"]
    for n in TPMS_PROTOCOLS:
        cmd += ["-R", str(n)]
    cmd += REPLAY_OPTS + ["-F", "json"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    recs = []
    for line in out.splitlines():
        if line.startswith("{"):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    return pick_record(recs)


def label_for(path):
    """Ground truth of one burst: dict(label, src, label_live, mod, rec).

    label needs a valid replay decode that agrees with the live decode, if there
    is one. label_live is the live decode alone (for the sensitivity test).
    """
    m = re.search(r"[Ss]ensor[_]?(\d+)|synthS(\d+)", os.path.basename(path))
    if m:
        return {"label": "S" + (m.group(1) or m.group(2)), "src": "synth",
                "label_live": "", "mod": "", "rec": None}
    rep, live = replay_record(path), decode_record(path)
    rl, ll = _record_label(rep), _record_label(live)
    mod = (rep or live or {}).get("mod", "")
    if rl and ll and rl != ll:
        print(f"  {path}: replay says {rl}, live decode says {ll} -> "
              "left unlabelled", file=sys.stderr)
        return {"label": "", "src": "conflict", "label_live": ll, "mod": mod,
                "rec": live}
    if rl:
        return {"label": rl, "src": "replay+live" if ll else "replay",
                "label_live": ll, "mod": mod, "rec": rep if not live else live}
    return {"label": "", "src": "live only" if ll else "", "label_live": ll,
            "mod": mod, "rec": live}


def burst_time(path):
    """Capture time of a burst: (unix time, source).

    'exact' from the live decode, else 'segment', the median decode time of the
    rtl_433 run (at most 15 min long), else (None, ''). File mtimes are not used
    because git does not keep them.
    """
    rec = decode_record(path)
    if rec and rec.get("time"):
        return float(rec["time"]), "exact"
    times = []
    for p in _packages(os.path.dirname(path)):
        try:
            times.append(float(p["time"]))
        except (TypeError, ValueError):
            pass
    if times:
        return float(np.median(times)), "segment"
    return None, ""


# ----------------------------------------------------------------- RX calibration
# The B200 derives LO and sample clock from one ~+/-2 ppm TCXO, so every
# frequency it reports is scaled by k = 1 + e (e = receiver error). With a
# reference carrier at a known true frequency f_ref, tuned at fc_ref and seen
# at baseband offset m_ref (in nominal Hz):
#       k = f_ref / (fc_ref + m_ref)
# and a burst measured at offset m while tuned at fc has true carrier
#       f_true = (fc + m) * k   ->   cfo_corrected = f_true - fc
# Frequencies measured relative to the sample clock (deviation, chip rate)
# are multiplied by k.
CAL_FILE = "rx_cal.json"


def load_json(path):
    """json.load, but a truncated/empty file (power cut mid-write) reads as {}."""
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError):
        print(f"  WARNING: {path} is corrupt/empty (power cut?) - ignored",
              file=sys.stderr)
        return {}


def tone_freq(iq, rate, expect, search):
    """Frequency (baseband Hz) of the strongest tone within expect +/- search:
    FFT peak, then a linear fit of the unwrapped phase around it.
    """
    n = min(len(iq), 1 << 22)
    x = iq[:n] * np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(n)) + 1)
    sp = np.abs(np.fft.fftshift(np.fft.fft(x, nfft)))
    fr = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / rate))
    win = np.abs(fr - expect) <= search
    if not win.any():
        raise ValueError("search window outside the recorded band")
    f0 = fr[win][np.argmax(sp[win])]
    snr = 20 * np.log10(sp[win].max() / (np.median(sp) + 1e-20))
    t = np.arange(len(iq)) / rate
    bb = iq * np.exp(-2j * np.pi * f0 * t)
    dec = max(1, int(rate / 2000))
    bb = np.convolve(bb, np.ones(dec) / dec, mode="valid")[::dec]
    ph = np.unwrap(np.angle(bb))
    slope = np.polyfit(np.arange(len(ph)) * dec / rate, ph, 1)[0]
    return float(f0 + slope / (2 * np.pi)), float(snr)


def load_cal(capdir):
    """Calibration of a capture folder or of its parent session folder, or None:
    mean ppm, spread and the (time, ppm) series.
    """
    for d in (capdir, os.path.dirname(os.path.abspath(capdir))):
        p = os.path.join(d, CAL_FILE)
        if os.path.exists(p):
            break
    else:
        return None
    entries = [e for e in load_json(p).get("entries", []) if "ppm" in e]
    if not entries:
        return None
    entries.sort(key=lambda e: e.get("unix_time", 0))
    ppms = np.array([e["ppm"] for e in entries])
    times = np.array([e.get("unix_time", np.nan) for e in entries])
    return {"ppm": float(ppms.mean()), "spread": float(np.ptp(ppms)),
            "n": len(ppms), "times": times, "ppms": ppms, "path": p}


def cal_ppm_at(cal, t):
    """Receiver ppm at unix time t, interpolated between calibrations (mean if untimed)."""
    ok = ~np.isnan(cal["times"])
    if t is None or ok.sum() < 2:
        return cal["ppm"]
    return float(np.interp(t, cal["times"][ok], cal["ppms"][ok]))


def cmd_calibrate(args):
    if args.ppm is not None:
        ppm, info = args.ppm, {"method": "manual", "note": args.note or ""}
    else:
        if not (args.file and args.ref_freq and args.center and args.samp_rate):
            sys.exit("give FILE --ref-freq --center --samp-rate, or --ppm")
        iq, _, _ = load_iq(args.file, args.samp_rate)
        expect = args.ref_freq - args.center
        m, snr = tone_freq(iq, args.samp_rate, expect, args.search)
        k = args.ref_freq / (args.center + m)
        ppm = (k - 1) * 1e6
        info = {"method": "tone", "file": os.path.abspath(args.file),
                "ref_freq": args.ref_freq, "center": args.center,
                "measured_offset_hz": m, "expected_offset_hz": expect,
                "tone_snr_db": round(snr, 1), "note": args.note or ""}
        print(f"tone at {m:+.2f} Hz (expected {expect:+.2f}), SNR {snr:.0f} dB")
        if snr < 20:
            print("WARNING: weak tone - result unreliable", file=sys.stderr)
    import time
    entry = {"ppm": ppm, "unix_time": time.time(), **info}
    print(f"receiver error: {ppm:+.3f} ppm (= {ppm * 433.92:+.0f} Hz at 433.92 MHz)")
    if args.capture:
        p = os.path.join(args.capture, CAL_FILE)
        data = load_json(p) if os.path.exists(p) else {"entries": []}
        data.setdefault("entries", [])
        data["entries"].append(entry)
        json.dump(data, open(p, "w"), indent=2)
        cal = load_cal(args.capture)
        print(f"-> {p}  ({cal['n']} entries, mean {cal['ppm']:+.3f} ppm, "
              f"spread {cal['spread']:.3f} ppm)")


# ----------------------------------------------------------------- commands
def iter_bursts(path):
    """Burst files in a folder (including seg_NNN/ subfolders), or one file."""
    if os.path.isdir(path):
        files = []
        for ext in ("cs16", "cu8", "cf32"):
            files += glob.glob(os.path.join(path, "**", f"*.{ext}"), recursive=True)
        return sorted(files)
    return [path]


def cmd_features(args):
    files = iter_bursts(args.path)
    if not files:
        sys.exit(f"no .cs16/.cu8/.cf32 bursts found in {args.path}")
    capdir = args.path if os.path.isdir(args.path) else os.path.dirname(args.path)
    cal = None if args.no_cal else load_cal(capdir or ".")
    if cal:
        print(f"RX calibration: {cal['ppm']:+.3f} ppm mean from {cal['n']} entr"
              f"{'y' if cal['n'] == 1 else 'ies'} (spread {cal['spread']:.3f} ppm"
              f"{', interpolated per burst' if cal['n'] > 1 else ''})")
    elif not args.no_cal:
        print(f"WARNING: no {CAL_FILE} in {capdir or '.'} - CFO includes the "
              "receiver's own error (about +2 ppm, ~870 Hz for our B200)",
              file=sys.stderr)
    rows = []
    for fp in files:
        lab = ({"label": "", "src": "", "label_live": "", "mod": "", "rec": None}
               if args.no_label else label_for(fp))
        try:
            iq, rate, fc = load_iq(fp, args.rate)
            feat = extract_features(iq, rate, lab["mod"])
        except Exception as e:
            print(f"  skip {os.path.basename(fp)}: {e}", file=sys.stderr)
            continue
        if feat is None:
            print(f"  skip {os.path.basename(fp)}: no usable burst", file=sys.stderr)
            continue
        t, tsrc = burst_time(fp)
        feat["cfo_raw_hz"] = feat["cfo_hz"]
        feat["rx_ppm"] = ""
        if cal and fc is not None:
            if t is None:
                print(f"  {os.path.basename(fp)}: no capture time, mean calibration "
                      "used", file=sys.stderr)
            ppm = cal_ppm_at(cal, t)
            k = 1 + ppm * 1e-6
            feat["cfo_hz"] = (fc + feat["cfo_raw_hz"]) * k - fc
            feat["cfo_spec_hz"] = (fc + feat["cfo_spec_hz"]) * k - fc
            feat["deviation_hz"] *= k
            feat["chip_rate_hz"] *= k
            feat["rx_ppm"] = ppm
        elif cal:
            print(f"  {os.path.basename(fp)}: no centre frequency in the name, CFO "
                  "left uncorrected", file=sys.stderr)
        rel = (os.path.relpath(fp, args.path) if os.path.isdir(args.path)
               else os.path.basename(fp))
        rec = lab["rec"] or {}
        row = {"file": rel, "label": lab["label"], "label_src": lab["src"],
               "label_live": lab["label_live"], "mod_decoded": lab["mod"],
               "pkg_time": t if t is not None else "", "time_src": tsrc,
               "sensor_temp_c": rec.get("temperature_C", ""),
               "pressure": rec.get("pressure_kPa", rec.get("pressure_PSI", "")),
               **feat}
        rows.append(row)
        print(f"  {row['file']:34s} cfo={row['cfo_hz']:+8.0f}Hz "
              f"dev={row['deviation_hz']:6.0f}Hz chip={row['chip_rate_hz']:8.1f}Hz "
              f"snr={row['snr_db']:4.0f}dB {row['cfo_method']:10s} {row['label']}")
    if not rows:
        sys.exit("no bursts yielded features")
    out = args.output or os.path.join(
        args.path if os.path.isdir(args.path) else ".", "features.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} feature rows -> {out}")


# Hardware features only. Duration, envelope variation and SNR stay in
# features.csv but depend on the message and the channel.
FEATURE_COLS = ["cfo_hz", "deviation_hz", "chip_rate_hz", "obw_hz", "rise_us",
                "drift_hz"]
DEFAULT_ANALYZE = ["cfo_hz", "deviation_hz"]


def load_features(path, want=()):
    """X with the `want` columns first, then the other FEATURE_COLS; NaN -> column median."""
    csv_path = os.path.join(path, "features.csv") if os.path.isdir(path) else path
    if not os.path.exists(csv_path):
        sys.exit(f"no features.csv ({csv_path}); run 'features' first")
    rows = list(csv.DictReader(open(csv_path)))
    missing = [c for c in want if c not in rows[0]]
    if missing:
        sys.exit(f"features not in {csv_path}: {', '.join(missing)}")
    cols = [c for c in dict.fromkeys(list(want) + FEATURE_COLS) if c in rows[0]]
    X, labels, files = [], [], []
    for r in rows:
        vec = []
        for c in cols:
            try:
                vec.append(float(r[c]))
            except ValueError:
                vec.append(np.nan)
        X.append(vec)
        labels.append(r.get("label", ""))
        files.append(r.get("file", ""))
    X = np.array(X, float)
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)
    return X, cols, labels, files, csv_path


def pca2(Xz):
    _, _, Vt = np.linalg.svd(Xz - Xz.mean(0), full_matrices=False)
    return (Xz - Xz.mean(0)) @ Vt[:2].T


def cmd_analyze(args):
    """Per-folder clustering, plot and 1-NN check (descriptive only)."""
    want = [c.strip() for c in args.features.split(",") if c.strip()]
    X, cols, labels, files, csv_path = load_features(args.path, want)
    if len(X) < 3:
        sys.exit("need at least 3 bursts to analyze")
    Xs = X[:, :len(want)]
    mu, sd = Xs.mean(0), Xs.std(0)
    sd[sd == 0] = 1
    Xz = (Xs - mu) / sd

    uniq = sorted(set(l for l in labels if l))
    has_labels = len(uniq) >= 2
    nn_acc, n_scored, n_single = None, 0, 0
    if has_labels:
        D = np.linalg.norm(Xz[:, None] - Xz[None], axis=2)
        np.fill_diagonal(D, np.inf)
        nn = D.argmin(1)
        count = {u: labels.count(u) for u in uniq}
        n_single = sum(1 for u in uniq if count[u] == 1)
        agree = [labels[i] == labels[j] for i, j in enumerate(nn)
                 if labels[i] and count[labels[i]] >= 2]
        n_scored = len(agree)
        nn_acc = 100 * np.mean(agree) if agree else None

    k = args.k or (len(uniq) if has_labels else min(4, len(X) // 3))
    k = max(2, min(k, len(X) - 1))
    cent, clu = None, None
    if len(X) > k:
        best = None
        for seed in range(10):
            try:
                c, lab = kmeans2(Xz, k, minit="++", seed=seed, missing="raise")
            except Exception:
                continue
            dist = float(np.sum((Xz - c[lab]) ** 2))
            if best is None or dist < best[0]:
                best = (dist, c, lab)
        if best:
            cent, clu = best[1], best[2]
    if clu is None:
        clu = np.zeros(len(X), int)
    purity = None
    if has_labels and cent is not None:
        tot = 0
        for c in range(k):
            lab = [labels[i] for i in range(len(X)) if clu[i] == c and labels[i]]
            if lab:
                tot += max(lab.count(x) for x in set(lab))
        purity = 100 * tot / max(1, sum(1 for l in labels if l))

    print(f"\n{len(X)} bursts; distance features: {', '.join(want)}")
    if has_labels:
        print(f"{len(uniq)} labelled sensors: {', '.join(uniq)}")
        print("\nper-sensor summary (mean +/- std):")
        print(f"  {'sensor':22s} {'n':>3} {'cfo_hz':>12} {'dev_hz':>11} "
              f"{'chip_hz':>13} {'obw_khz':>8}")
        for u in uniq:
            m = [i for i in range(len(X)) if labels[i] == u]

            def ms(col, fmt="{:.0f}"):
                v = X[m, cols.index(col)]
                return f"{fmt.format(v.mean())}+/-{fmt.format(v.std())}"
            print(f"  {u:22s} {len(m):>3} {ms('cfo_hz'):>12} {ms('deviation_hz'):>11} "
                  f"{ms('chip_rate_hz', '{:.1f}'):>13} "
                  f"{X[m, cols.index('obw_hz')].mean() / 1e3:>8.1f}")
        if nn_acc is None:
            print("\nno sensor has >= 2 bursts: separability can't be scored")
        else:
            print(f"\nseparability (1-NN leave-one-out agreement): {nn_acc:.0f}% "
                  f"of {n_scored} bursts from sensors heard >= 2 times "
                  f"({n_single} single-burst sensors only act as distractors)")
        if purity is not None:
            print(f"unsupervised k={k} cluster purity vs true sensors: {purity:.0f}%")
    else:
        print(f"no labels; unsupervised k={k} clustering only "
              f"(sizes: {[int((clu == c).sum()) for c in range(k)]})")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sc = pca2(Xz) if Xz.shape[1] >= 2 else np.c_[Xz[:, 0], np.zeros(len(Xz))]
        groups = labels if has_labels else [f"c{c}" for c in clu]
        gu = sorted(g for g in set(groups) if g)
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        markers = "osD^vP*Xh<>p"
        style = {g: dict(color=colors[i % 20], marker=markers[i % len(markers)])
                 for i, g in enumerate(gu)}
        ci, di = cols.index("cfo_hz"), cols.index("deviation_hz")
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(19, 6.5),
                                         gridspec_kw={"width_ratios": [1, 1, 1.2]})
        unl = [i for i in range(len(X)) if not groups[i]]
        if unl:
            kw = dict(color="0.6", marker="x", s=25, label="(unlabelled)")
            a1.scatter(sc[unl, 0], sc[unl, 1], **kw)
            a2.scatter(X[unl, ci] / 1e3, X[unl, di] / 1e3, **kw)
        for g in gu:
            m = [i for i in range(len(X)) if groups[i] == g]
            kw = dict(s=45, edgecolor="k", linewidth=0.3, label=g, **style[g])
            a1.scatter(sc[m, 0], sc[m, 1], **kw)
            a2.scatter(X[m, ci] / 1e3, X[m, di] / 1e3, **kw)
        a1.set(xlabel="PC1", ylabel="PC2",
               title=f"feature space (PCA of {', '.join(want)})")
        a2.set(xlabel="carrier offset [kHz]", ylabel="FSK deviation [kHz] (0 = ASK)",
               title="carrier offset vs deviation")
        for a in (a1, a2):
            a.grid(alpha=0.3)
        a2.legend(fontsize=7, title="sensor" if has_labels else "cluster")
        order = sorted(gu, key=lambda g: np.mean(X[[i for i in range(len(X))
                                                    if groups[i] == g], ci]))
        for row, g in enumerate(order):
            v = X[[i for i in range(len(X)) if groups[i] == g], ci]
            a3.scatter(v / 1e3, np.full(len(v), row), s=45, edgecolor="k",
                       linewidth=0.3, **style[g])
            spread = f"sd {np.std(v, ddof=1):.0f} Hz" if len(v) > 1 else "1 burst"
            a3.annotate(f"n={len(v)}, {spread}", (v.max() / 1e3, row),
                        xytext=(6, -3), textcoords="offset points", fontsize=7)
        a3.set_yticks(range(len(order)), order, fontsize=7)
        a3.set(xlabel="carrier offset [kHz]",
               title="carrier offset per sensor (repeats vs. other sensors)")
        a3.grid(alpha=0.3, axis="x")
        png = os.path.join(os.path.dirname(csv_path) or ".", "rf_dna.png")
        fig.tight_layout()
        fig.savefig(png, dpi=120)
        print(f"plot -> {png}")


def cmd_inspect(args):
    iq, rate, fc = load_iq(args.file, args.rate)
    feat = extract_features(iq, rate, args.mod or "")
    seg = segment(iq, rate, (feat or {}).get("mod_est", ""))
    start, end = seg["start"], seg["end"]
    t = np.arange(len(iq)) / rate * 1e3
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 8))
    ax[0].plot(t, np.abs(iq), lw=0.4)
    ax[0].axvspan(t[start], t[min(end, len(t) - 1)], color="orange", alpha=0.2)
    ax[0].set(ylabel="|IQ|", title=f"{os.path.basename(args.file)}  "
              f"{rate/1e3:.0f} kS/s" + (f"  fc={fc/1e6:.3f} MHz" if fc else ""))
    ax[1].specgram(iq[start:end], NFFT=256, Fs=rate / 1e3, noverlap=200)
    ax[1].set(ylabel="freq [kHz]")
    ax[2].plot(inst_freq(iq[start:end], rate) / 1e3, lw=0.5)
    ax[2].set(ylabel="inst. freq [kHz]", xlabel="sample")
    if feat:
        ax[2].axhline(feat["cfo_hz"] / 1e3, color="r", ls="--",
                      label=f"cfo {feat['cfo_hz']:+.0f} Hz (uncorrected)")
        ax[2].legend(fontsize=8)
        print(json.dumps(feat, indent=2))
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"saved {args.save}")
    else:
        plt.show()


# ----------------------------------------------------------------- synthetic
def save_cs16(path, iq):
    a = np.clip(iq, -1, 1)
    inter = np.empty(2 * len(a), dtype=np.int16)
    inter[0::2] = np.round(a.real * 32767)
    inter[1::2] = np.round(a.imag * 32767)
    inter.tofile(path)


def make_burst(rate, cfo, dev, chip_rate, snr_db, n_bits=72, rise_us=10.0,
               amp=0.5, rng=None):
    """Synthetic Manchester CPFSK burst: exact chip edges, Gaussian transitions, turn-on ramp."""
    rng = rng or np.random.default_rng()
    bits = rng.integers(0, 2, n_bits)
    chips = np.r_[np.tile([1, 0], 16),
                  [c for b in bits for c in ((1, 0) if b else (0, 1))]]
    lev = np.where(chips > 0, 1.0, -1.0)
    edges = np.arange(len(chips) + 1) * rate / chip_rate
    n = int(edges[-1])
    cum = np.r_[0.0, np.cumsum(lev * np.diff(edges))]
    tg = np.arange(n + 1, dtype=float)
    j = np.clip(np.searchsorted(edges, tg, side="right") - 1, 0, len(lev) - 1)
    nrz = np.diff(cum[j] + lev[j] * (tg - edges[j]))
    g = signal.windows.gaussian(25, 4)
    freq = cfo + dev * np.convolve(nrz, g / g.sum(), "same")
    ph = 2 * np.pi * np.cumsum(freq) / rate
    ramp = max(1, int(rate * rise_us * 1e-6))
    envr = np.ones(n)
    envr[:ramp] = 1 - np.exp(-np.linspace(0, 4, ramp))
    sig = amp * envr * np.exp(1j * ph)
    pad = int(rate * 3e-3)
    out = np.zeros(pad * 2 + n, dtype=complex)
    out[pad:pad + n] = sig
    npow = amp ** 2 / 10 ** (snr_db / 10)
    out += np.sqrt(npow / 2) * (rng.standard_normal(len(out)) +
                                1j * rng.standard_normal(len(out)))
    return out.astype(np.complex64)


def cmd_synth(args):
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.output, exist_ok=True)
    rate = args.rate or 2_048_000.0
    base_cfo = rng.uniform(-20e3, 20e3, args.sensors)
    base_dev = rng.uniform(35e3, 41e3, args.sensors)
    base_chip = rng.normal(19.2e3, 50, args.sensors)
    manifest = []
    for s in range(args.sensors):
        for b in range(args.bursts):
            iq = make_burst(rate, cfo=base_cfo[s] + rng.normal(0, 10),
                            dev=base_dev[s] + rng.normal(0, 10),
                            chip_rate=base_chip[s], snr_db=args.snr, rng=rng)
            fn = f"synthS{s}_b{b:02d}_433.92M_{int(rate/1e3)}k.cs16"
            save_cs16(os.path.join(args.output, fn), iq)
        manifest.append({"sensor": f"S{s}", "cfo_hz": round(base_cfo[s]),
                         "dev_hz": round(base_dev[s]),
                         "chip_rate_hz": round(base_chip[s], 1)})
    json.dump(manifest, open(os.path.join(args.output, "truth.json"), "w"), indent=2)
    print(f"generated {args.sensors} sensors x {args.bursts} bursts "
          f"(SNR {args.snr} dB) -> {args.output}/")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="RF fingerprinting of TPMS bursts",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--rate", type=float, help="sample rate Hz (if not in filename)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("features", help="extract features from a burst folder")
    p.add_argument("path")
    p.add_argument("-o", "--output", help="output csv (default <dir>/features.csv)")
    p.add_argument("--no-label", action="store_true", help="skip ground-truth labelling")
    p.add_argument("--no-cal", action="store_true",
                   help=f"ignore {CAL_FILE}, report raw (uncorrected) CFO")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("calibrate",
                       help=f"measure the receiver's ppm error into <capture>/{CAL_FILE}")
    p.add_argument("file", nargs="?", help="IQ recording of a reference carrier")
    p.add_argument("--ref-freq", type=float, help="TRUE frequency of the reference [Hz]")
    p.add_argument("--center", type=float, help="frequency the SDR was tuned to [Hz]")
    p.add_argument("--samp-rate", type=float, help="sample rate of the recording [S/s]")
    p.add_argument("--search", type=float, default=20e3,
                   help="search +/- this many Hz around the expected tone")
    p.add_argument("--ppm", type=float, help="store a ppm measured elsewhere")
    p.add_argument("-c", "--capture", help="capture folder to append the result to")
    p.add_argument("--note", help="free text stored with the entry")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("analyze", help="descriptive clustering + plot")
    p.add_argument("path", help="folder with features.csv, or a features.csv")
    p.add_argument("--k", type=int, help="clusters (default = #labelled sensors)")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--features", default=",".join(DEFAULT_ANALYZE),
                   help="comma-separated feature columns used for distances")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("inspect", help="plot one burst (envelope, spectrogram, freq)")
    p.add_argument("file")
    p.add_argument("--mod", choices=("FSK", "ASK"), help="modulation, if known")
    p.add_argument("--save", metavar="PNG", help="save instead of showing")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("synth", help="synthetic sensors to test the pipeline")
    p.add_argument("-o", "--output", default="synth_caps")
    p.add_argument("--sensors", type=int, default=4)
    p.add_argument("--bursts", type=int, default=6)
    p.add_argument("--snr", type=float, default=20, help="burst SNR in dB")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_synth)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
