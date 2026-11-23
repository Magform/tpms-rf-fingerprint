#!/usr/bin/env python3
"""
RF-DNA / Specific Emitter Identification for TPMS bursts captured with car_rf.py.

Instead of reading the TPMS *ID*, this fingerprints the *transmitter hardware*
from the raw I/Q of each burst: carrier-frequency offset (crystal error),
FSK deviation, turn-on transient (rise time + frequency settling), occupied
bandwidth, and envelope shape. Then it checks whether your sensors separate.

  # before you have real data - make + test on synthetic sensors:
  python rf_dna.py synth  -o synth_caps           # fabricate 4 sensors x 12 bursts
  python rf_dna.py features synth_caps             # -> synth_caps/features.csv
  python rf_dna.py analyze synth_caps              # cluster + plot + verdict

  # with a real capture folder from car_rf.py:
  python rf_dna.py features capture_2026xxxx_xxxxxx
  python rf_dna.py analyze  capture_2026xxxx_xxxxxx
  python rf_dna.py inspect  capture_.../g001_433.92M_1024k.cs16   # look at one burst

  # receiver calibration (do it at the start AND end of every session):
  uhd_rx_cfile -f <fc> -r 1e6 -N 2000000 ref.cfile        # ships with UHD
  python rf_dna.py calibrate ref.cfile --ref-freq <true Hz> --center <fc> \
         --samp-rate 1e6 -c capture_2026xxxx_xxxxxx
  # 'features' then corrects CFO automatically from <capture>/rx_cal.json

Reads .cs16 (what car_rf.py saves), .cu8, and .cf32. Sample rate and centre
frequency are read from the filename (e.g. g001_433.92M_1024k.cs16); override
with --rate if the name has none.

NOTE: first version. Real TPMS signals always surprise you - once you bring back
a capture we tune the segmentation and feature set against it.
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy import signal
from scipy.cluster.vq import kmeans2, whiten  # noqa: F401 (whiten kept for reference)


# ----------------------------------------------------------------- I/O
def parse_meta(name):
    """Pull sample rate (Hz) and centre freq (Hz) out of a filename."""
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
    elif ext in ("cf32", "fc32", "cfile"):   # .cfile = uhd_rx_cfile (complex float32)
        raw = np.fromfile(path, dtype=np.float32)
        iq = raw[0::2] + 1j * raw[1::2]
    else:
        raise ValueError(f"unknown IQ format: .{ext}")
    rate, fc = parse_meta(name)
    rate = rate_override or rate or 1_024_000.0
    return iq.astype(np.complex64), rate, fc


# ----------------------------------------------------------------- DSP
def smooth(x, n):
    n = max(1, int(n))
    if n == 1:
        return x
    k = np.ones(n, dtype=np.float32) / n
    return np.convolve(x, k, mode="same")


def two_tone(fh):
    """Locate the two FSK tone centres by 1-D 2-means; return (carrier, deviation).

    The carrier is the midpoint of the tones, which (unlike the median inst.
    frequency) does not drift with the random 1/0 bit balance of a burst.
    For single-tone (OOK) signals the two centres collapse -> deviation ~ 0.
    """
    fh = np.asarray(fh, float)
    if len(fh) < 6:
        return float(np.median(fh)) if len(fh) else 0.0, 0.0
    lo, hi = np.percentile(fh, 5), np.percentile(fh, 95)
    for _ in range(20):
        c = (lo + hi) / 2
        g0, g1 = fh[fh < c], fh[fh >= c]
        if len(g0) < 3 or len(g1) < 3:
            break
        nlo, nhi = np.median(g0), np.median(g1)
        if abs(nlo - lo) < 1 and abs(nhi - hi) < 1:
            lo, hi = nlo, nhi
            break
        lo, hi = nlo, nhi
    return (lo + hi) / 2, (hi - lo) / 2


def cfo_psd(burst, rate, mod_hint=""):
    """Carrier offset from the averaged spectrum of the whole burst.

    FSK: midpoint of the two tone centroids (each power-weighted over
    +/-10 kHz). ASK/OOK: the single carrier peak (parabolic interpolation).
    Averaging over the burst makes this far more repeatable than per-sample
    instantaneous frequency (tested: ~10 Hz vs ~1.3 kHz intra-sensor spread
    on real TPMS repeats). Returns (cfo_hz, deviation_hz, mod).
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


def segment(iq, rate):
    """Find the main active burst region. Returns (start, end, env, noise)."""
    mag = np.abs(iq)
    env = smooth(mag, rate * 3e-6)           # ~3 us smoothing
    noise = np.percentile(env, 10)
    peak = np.percentile(env, 99.5)
    if peak < noise * 2.0:                    # no clear signal above noise
        return 0, len(iq), env, noise
    thr = noise + 0.25 * (peak - noise)
    idx = np.where(env > thr)[0]
    if len(idx) == 0:
        return 0, len(iq), env, noise
    runs = np.split(idx, np.where(np.diff(idx) > rate * 20e-6)[0] + 1)
    run = max(runs, key=len)                  # largest contiguous active region
    return int(run[0]), int(run[-1]) + 1, env, noise


def inst_freq(iq, rate):
    ph = np.unwrap(np.angle(iq))
    return np.diff(ph) / (2 * np.pi) * rate


def extract_features(iq, rate, mod_hint=""):
    start, end, env, noise = segment(iq, rate)
    burst = iq[start:end]
    if len(burst) < int(rate * 200e-6):       # < 200 us of signal: too short
        return None
    amp = np.abs(burst)
    steady = np.median(amp[len(amp) // 4:])
    snr = 20 * np.log10((steady + 1e-9) / (noise + 1e-9))

    # --- frequency features (amplitude-gated instantaneous frequency) ---
    f = inst_freq(burst, rate)
    a = amp[1:]
    strong = a > max(steady * 0.5, np.percentile(a, 60))
    fh = f[strong] if strong.sum() > 10 else f
    cfo_tt, _ = two_tone(fh)            # old per-sample estimate, kept to compare
    cfo, deviation, mod = cfo_psd(burst, rate, mod_hint)
    cfo, deviation = float(cfo), float(deviation)

    # --- spectral features (DC-nulled to kill LO leakage) ---
    nper = int(min(1024, len(burst)))
    fr, pxx = signal.welch(burst, fs=rate, nperseg=nper, return_onesided=False)
    fr = np.fft.fftshift(fr)
    pxx = np.fft.fftshift(pxx)
    pxx[np.abs(fr) < rate * 0.003] = 0                  # null +/- DC bins
    psum = pxx.sum() + 1e-20
    centroid = float((fr * pxx).sum() / psum)
    cdf = np.cumsum(pxx) / psum
    lo = fr[np.searchsorted(cdf, 0.01)]
    hi = fr[np.searchsorted(cdf, 0.99)]
    obw = float(hi - lo)                                # 98% occupied bandwidth

    # --- turn-on transient ---
    # segment() starts the burst at the 25% threshold, i.e. mid-rise, so the
    # window must begin well before `start` to see the 10% crossing.
    s0 = max(0, start - int(rate * 50e-6))
    onset = smooth(np.abs(iq[s0:start + int(rate * 80e-6)]), rate * 1e-6)
    rise_us = float("nan")
    if steady > 0 and len(onset) > 5:
        above = np.where(onset > 0.9 * steady)[0]
        if len(above):
            hi_i = above[0]
            below = np.where(onset[:hi_i] <= 0.1 * steady)[0]
            if len(below):                  # last sub-10% sample before 90%
                rise_us = (hi_i - below[-1]) / rate * 1e6
    tn = int(rate * 15e-6)                              # freq settling over first 15 us
    drift = float(np.median(f[:tn]) - cfo) if len(f) > tn else 0.0

    # --- envelope / modulation shape ---
    env_cv = float(np.std(amp) / (np.mean(amp) + 1e-9))
    dur_us = len(burst) / rate * 1e6

    return {
        "cfo_hz": cfo,
        "cfo_tt_hz": float(cfo_tt),
        "mod_est": mod,
        "centroid_hz": centroid,
        "deviation_hz": deviation,
        "obw_hz": obw,
        "rise_us": rise_us,
        "drift_hz": drift,
        "env_cv": env_cv,
        "dur_us": dur_us,
        "snr_db": float(snr),
        "n_samp": int(len(burst)),
    }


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
    """The live decode record for a saved burst, or None if it can't be
    matched safely (file count != package count in that rtl_433 run)."""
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
    """Reject physically impossible TPMS readings (decoder false positives,
    e.g. 'Truck' at 2548 kPa / 129 C from a shifted Citroen packet)."""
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

    The same packet can pass several decoders (seen: Renault-0435R with CRC
    plus Abarth-124Spider with an 8-bit checksum). Keep integrity-checked,
    plausible records; prefer CRC over plain checksums; if distinct sensor
    IDs remain at the best level, refuse to guess."""
    ok = [r for r in recs if "id" in r and r.get("mic") and plausible(r)]
    for level in ("CRC", None):                   # CRC first, then any mic
        cand = [r for r in ok if level is None or r.get("mic") == level]
        if cand:
            ids = {alias(f"{r.get('model', '?')}:{r['id']}") for r in cand}
            return cand[0] if len(ids) == 1 else None
    return None



# ---------------------------------------------------------------- ID aliases
# The public copy of the data replaces real TPMS IDs with aliases (<model>:S###).
# results/tpms_data/id_aliases.json maps sha256("<model>:<real id>") -> alias,
# so labels from rtl_433 REPLAY of the raw IQ (which still carry the real ID)
# land on the same alias. Labels that are already aliases pass through.
_ALIASES = None


def alias(label):
    global _ALIASES
    if _ALIASES is None:
        import hashlib
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "results", "tpms_data", "id_aliases.json")
        _ALIASES = json.load(open(p)) if os.path.exists(p) else {}
        _ALIASES["_h"] = hashlib.sha256
    if not label:
        return label
    h = _ALIASES["_h"](label.encode()).hexdigest()
    return _ALIASES.get(h, label)


def label_for(path):
    """Ground-truth sensor label -> (label, source).

    Sources, in order: synthS# filename; replay-decoding the burst file
    ('replay', direct evidence); the live decodes.json of the same rtl_433 run
    matched by position ('live', only when file and package counts agree).
    Only integrity-checked decodes ('mic' field) count. If replay and live
    disagree, or nothing is certain, the burst is left unlabelled.
    """
    m = re.search(r"[Ss]ensor[_]?(\d+)|synthS(\d+)", os.path.basename(path))
    if m:
        return "S" + (m.group(1) or m.group(2)), "synth"
    rep = replay_label(path)
    rec = decode_record(path)
    live = alias(f"{rec.get('model', '?')}:{rec['id']}") if rec else ""
    if rep and live and rep != live:
        print(f"  {path}: replay says {rep}, live decode says {live} -> "
              "left unlabelled", file=sys.stderr)
        return "", "conflict"
    if rep:
        return rep, "replay+live" if live else "replay"
    if live:
        return live, "live"
    return "", ""


def replay_label(path):
    """Label from re-decoding the saved burst with rtl_433 ('' if none)."""
    from car_rf import TPMS_PROTOCOLS     # same decoder set as capture (no 123)
    cmd = ["rtl_433", "-r", path, "-R", "0"]
    for n in TPMS_PROTOCOLS:
        cmd += ["-R", str(n)]
    # low minlevel: saved bursts can be quiet (B200 at moderate gain); live
    # decoding used autolevel, file replay doesn't adapt by itself
    cmd += ["-Y", "minlevel=-40", "-Y", "magest", "-F", "json"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=30).stdout
    except Exception:
        return ""
    recs = []
    for line in out.splitlines():
        if line.startswith("{"):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    rec = pick_record(recs)                       # same rules as live decodes
    return alias(f"{rec.get('model', '?')}:{rec['id']}") if rec else ""


# ----------------------------------------------------------------- RX calibration
# The B200 derives LO *and* sample clock from one ~±2 ppm TCXO, so every
# frequency it reports is scaled by k = 1 + e (e = receiver error). With a
# reference carrier at a known true frequency f_ref, tuned at fc_ref and seen
# at baseband offset m_ref (in nominal Hz):
#       k = f_ref / (fc_ref + m_ref)
# and a burst measured at offset m while tuned at fc has true carrier
#       f_true = (fc + m) * k   ->   cfo_corrected = f_true - fc
CAL_FILE = "rx_cal.json"


def load_json(path):
    """json.load, but a truncated/empty file (power cut mid-write) reads as {}
    instead of raising - the Pi can lose power during a session."""
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError):
        print(f"  WARNING: {path} is corrupt/empty (power cut?) - ignored",
              file=sys.stderr)
        return {}


def tone_freq(iq, rate, expect, search):
    """Frequency (Hz, baseband) of the strongest tone within expect +/- search.

    Coarse: zero-padded FFT peak. Fine: mix to ~DC, low-pass, linear fit of the
    unwrapped phase (sub-Hz on a 1 s recording of a clean carrier).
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
    dec = max(1, int(rate / 2000))                       # ~2 kS/s after decimation
    bb = np.convolve(bb, np.ones(dec) / dec, mode="valid")[::dec]
    ph = np.unwrap(np.angle(bb))
    slope = np.polyfit(np.arange(len(ph)) * dec / rate, ph, 1)[0]
    return float(f0 + slope / (2 * np.pi)), float(snr)


def load_cal(capdir):
    """Receiver calibration for a capture folder (or its parent session
    folder), or None if never calibrated.

    Returns mean ppm, spread, and the (time, ppm) series so callers can
    interpolate per burst (the Pi service recalibrates during a session).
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
    """Receiver ppm at unix time t: linear interpolation between calibrations
    (held constant before the first / after the last); mean if untimed."""
    ok = ~np.isnan(cal["times"])
    if t is None or ok.sum() < 2:
        return cal["ppm"]
    return float(np.interp(t, cal["times"][ok], cal["ppms"][ok]))


def cmd_calibrate(args):
    if args.ppm is not None:                             # measured elsewhere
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
    print(f"receiver error: {ppm:+.3f} ppm "
          f"(= {ppm * 433.92:+.0f} Hz at 433.92 MHz)")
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
    """Burst files in a folder, including segment subfolders (seg_NNN/) made
    by the Pi capture service."""
    if os.path.isdir(path):
        files = []
        for ext in ("cs16", "cu8", "cf32"):
            files += glob.glob(os.path.join(path, "**", f"*.{ext}"), recursive=True)
        files = sorted(files)
    else:
        files = [path]
    return files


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
        if cal["spread"] > 0.5:
            print("WARNING: calibrations differ by >0.5 ppm (~200 Hz): the "
                  "receiver drifted a lot during the session", file=sys.stderr)
    elif not args.no_cal:
        print(f"WARNING: no {CAL_FILE} in {capdir or '.'} - CFO includes the "
              "B200's own error (up to ~+/-900 Hz). Run 'calibrate' for this "
              "session before comparing CFO across sessions.", file=sys.stderr)
    if cal and cal["n"] > 1:
        ok = cal["times"][~np.isnan(cal["times"])]
        late = [f for f in files if os.path.getmtime(f) > ok.max() + 3600
                and decode_record(f) is None]   # no exact time available
        if late:
            print(f"WARNING: {len(late)} burst files have timestamps after the "
                  "session ended (copied without preserving times? use "
                  "'rsync -a' or 'scp -p'); they get the last calibration "
                  f"instead of an interpolated one (here the spread is only "
                  f"{cal['spread']:.3f} ppm = {cal['spread']*433.92:.0f} Hz)",
                  file=sys.stderr)
    rows = []
    for fp in files:
        try:
            iq, rate, fc = load_iq(fp, args.rate)
            hint = (decode_record(fp) or {}).get("mod", "")
            feat = extract_features(iq, rate, hint)
        except Exception as e:
            print(f"  skip {os.path.basename(fp)}: {e}", file=sys.stderr)
            continue
        if feat is None:
            print(f"  skip {os.path.basename(fp)}: no usable burst", file=sys.stderr)
            continue
        feat["cfo_raw_hz"] = feat["cfo_hz"]
        feat["rx_ppm"] = ""
        if cal:
            if fc is None:
                print(f"  {os.path.basename(fp)}: no centre freq in name, "
                      "CFO left uncorrected", file=sys.stderr)
            else:
                rec = decode_record(fp)          # exact package time if known
                t = float(rec["time"]) if rec else os.path.getmtime(fp)
                ppm = cal_ppm_at(cal, t)
                k = 1 + ppm * 1e-6
                feat["cfo_hz"] = (fc + feat["cfo_raw_hz"]) * k - fc
                feat["deviation_hz"] *= k
                feat["rx_ppm"] = ppm
        rel = (os.path.relpath(fp, args.path) if os.path.isdir(args.path)
               else os.path.basename(fp))
        label, src = ("", "") if args.no_label else label_for(fp)
        rec = decode_record(fp) or {}
        feat = {"file": rel, "label": label, "label_src": src,
                "pkg_time": rec.get("time", ""),
                "sensor_temp_c": rec.get("temperature_C", ""),
                "pressure": rec.get("pressure_kPa", rec.get("pressure_PSI", "")),
                "mod_decoded": rec.get("mod", ""), **feat}
        rows.append(feat)
        print(f"  {feat['file']:32s} cfo={feat['cfo_hz']:+8.0f}Hz "
              f"dev={feat['deviation_hz']:6.0f}Hz rise={feat['rise_us']:5.1f}us "
              f"snr={feat['snr_db']:4.0f}dB  {feat['label']}")
    if not rows:
        sys.exit("no bursts yielded features")
    out = args.output or os.path.join(
        args.path if os.path.isdir(args.path) else ".", "features.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} feature rows -> {out}")


# Hardware-only features. dur_us and env_cv are still written to features.csv
# but excluded here: they depend on packet length/content (protocol, message
# type), so they would let the classifier separate sensors by *what* they send
# rather than by the transmitter hardware.
FEATURE_COLS = ["cfo_hz", "deviation_hz", "obw_hz", "rise_us", "drift_hz"]
# Default for 'analyze': on the first Pi session (14 sensors, 28 labelled
# bursts) between/within-sensor spread ratio was cfo 110, deviation 1336,
# but obw 3.6, rise 6.4, drift 5.7 - those only add noise. Choose others with
# --features.
DEFAULT_ANALYZE = ["cfo_hz", "deviation_hz"]


def load_features(path, want=()):
    """X holds the `want` columns first, then the remaining FEATURE_COLS
    (those are only used for the per-sensor summary)."""
    csv_path = (os.path.join(path, "features.csv")
                if os.path.isdir(path) else path)
    if not os.path.exists(csv_path):
        sys.exit(f"no features.csv ({csv_path}); run 'features' first")
    rows = list(csv.DictReader(open(csv_path)))
    missing = [c for c in want if c not in rows[0]]
    if missing:
        sys.exit(f"features not in {csv_path}: {', '.join(missing)} "
                 f"(available: {', '.join(rows[0].keys())})")
    cols = [c for c in dict.fromkeys(list(want) + FEATURE_COLS) if c in rows[0]]
    X, labels, files = [], [], []
    for r in rows:
        try:
            vec = [float(r[c]) for c in cols]
        except ValueError:
            continue
        if any(np.isnan(vec)):
            vec = [0.0 if np.isnan(v) else v for v in vec]
        X.append(vec)
        labels.append(r.get("label", ""))
        files.append(r.get("file", ""))
    return np.array(X), cols, labels, files, csv_path


def pca2(Xz):
    U, S, Vt = np.linalg.svd(Xz - Xz.mean(0), full_matrices=False)
    return (Xz - Xz.mean(0)) @ Vt[:2].T


def cmd_analyze(args):
    want = [c.strip() for c in args.features.split(",") if c.strip()]
    X, cols, labels, files, csv_path = load_features(args.path, want)
    if len(X) < 3:
        sys.exit("need at least 3 bursts to analyze")
    Xs = X[:, :len(want)]                     # only these drive distances
    mu, sd = Xs.mean(0), Xs.std(0)
    sd[sd == 0] = 1
    Xz = (Xs - mu) / sd

    uniq = sorted(set(l for l in labels if l))
    has_labels = len(uniq) >= 2

    # separability: 1-NN leave-one-out label agreement. A sensor heard only
    # once can never find itself, so only bursts of sensors with >= 2 bursts
    # are scored (all bursts, labelled or not, still compete as neighbours).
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

    # unsupervised clustering
    k = args.k or (len(uniq) if has_labels else min(4, len(X) // 3))
    k = max(2, min(k, len(X) - 1))
    cent, clu = None, None
    if len(X) > k:
        best = None
        for seed in range(10):                 # keep the lowest-distortion restart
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

    # ---- report ----
    print(f"\n{len(X)} bursts; distance features: {', '.join(want)}")
    if has_labels:
        print(f"{len(uniq)} labelled sensors: {', '.join(uniq)}")
        print("\nper-sensor summary (mean +/- std):")
        print(f"  {'sensor':22s} {'n':>3} {'cfo_hz':>12} {'dev_hz':>10} "
              f"{'rise_us':>9} {'obw_hz':>9}")
        for u in uniq:
            m = [i for i in range(len(X)) if labels[i] == u]
            def ms(col):
                v = X[m, cols.index(col)]
                return f"{v.mean():.0f}+/-{v.std():.0f}"
            print(f"  {u:22s} {len(m):>3} {ms('cfo_hz'):>12} "
                  f"{ms('deviation_hz'):>10} "
                  f"{X[m, cols.index('rise_us')].mean():>8.1f}  "
                  f"{X[m, cols.index('obw_hz')].mean():>9.0f}")
        if nn_acc is None:
            print("\nno sensor has >= 2 bursts: separability can't be scored")
        else:
            print(f"\nseparability (1-NN leave-one-out agreement): {nn_acc:.0f}% "
                  f"of {n_scored} bursts from sensors heard >= 2 times "
                  f"({n_single} single-burst sensors only act as distractors)")
        if purity is not None:
            print(f"unsupervised k={k} cluster purity vs true sensors: {purity:.0f}%")
        verdict = ("sensors separate cleanly" if nn_acc and nn_acc > 90 else
                   "partial separation - needs better SNR or more features"
                   if nn_acc and nn_acc > 65 else
                   "sensors NOT separable with current features")
        print(f"VERDICT: {verdict}")
    else:
        print(f"no labels; unsupervised k={k} clustering only "
              f"(sizes: {[int((clu == c).sum()) for c in range(k)]})")

    # ---- plot ----
    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sc = pca2(Xz) if Xz.shape[1] >= 2 else np.c_[Xz[:, 0], np.zeros(len(Xz))]
        groups = labels if has_labels else [f"c{c}" for c in clu]
        gu = sorted(g for g in set(groups) if g)          # labelled groups
        colors = plt.cm.tab20(np.linspace(0, 1, 20))
        markers = "osD^vP*Xh<>p"
        style = {g: dict(color=colors[i % 20], marker=markers[i % len(markers)])
                 for i, g in enumerate(gu)}
        ci, di = cols.index("cfo_hz"), cols.index("deviation_hz")
        fig, (a1, a2, a3) = plt.subplots(
            1, 3, figsize=(19, 6.5), gridspec_kw={"width_ratios": [1, 1, 1.2]})
        unl = [i for i in range(len(X)) if not groups[i]]
        if unl:                                            # unlabelled: grey x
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
        a1.grid(alpha=0.3)
        a2.grid(alpha=0.3)
        a2.legend(fontsize=7, title="sensor" if has_labels else "cluster",
                  loc="best", ncol=1)
        # per-sensor strip: repeats of one sensor vs gaps between sensors
        order = sorted(gu, key=lambda g: np.mean(X[[i for i in range(len(X))
                                                    if groups[i] == g], ci]))
        for row, g in enumerate(order):
            v = X[[i for i in range(len(X)) if groups[i] == g], ci]
            a3.scatter(v / 1e3, np.full(len(v), row), s=45, edgecolor="k",
                       linewidth=0.3, **style[g])
            spread = f"sd {np.std(v):.0f} Hz" if len(v) > 1 else "1 burst"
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
    start, end, env, noise = segment(iq, rate)
    feat = extract_features(iq, rate)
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
    ax[1].set(ylabel="freq [kHz]", xlabel="")
    f = inst_freq(iq[start:end], rate) / 1e3
    ax[2].plot(f, lw=0.5)
    ax[2].set(ylabel="inst. freq [kHz]", xlabel="sample")
    if feat:
        ax[2].axhline(feat["cfo_hz"] / 1e3, color="r", ls="--",
                      label=f"cfo {feat['cfo_hz']:+.0f} Hz")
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


def make_burst(rate, cfo, dev, baud, rise_us, chirp_hz, snr_db,
               dur_us=3000, amp=0.5, rng=None):
    rng = rng or np.random.default_rng()
    n = int(rate * dur_us / 1e6)
    sps = max(1, int(rate / baud))
    bits = rng.integers(0, 2, n // sps + 2)
    sym = np.repeat(bits, sps)[:n]
    freq = cfo + np.where(sym > 0, dev, -dev).astype(float)
    ramp_n = max(1, int(rate * rise_us / 1e6))
    freq[:ramp_n] += chirp_hz * np.exp(-np.linspace(0, 4, ramp_n))   # settling chirp
    ph = 2 * np.pi * np.cumsum(freq) / rate
    envr = np.ones(n)
    envr[:ramp_n] = 1 - np.exp(-np.linspace(0, 4, ramp_n))           # turn-on ramp
    sig = amp * envr * np.exp(1j * ph)
    pad = int(rate * 3e-3)                               # realistic noise lead-in/out
    out = np.zeros(pad * 2 + n, dtype=complex)
    out[pad:pad + n] = sig
    npow = (amp ** 2 / 2) / (10 ** (snr_db / 10))
    out += np.sqrt(npow / 2) * (rng.standard_normal(len(out)) +
                                1j * rng.standard_normal(len(out)))
    return out.astype(np.complex64)


def cmd_synth(args):
    rng = np.random.default_rng(args.seed)
    outdir = args.output
    os.makedirs(outdir, exist_ok=True)
    rate = args.rate or 1_024_000.0
    # per-sensor "hardware": distinct crystal offset, deviation, rise, chirp
    base_cfo = rng.uniform(-35e3, 35e3, args.sensors)
    base_dev = rng.uniform(35e3, 45e3, args.sensors)
    base_rise = rng.uniform(5, 25, args.sensors)
    base_chirp = rng.uniform(-8e3, 8e3, args.sensors)
    baud = 10_000.0
    manifest = []
    for s in range(args.sensors):
        for b in range(args.bursts):
            iq = make_burst(
                rate,
                cfo=base_cfo[s] + rng.normal(0, 400),      # small per-burst jitter
                dev=base_dev[s] + rng.normal(0, 300),
                baud=baud,
                rise_us=base_rise[s] + rng.normal(0, 1),
                chirp_hz=base_chirp[s] + rng.normal(0, 300),
                snr_db=args.snr, rng=rng)
            fn = f"synthS{s}_b{b:02d}_433.92M_{int(rate/1e3)}k.cs16"
            save_cs16(os.path.join(outdir, fn), iq)
            manifest.append({"sensor": f"S{s}", "cfo_hz": round(base_cfo[s]),
                             "dev_hz": round(base_dev[s])})
    json.dump(manifest, open(os.path.join(outdir, "truth.json"), "w"), indent=2)
    print(f"generated {args.sensors} sensors x {args.bursts} bursts "
          f"(SNR {args.snr} dB) -> {outdir}/")
    print("true carrier offsets:",
          {f"S{i}": f"{base_cfo[i]/1e3:+.1f}kHz" for i in range(args.sensors)})


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="RF-DNA fingerprinting for TPMS bursts",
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

    p = sub.add_parser(
        "calibrate",
        help=f"measure the receiver's ppm error and store it in <capture>/{CAL_FILE}")
    p.add_argument("file", nargs="?", help="IQ recording of a reference carrier "
                   "(.cfile from uhd_rx_cfile, .cs16, .cu8, .cf32)")
    p.add_argument("--ref-freq", type=float, help="TRUE frequency of the reference [Hz]")
    p.add_argument("--center", type=float, help="frequency the SDR was tuned to [Hz]")
    p.add_argument("--samp-rate", type=float, help="sample rate of the recording [S/s]")
    p.add_argument("--search", type=float, default=20e3,
                   help="search +/- this many Hz around the expected tone")
    p.add_argument("--ppm", type=float,
                   help="skip measuring: store a ppm obtained elsewhere "
                        "(e.g. LTE-Cell-Scanner / kalibrate)")
    p.add_argument("-c", "--capture", help="capture folder to append the result to")
    p.add_argument("--note", help="free text stored with the entry")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("analyze", help="cluster + plot + separability verdict")
    p.add_argument("path", help="folder with features.csv, or a features.csv")
    p.add_argument("--k", type=int, help="clusters (default = #labelled sensors)")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--features", default=",".join(DEFAULT_ANALYZE),
                   help="comma-separated feature columns used for distances "
                        f"(default {','.join(DEFAULT_ANALYZE)}; e.g. add rise_us)")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("inspect", help="plot one burst (envelope, spectrogram, freq)")
    p.add_argument("file")
    p.add_argument("--save", metavar="PNG", help="save instead of showing")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("synth", help="fabricate synthetic sensors to test the pipeline")
    p.add_argument("-o", "--output", default="synth_caps")
    p.add_argument("--sensors", type=int, default=4)
    p.add_argument("--bursts", type=int, default=12)
    p.add_argument("--snr", type=float, default=25, help="burst SNR in dB")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_synth)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
