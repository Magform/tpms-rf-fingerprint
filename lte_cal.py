#!/usr/bin/env python3
"""
Receiver frequency calibration WITHOUT external hardware, using LTE base
stations as the reference ("signals of opportunity").

Why it works
  LTE eNodeBs must hold their carrier within +/-0.05 ppm (3GPP TS 36.104),
  ~40x better than the B200's TCXO (+/-2 ppm). LTE is OFDM with a cyclic
  prefix (CP): correlating each CP with the end of its symbol gives the
  residual frequency offset with ~Hz precision.

The ambiguity, and how it is resolved
  The CP only measures the offset modulo one subcarrier (15 kHz), and we don't
  know which 100 kHz raster point is the true carrier centre, so a single
  carrier gives the offset only modulo 5 kHz (15k and 100k share a 5k grid).
  An alias shifts the reading by a fixed number of HERTZ, while the receiver
  error is a fixed number of PPM (scales with frequency). Measuring carriers
  in different bands (e.g. 806 MHz and 1850 MHz) leaves exactly one ppm value
  consistent with all of them. A previous calibration is used as a prior
  (the TCXO cannot drift by the 2.7-6 ppm separating aliases); with neither,
  a single carrier is accepted only if exactly one alias falls inside the
  B200's plausible +/-3 ppm window. The PSS (LTE sync signal) is only used to
  confirm that a frequency really carries LTE.

  python lte_cal.py scan                       # find LTE carriers (cached)
  python lte_cal.py auto -c capture_dir        # measure + append rx_cal.json
  python lte_cal.py measure --freq 806e6       # raw measurement, one carrier

Results go to <capture>/rx_cal.json in the format 'rf_dna.py features' reads.
Calibrate PARKED (Doppler at 50 km/h / 800 MHz is ~0.05 ppm).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# EU LTE FDD downlink bands [MHz]; centres are on the 100 kHz raster.
BANDS = {
    20: (791.0, 821.0),
    8: (925.0, 960.0),
    3: (1805.0, 1880.0),
    1: (2110.0, 2170.0),
    7: (2620.0, 2690.0),
}
DEFAULT_BANDS = "20,3,1,7,8"
MCR = 30.72e6                 # master clock: exact LTE rates by even decimation
FS_SCAN = 7.68e6              # wide capture for scanning (decim 4)
FS_MEAS = 1.92e6              # 128-pt LTE OFDM rate (decim 16)
N_FFT = 128                   # OFDM symbol length at 1.92 MS/s
PSS_PERIOD = 9600             # 5 ms at 1.92 MS/s
PSS_THRESHOLD = 12.0          # folded peak / median; noise gives ~3-5
ALIAS_HZ = 5000.0             # 15 kHz subcarrier x 100 kHz raster ambiguity
PLAUSIBLE_PPM = 3.0           # B200 TCXO spec +/-2 ppm, plus margin
LTE_TOL_PPM = 0.06            # eNodeB accuracy + our noise
MAX_SIGMA_PPM = 0.03          # quality gate: noisier measurements are ignored
DEFAULT_CACHE = os.path.expanduser("~/.cache/tpms/lte_carriers.json")
CAL_FILE = "rx_cal.json"

# normal-CP slot at 1.92 MS/s: symbol 0 = 10 CP + 128, symbols 1-6 = 9 + 128
SLOT = 960
SYM_STARTS = [0] + [138 + 137 * (i - 1) for i in range(1, 7)]
SYM_CP = [10] + [9] * 6


# ------------------------------------------------------------------ DSP
def pss_templates():
    """Time-domain PSS (N_ID_2 = 0,1,2 -> ZC roots 25, 29, 34), 128 samples."""
    out = []
    n = np.arange(62)
    k = np.concatenate([np.arange(-31, 0), np.arange(1, 32)])
    for u in (25, 29, 34):
        d = np.where(n <= 30, np.exp(-1j * np.pi * u * n * (n + 1) / 63),
                     np.exp(-1j * np.pi * u * (n + 1) * (n + 2) / 63))
        X = np.zeros(N_FFT, complex)
        X[k % N_FFT] = d
        t = np.fft.ifft(X)
        out.append(t / np.linalg.norm(t))
    return out


PSS = pss_templates()


def cp_offset(y, fs=FS_MEAS):
    """Coarse residual offset [Hz] (mod 15 kHz) from untimed CP correlation."""
    y = y - y.mean()                              # DC would bias toward 0 Hz
    r = np.sum(y[N_FFT:] * np.conj(y[:-N_FFT]))
    return float(np.angle(r) * fs / (2 * np.pi * N_FFT))


def cp_mask(guard=2):
    """Indices (within a slot) of CP samples, skipping `guard` leading ones."""
    return np.concatenate([np.arange(st + guard, st + cp)
                           for st, cp in zip(SYM_STARTS, SYM_CP)])


CP_IDX = cp_mask()


def cp_timed(y, fs=FS_MEAS):
    """Fine offset [Hz] (mod 15 kHz) using only CP samples.

    Slot timing comes from the CP structure itself (lag-128 products folded
    over the 0.5 ms slot), so it does not depend on the PSS and is immune to
    the PSS's frequency/time ambiguity. Returns (eps, s0).
    """
    y = y - y.mean()
    m = y[N_FFT:] * np.conj(y[:-N_FFT])
    K = len(m) // SLOT
    M = m[:K * SLOT].reshape(K, SLOT).sum(0)      # coherent fold (eps constant)
    tmpl = np.zeros(SLOT)
    tmpl[CP_IDX] = 1.0
    # circular correlation of |M| with the CP layout -> slot start
    score = np.real(np.fft.ifft(np.fft.fft(np.abs(M)) *
                                np.conj(np.fft.fft(tmpl))))
    s0 = int(np.argmax(score))
    r = M[(s0 + CP_IDX) % SLOT].sum()
    return float(np.angle(r) * fs / (2 * np.pi * N_FFT)), s0


def pss_metric(y, fs=FS_MEAS):
    """PSS correlation folded over the 5 ms period: (metric, N_ID_2).
    Noise-only gives ~3-5, LTE gives tens to thousands."""
    L = len(y)
    K = L // PSS_PERIOD
    if K < 2:
        raise ValueError("need >= 10 ms of samples")
    eps = cp_offset(y, fs)
    y = y * np.exp(-2j * np.pi * eps * np.arange(L) / fs)
    Y = np.fft.fft(y)
    best = (0.0, -1)
    for nid, t in enumerate(PSS):
        c = np.fft.ifft(Y * np.conj(np.fft.fft(t, L)))
        P = (np.abs(c[:K * PSS_PERIOD]) ** 2).reshape(K, PSS_PERIOD).sum(0)
        mtr = float(P.max() / (np.median(P) + 1e-30))
        if mtr > best[0]:
            best = (mtr, nid)
    return best


def subband(X, fs, offset):
    """From the FFT X of a wide capture, extract the FS_MEAS-wide band centred
    `offset` Hz away as a baseband signal at FS_MEAS (ideal shift+decimate)."""
    N = len(X)
    bw = int(round(FS_MEAS / fs * N))
    c = int(round(offset / fs * N))
    idx = (c + np.arange(-bw // 2, bw // 2)) % N
    return np.fft.ifft(np.fft.ifftshift(X[idx])) * (bw / N)


# ------------------------------------------------------------------ ambiguity
def candidates(raw, lo=-12.0, hi=12.0):
    """All receiver-error values [ppm] compatible with one raw measurement."""
    f, a, eps = raw["freq"], raw["tuned"], raw["eps_hz"]
    out = []
    for j in range(-int(hi * f / 1e6 / ALIAS_HZ) - 2,
                   int(hi * f / 1e6 / ALIAS_HZ) + 3):
        ppm = (f / (a + eps + j * ALIAS_HZ) - 1) * 1e6
        if lo <= ppm <= hi:
            out.append(ppm)
    return np.array(out)


def resolve(raws, prior=None):
    """Combine raw measurements into one receiver error.

    Returns dict(ppm, ppm_sigma, used, how) or None if ambiguous. `used`
    indexes into `raws`; measurements failing the quality gate are ignored.
    """
    good = [i for i, r in enumerate(raws) if sigma_ppm(r) <= MAX_SIGMA_PPM]
    if not good:
        return None
    res = _resolve([raws[i] for i in good], prior)
    if res:
        res["used"] = [good[i] for i in res["used"]]
    return res


def sigma_ppm(r):
    return r["eps_sigma_hz"] / r["freq"] * 1e6


def _resolve(raws, prior):
    cands = [candidates(r) for r in raws]
    tol = [max(LTE_TOL_PPM, 3 * r["eps_sigma_hz"] / r["freq"] * 1e6) for r in raws]
    grid = np.arange(-12, 12, 0.002)
    dist = np.stack([np.min(np.abs(grid[:, None] - c[None, :]), axis=1)
                     for c in cands])                     # (n_raw, n_grid)
    ok = dist <= np.array(tol)[:, None]
    score = ok.sum(0)

    def pick(e0):
        use = [i for i in range(len(raws))
               if np.min(np.abs(cands[i] - e0)) <= tol[i] * 1.5]
        vals = [cands[i][np.argmin(np.abs(cands[i] - e0))] for i in use]
        w = [1 / max(raws[i]["eps_sigma_hz"] / raws[i]["freq"] * 1e6, 0.005) ** 2
             for i in use]
        ppm = float(np.average(vals, weights=w))
        spread = float(np.ptp(vals)) if len(vals) > 1 else 0.0
        sig = max(float(1 / np.sqrt(np.sum(w))), spread / 2)
        return ppm, sig, use

    # distinct carriers (>=50 MHz apart) actually break the alias ambiguity
    def n_distinct(use):
        fs = sorted(raws[i]["freq"] for i in use)
        return 1 + sum(1 for a, b in zip(fs, fs[1:]) if b - a > 50e6)

    best = score.max()
    regions = []                                   # contiguous best-score runs
    idx = np.where(score == best)[0]
    for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        regions.append(float(grid[run].mean()))
    if best >= 2 and len(regions) == 1:
        ppm, sig, use = pick(regions[0])
        if n_distinct(use) >= 2:
            return {"ppm": ppm, "ppm_sigma": sig, "used": use,
                    "how": f"multi-band consistent ({len(use)} carriers)"}
    # fall back: prior from the last good calibration
    if prior is not None:
        near = [e for e in regions if abs(e - prior) <= 0.7]
        if len(near) == 1:
            ppm, sig, use = pick(near[0])
            return {"ppm": ppm, "ppm_sigma": sig, "used": use,
                    "how": f"nearest alias to previous {prior:+.2f} ppm"}
    # last resort: a single alias inside the plausible TCXO window
    inside = [e for e in regions if abs(e) <= PLAUSIBLE_PPM]
    if len(inside) == 1:
        ppm, sig, use = pick(inside[0])
        return {"ppm": ppm, "ppm_sigma": sig, "used": use,
                "how": f"only alias within +/-{PLAUSIBLE_PPM:g} ppm (assumed)"}
    return None


# ------------------------------------------------------------------ radio
class Radio:
    def __init__(self, antenna="RX2", gain=50, device="type=b200"):
        import uhd
        self.uhd = uhd
        self.u = uhd.usrp.MultiUSRP(f"{device},master_clock_rate={MCR}")
        self.u.set_rx_antenna(antenna, 0)
        self.gain = gain
        self.u.set_rx_gain(gain, 0)
        self.rate = None
        self.rx = None

    def _stream(self, rate):
        if self.rate != rate:
            self.u.set_rx_rate(rate, 0)
            self.rate = self.u.get_rx_rate(0)
            sa = self.uhd.usrp.StreamArgs("fc32", "sc16")
            sa.channels = [0]
            self.rx = self.u.get_rx_stream(sa)

    def tune(self, f):
        self.u.set_rx_freq(self.uhd.types.TuneRequest(f), 0)
        t_end = time.time() + 1.0
        while time.time() < t_end:
            if self.u.get_rx_sensor("lo_locked", 0).to_bool():
                break
            time.sleep(0.005)
        return self.u.get_rx_freq(0)              # actual (coerced) frequency

    def grab(self, rate, n, settle=0.01):
        self._stream(rate)
        skip = int(settle * self.rate)
        total = n + skip
        out = np.empty(total, np.complex64)
        buf = np.empty(1 << 16, np.complex64)
        md = self.uhd.types.RXMetadata()
        cmd = self.uhd.types.StreamCMD(self.uhd.types.StreamMode.num_done)
        cmd.num_samps = total
        cmd.stream_now = True
        self.rx.issue_stream_cmd(cmd)
        got = 0
        while got < total:
            k = self.rx.recv(buf, md, 1.0)
            if md.error_code == self.uhd.types.RXMetadataErrorCode.timeout:
                break
            k = min(k, total - got)
            out[got:got + k] = buf[:k]
            got += k
        if got < total:
            raise RuntimeError(f"short capture ({got}/{total})")
        return out[skip:]

    def set_gain(self, g):
        self.gain = float(np.clip(g, 0, 76))
        self.u.set_rx_gain(self.gain, 0)

    def temperature(self):
        try:
            return float(self.u.get_rx_sensor("temp", 0).to_real())
        except Exception:
            return None

    def serial(self):
        try:
            return self.u.get_usrp_rx_info(0).get("mboard_serial", "")
        except Exception:
            return ""


# ------------------------------------------------------------------ scan
def scan(radio, bands, verbose=True):
    """LTE carriers [{freq, metric, nid2, band}], best first, >=1 MHz apart.

    A reported freq may be an alias (+/-100 kHz) of the true centre; that is
    fine, resolve() accounts for it.
    """
    found = []
    step, half = 5.8e6, 2.88e6                    # keep 1.92 MHz inside 7.68
    for b in bands:
        lo, hi = BANDS[b]
        lo, hi = lo * 1e6 + 0.7e6, hi * 1e6 - 0.7e6
        if verbose:
            print(f"band {b}: {lo/1e6:.1f}-{hi/1e6:.1f} MHz", flush=True)
        fc = lo + half
        while fc - half <= hi:
            fc_r = round(fc / 1e5) * 1e5
            actual = radio.tune(fc_r)
            x = radio.grab(FS_SCAN, int(FS_SCAN * 0.04))
            X = np.fft.fft(x - x.mean())
            for off in np.arange(-half, half + 1, 1e5):
                f = fc_r + off
                if lo <= f <= hi:
                    mtr, nid = pss_metric(subband(X, radio.rate, off + fc_r - actual))
                    if mtr >= PSS_THRESHOLD:
                        found.append({"freq": float(f), "metric": round(mtr, 1),
                                      "nid2": nid, "band": b})
            fc += step
    found.sort(key=lambda d: -d["metric"])
    uniq = []
    for d in found:
        if all(abs(d["freq"] - u["freq"]) >= 1e6 for u in uniq):
            uniq.append(d)
    if verbose:
        for d in uniq:
            print(f"  LTE {d['freq']/1e6:8.1f} MHz  band {d['band']:>2}  "
                  f"PSS {d['metric']:6.1f}")
        if not uniq:
            print("  no LTE carriers found")
    return uniq


def pick_carriers(carriers, n=4):
    """Best carrier of each band first (different bands break aliasing)."""
    out, seen = [], set()
    for c in carriers:
        if c["band"] not in seen:
            out.append(c)
            seen.add(c["band"])
    for c in carriers:
        if c not in out:
            out.append(c)
    return out[:n]


# ------------------------------------------------------------------ measure
def measure_raw(radio, freq, secs=0.5, blocks=8):
    """Offset of one LTE carrier, modulo the 5 kHz alias grid."""
    actual = radio.tune(freq)
    n = int(FS_MEAS * secs)
    for _ in range(4):                            # crude AGC: avoid clipping
        y = radio.grab(FS_MEAS, n)
        peak = float(np.max(np.abs(y)))
        if peak > 0.7 and radio.gain > 0:
            radio.set_gain(radio.gain - 10)
        elif peak < 0.05 and radio.gain < 76:
            radio.set_gain(radio.gain + 10)
        else:
            break
    mtr, nid = pss_metric(y)
    if mtr < PSS_THRESHOLD:
        raise RuntimeError(f"no LTE at {freq/1e6:.1f} MHz (PSS {mtr:.1f})")
    eps, _ = cp_timed(y)
    parts = [cp_timed(p)[0] for p in np.array_split(y, blocks)]
    d = (np.array(parts) - eps + 7500) % 15000 - 7500     # unwrap vs eps
    sigma = float(np.std(d) / np.sqrt(blocks))
    return {"freq": float(freq), "tuned": float(actual), "eps_hz": eps,
            "eps_sigma_hz": sigma, "pss_metric": round(mtr, 1), "nid2": nid,
            "gain_db": radio.gain}


# ------------------------------------------------------------------ storage
def load_cache(path):
    try:
        return json.load(open(path))
    except Exception:
        return {"carriers": []}


def save_cache(path, **kw):
    data = load_cache(path)
    data.update(kw)
    data["updated"] = time.time()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    json.dump(data, open(tmp, "w"), indent=2)
    os.replace(tmp, path)


def append_cal(capdir, entry):
    p = os.path.join(capdir, CAL_FILE)
    data = json.load(open(p)) if os.path.exists(p) else {"entries": []}
    data["entries"].append(entry)
    tmp = p + ".tmp"
    json.dump(data, open(tmp, "w"), indent=2)
    os.replace(tmp, p)                            # atomic: safe on power loss
    return p


def auto_calibrate(capdir=None, cache=DEFAULT_CACHE, bands=DEFAULT_BANDS,
                   antenna="RX2", gain=50, note="", verbose=True, radio=None):
    """Measure the receiver error from LTE; append to <capdir>/rx_cal.json.

    Uses cached carriers (fast), rescans when they don't answer or don't
    resolve. Returns the entry, or None on failure.
    """
    radio = radio or Radio(antenna=antenna, gain=gain)
    band_list = [int(b) for b in str(bands).split(",") if b.strip()]
    cached = load_cache(cache)
    prior = cached.get("last_ppm")
    if prior is not None and time.time() - cached.get("last_time", 0) > 90 * 86400:
        prior = None                              # very old: don't trust as prior
    result, raws = None, []
    for rescan in (False, True):
        carriers = (scan(radio, band_list, verbose) if rescan
                    else cached.get("carriers", []))
        if rescan:
            save_cache(cache, carriers=carriers)
        raws = []
        for c in pick_carriers(carriers, n=8):
            try:
                r = measure_raw(radio, c["freq"])
                r["band"] = c["band"]
                raws.append(r)
            except Exception as ex:
                if verbose:
                    print(f"  {c['freq']/1e6:.1f} MHz: {ex}", file=sys.stderr)
                continue
            good_bands = {x["band"] for x in raws if sigma_ppm(x) <= MAX_SIGMA_PPM}
            n_good = sum(1 for x in raws if sigma_ppm(x) <= MAX_SIGMA_PPM)
            if len(good_bands) >= 2 and n_good >= 3:
                break                             # enough to resolve + cross-check
        result = resolve(raws, prior)
        if result:
            break
    if not result:
        if verbose:
            print("calibration FAILED: no LTE carrier, or ambiguous "
                  f"({len(raws)} measured)", file=sys.stderr)
        return None
    entry = {"ppm": result["ppm"], "ppm_sigma": result["ppm_sigma"],
             "unix_time": time.time(), "method": "lte",
             "resolved_by": result["how"],
             "carriers": [raws[i] for i in result["used"]],
             "rx_temp_c": radio.temperature(), "serial": radio.serial(),
             "note": note}
    save_cache(cache, last_ppm=result["ppm"], last_time=entry["unix_time"])
    if verbose:
        t = entry["rx_temp_c"]
        print(f"receiver error {entry['ppm']:+.3f} +/- {entry['ppm_sigma']:.3f} ppm "
              f"(= {entry['ppm']*433.92:+.0f} Hz at 433.92 MHz)"
              + (f", B200 {t:.1f} C" if t is not None else "")
              + f"  [{result['how']}]")
    if capdir:
        p = append_cal(capdir, entry)
        if verbose:
            print(f"-> {p}")
    return entry


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description="B200 ppm calibration from LTE",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--antenna", default="RX2")
    ap.add_argument("--gain", type=float, default=50)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="find LTE carriers and cache them")
    p.add_argument("--bands", default=DEFAULT_BANDS)

    p = sub.add_parser("measure", help="raw offset of one carrier (mod 5 kHz)")
    p.add_argument("--freq", type=float, required=True)
    p.add_argument("--secs", type=float, default=0.5)

    p = sub.add_parser("auto", help="measure + resolve + append to rx_cal.json")
    p.add_argument("--bands", default=DEFAULT_BANDS)
    p.add_argument("-c", "--capture", help="append result to <capture>/rx_cal.json")
    p.add_argument("--note", default="")

    a = ap.parse_args()
    if a.cmd == "scan":
        save_cache(a.cache, carriers=scan(Radio(a.antenna, a.gain),
                                          [int(b) for b in a.bands.split(",")]))
        print(f"cached -> {a.cache}")
    elif a.cmd == "measure":
        r = measure_raw(Radio(a.antenna, a.gain), a.freq, a.secs)
        r["ppm_candidates"] = [round(x, 3) for x in candidates(r, -5, 5)]
        print(json.dumps(r, indent=2))
    else:
        sys.exit(0 if auto_calibrate(a.capture, a.cache, a.bands, a.antenna,
                                     a.gain, a.note) else 1)


if __name__ == "__main__":
    main()
