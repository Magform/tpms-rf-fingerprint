#!/usr/bin/env python3
"""
Task - OPEN-SET evaluation: can the attacker tell a NEW sensor (car) from a
known one?

The identification tests in analysis_classify.py are closed-set: every scored
burst belongs to an enrolled sensor, so the classifier always answers with
some known sensor. A roadside attacker mostly hears strangers. Here every
decision gets a rejection threshold tau (nearest match farther than tau ->
"new sensor") and we measure, sweeping tau:

  open-set EER  threshold where (known bursts rejected or misidentified)
                = (strangers accepted as some enrolled sensor)
  TPIR@x%       known bursts correctly identified when at most x% of the
                strangers are accepted

Protocols (CFO + deviation, like the recommended classifier):
  across days  leave-one-session-out: enrolled = the other sessions; bursts of
               sensors never seen there are the strangers (28 known / 97 new)
  same day     known = leave-one-burst-out on repeated sensors; every burst is
               also scored as a stranger with ALL bursts of its sensor removed
               (95 known / 125 new)
  flat = every enrolled sensor competes; gated = only the same decoder family

Models: the nearest centroid of analysis_classify.py + threshold, and seven
open-set alternatives fitted on the training split only: Mahalanobis distance
on the pooled within-sensor noise of each modulation (with/without an SNR
noise model), likelihood ratio against the enrolled population (GMM-UBM
style, with/without SNR), nearest-neighbour distance ratio (OSNN) on
standardised and on Mahalanobis distances, and a simplified extreme value
machine. SNR only sets how reliable a burst is - never an identity feature.

Finally a Monte-Carlo with the measured CFO statistics compares single-wheel
and whole-car (4 wheels) decisions in the open set.

  python3 analysis_openset.py
Reads results/analysis/all/features.csv ; writes results/analysis/openset.png
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import weibull_min

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
import analysis_classify as AC  # noqa: E402

FEATURES = os.path.join(REPO, "results", "analysis", "all", "features.csv")
FLOOR = 5.0 ** 2              # Hz^2, numerical floor on a variance
SIGMA_BETWEEN = 7300.0        # between-sensor CFO std, as analysis_collision.py

BASELINE = "Nearest centroid + threshold"
ALTERNATIVES = ["OSNN (standardized)", "OSNN (Mahalanobis)", "Mahalanobis",
                "Mahalanobis SNR-aware", "Likelihood ratio",
                "Likelihood ratio SNR-aware", "EVM (simplified)"]
PROTOCOLS = [("across days", False), ("across days", True),
             ("same day", False), ("same day", True)]


# ----------------------------------------------------------- data
def load(path=FEATURES):
    df = pd.read_csv(path)
    df = df[df["label"].notna() & (df["label"] != "")]
    y = df["label"].to_numpy(str)
    proto = np.array([AC.protocol(v) for v in y])
    return {"X": df[["cfo_hz", "deviation_hz"]].to_numpy(float), "y": y,
            "sess": df["file"].str.split("/").str[0].to_numpy(str),
            "proto": proto,
            "grp": np.where(np.char.startswith(proto, "Schrader"), "ASK", "FSK"),
            "snr": 10 ** (df["snr_db"].to_numpy(float) / 10)}


# ----------------------------------------------------------- baseline
def nc_score(D, tr, i, gate):
    """Nearest centroid of analysis_classify.py on the enrolled set.
    Returns (acceptance score = -distance, predicted sensor)."""
    m = (tr & (D["proto"] == D["proto"][i])) if gate else tr
    if not m.any():
        return -np.inf, None
    nc = AC.NearestCentroid().fit(D["X"][m], D["y"][m])
    d = nc.distances(D["X"][i][None])[0]
    j = d.argmin()
    return -d[j], nc.classes[j]


# ----------------------------------------------------------- alternatives
class Fold:
    """Statistics of one training split, used by the alternative models."""

    def __init__(self, D, tr):
        X, y, g, p, snr = (D[k][tr] for k in ("X", "y", "grp", "proto", "snr"))
        self.X, self.y, self.g = X, y, g
        self.cls = np.unique(y)
        self.mu = np.array([X[y == c].mean(0) for c in self.cls])
        self.n = np.array([(y == c).sum() for c in self.cls])
        self.cg = np.array([g[y == c][0] for c in self.cls])
        self.cp = np.array([p[y == c][0] for c in self.cls])
        sd = X.std(0)
        sd[sd == 0] = 1
        self.sd = sd
        # pooled within-sensor variance per modulation group, and the constant
        # c of an SNR noise model var = c / snr (Cramer-Rao-like scaling)
        self.var, self.c = {}, {}
        for grp in ("FSK", "ASK"):
            r2, rs, w = np.zeros(2), np.zeros(2), 0
            for c, mu, n, cg in zip(self.cls, self.mu, self.n, self.cg):
                if cg != grp or n < 2:
                    continue
                m = y == c
                res = (X[m] - mu) ** 2 * n / (n - 1)
                r2 += res.sum(0)
                rs += (res * snr[m][:, None]).sum(0)
                w += n
            self.var[grp] = np.maximum(r2 / w, FLOOR) if w else None
            self.c[grp] = rs / w if w else None
        for grp, other in (("FSK", "ASK"), ("ASK", "FSK")):
            if self.var[grp] is None:
                self.var[grp], self.c[grp] = self.var[other], self.c[other]
        if self.var["FSK"] is None:                 # no repeated sensor at all
            for grp in ("FSK", "ASK"):
                self.var[grp], self.c[grp] = np.full(2, FLOOR), np.full(2, FLOOR)
        # uncertainty of each centroid (mean of n bursts)
        self.cvar_hom = np.array([self.var[cg] / n for cg, n in zip(self.cg, self.n)])
        self.cvar_snr = np.array([
            np.mean([np.maximum(self.c[cg] / q, FLOOR) for q in snr[y == c]], 0) / n
            for c, cg, n in zip(self.cls, self.cg, self.n)])
        self.evm = self._fit_evm()

    def _fit_evm(self, tail=10):
        """Per sensor, a Weibull fitted to the half-distances to the closest
        bursts of OTHER sensors (Rudd et al.'s margin distribution)."""
        out = []
        for k in range(len(self.cls)):
            neg = (self.y != self.cls[k]) & (self.g == self.cg[k])
            if neg.sum() < 3:
                out.append(None)
                continue
            d = np.sqrt((((self.X[neg] - self.mu[k]) ** 2)
                         / self.var[self.cg[k]]).sum(1)) / 2
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    kap, _, lam = weibull_min.fit(np.sort(d)[:tail], floc=0)
                out.append((kap, lam))
            except Exception:
                out.append(None)
        return out


def alt_scores(D, f, i, gate):
    """Acceptance score (higher = more likely a known sensor) and predicted
    sensor for every alternative model."""
    x, grp, snr = D["X"][i], D["grp"][i], D["snr"][i]
    k = (np.where(f.cp == D["proto"][i])[0] if gate else np.arange(len(f.cls)))
    if len(k) == 0:
        return {m: (-np.inf, None) for m in ALTERNATIVES}
    out = {}
    d = np.sqrt((((x - f.mu[k]) / f.sd) ** 2).sum(1))
    o = np.argsort(d)
    out["OSNN (standardized)"] = (-(d[o[0]] / d[o[1]]) if len(o) > 1 else 0.0,
                                  f.cls[k[o[0]]])
    for snr_aware in (False, True):
        tag = " SNR-aware" if snr_aware else ""
        qv = np.maximum(f.c[grp] / snr, FLOOR) if snr_aware else f.var[grp]
        S = qv + (f.cvar_snr[k] if snr_aware else f.cvar_hom[k])
        d2 = (((x - f.mu[k]) ** 2) / S).sum(1)
        o = np.argsort(d2)
        out["Mahalanobis" + tag] = (-d2[o[0]], f.cls[k[o[0]]])
        if not snr_aware:
            out["OSNN (Mahalanobis)"] = (
                -np.sqrt(d2[o[0]] / d2[o[1]]) if len(o) > 1 else 0.0, f.cls[k[o[0]]])
        # likelihood ratio: this sensor vs. a random enrolled-population sensor
        # (KDE of the enrolled means, Scott bandwidth, plus measurement noise)
        logn = -0.5 * d2 - 0.5 * np.log(2 * np.pi * S).sum(1)
        mus = f.mu[k]
        H = (len(k) ** (-1 / 6) * (mus.std(0) if len(k) > 1 else np.full(2, 1e3))) ** 2
        Sb = S + H
        lb = (-0.5 * (((x - mus) ** 2) / Sb).sum(1)
              - 0.5 * np.log(2 * np.pi * Sb).sum(1))
        j = np.argmax(logn)
        out["Likelihood ratio" + tag] = (
            logn[j] - (np.logaddexp.reduce(lb) - np.log(len(k))), f.cls[k[j]])
    best, lab = -np.inf, None
    with np.errstate(over="ignore"):
        for kk in k:
            e = f.evm[kk]
            if e is None:
                continue
            dd = np.sqrt((((x - f.mu[kk]) ** 2) / f.var[f.cg[kk]]).sum())
            psi = np.exp(-(dd / e[1]) ** e[0])
            if psi > best:
                best, lab = psi, f.cls[kk]
    out["EVM (simplified)"] = (best, lab)
    return out


# ----------------------------------------------------------- protocols
def run(D, protocol, gate, alternatives=True):
    """Trials of one protocol: {model: [(sensor, is_known, score, correct)]}"""
    models = [BASELINE] + (ALTERNATIVES if alternatives else [])
    T = {m: [] for m in models}
    y = D["y"]

    def add(tr, i, known, fold=None):
        s, p = nc_score(D, tr, i, gate)
        T[BASELINE].append((y[i], known, s, p == y[i]))
        if alternatives:
            sc = alt_scores(D, fold or Fold(D, tr), i, gate)
            for m in ALTERNATIVES:
                T[m].append((y[i], known, sc[m][0], sc[m][1] == y[i]))

    if protocol == "across days":
        for s in np.unique(D["sess"]):
            tr = D["sess"] != s
            enrolled = set(y[tr])
            fold = Fold(D, tr) if alternatives else None
            for i in np.where(~tr)[0]:
                add(tr, i, y[i] in enrolled, fold)
    else:
        count = {u: (y == u).sum() for u in set(y)}
        for i in range(len(y)):
            if count[y[i]] >= 2:                        # known: leave this burst out
                tr = np.ones(len(y), bool)
                tr[i] = False
                add(tr, i, True)
            add(y != y[i], i, False)                    # stranger: whole sensor out
    return T


def metrics(trials):
    """Open-set EER, TPIR at 5%/10% of strangers accepted, closed-set accuracy,
    and the TPIR-vs-FPIR curve."""
    kn = np.array([s for _, k, s, _ in trials if k])
    kc = np.array([c for _, k, _, c in trials if k])
    un = np.array([s for _, k, s, _ in trials if not k])
    th = np.unique(np.r_[kn, un, np.inf, -np.inf])
    tpir = np.array([np.mean((kn >= h) & kc) for h in th])
    fpir = np.array([np.mean(un >= h) for h in th])
    e = np.argmin(np.abs((1 - tpir) - fpir))
    return {"eer": ((1 - tpir[e]) + fpir[e]) / 2,
            "tpir5": tpir[fpir <= 0.05].max(), "tpir10": tpir[fpir <= 0.10].max(),
            "closed": kc.mean(), "n_known": len(kn), "n_new": len(un),
            "fpir": fpir, "tpir": tpir}


def evaluate(D=None, alternatives=True):
    """{(protocol, gate): {model: metrics}} plus the raw trials."""
    D = load() if D is None else D
    res, raw = {}, {}
    for protocol, gate in PROTOCOLS:
        T = run(D, protocol, gate, alternatives)
        raw[(protocol, gate)] = T
        res[(protocol, gate)] = {m: metrics(t) for m, t in T.items()}
    return res, raw


def per_sensor(raw):
    """Across days, flat: for each known sensor, the share of strangers that
    land closer to some enrolled sensor than it lands to its own centroid."""
    t = raw[("across days", False)][BASELINE]
    strangers = np.array([-s for _, k, s, _ in t if not k])
    rows = []
    for lab in sorted({lab for lab, k, _, _ in t if k}):
        d = np.array([-s for l, k, s, _ in t if l == lab and k])
        ok = sum(c for l, k, _, c in t if l == lab and k)
        rows.append((lab, len(d), ok, np.median(d),
                     np.mean(strangers <= np.median(d))))
    return rows


# ----------------------------------------------------------- simulation
_PERMS = np.array(list(itertools.permutations(range(4))))


def _eer_dist(kn_d, kn_ok, st_d):
    th = np.unique(np.r_[kn_d, st_d, np.inf])
    tpir = np.array([np.mean((kn_d <= t) & kn_ok) for t in th])
    fpir = np.array([np.mean(st_d <= t) for t in th])
    e = np.argmin(np.abs((1 - tpir) - fpir))
    return ((1 - tpir[e]) + fpir[e]) / 2


def simulate(cars=(12, 50, 200, 1000), sigmas=(15, 100, 300, 500),
             trials=1500, seed=1, sigma_b=SIGMA_BETWEEN):
    """Open-set Monte-Carlo, CFO only. A known query is enrolled car 0
    re-measured with noise sigma_w; a stranger is a fresh car. Single wheel:
    nearest of the 4N enrolled wheels; whole car: best of the 24 wheel
    assignments. Returns {(n_cars, sigma_w): (single-wheel EER, car EER)}."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in cars:
        for sw in sigmas:
            kd1, ko1, sd1, kd4, ko4, sd4 = [], [], [], [], [], []
            for _ in range(trials):
                fleet = rng.normal(0, sigma_b, (n, 4))
                wheels = fleet.ravel()
                q_known = fleet[0] + rng.normal(0, sw, 4)
                q_new = rng.normal(0, sigma_b, 4) + rng.normal(0, sw, 4)
                for q, known in ((q_known, True), (q_new, False)):
                    d = np.abs(wheels - q[0])
                    j = d.argmin()
                    cost = (q[None, :, None] - fleet[:, None, :]) ** 2
                    dc = cost[:, np.arange(4)[None, :], _PERMS].sum(2).min(1)
                    c = dc.argmin()
                    if known:
                        kd1.append(d[j]); ko1.append(j // 4 == 0)
                        kd4.append(np.sqrt(dc[c])); ko4.append(c == 0)
                    else:
                        sd1.append(d[j]); sd4.append(np.sqrt(dc[c]))
            a = np.array
            out[(n, sw)] = (_eer_dist(a(kd1), a(ko1), a(sd1)),
                            _eer_dist(a(kd4), a(ko4), a(sd4)))
    return out


# ----------------------------------------------------------- report + plot
def print_results(res):
    for (protocol, gate), r in res.items():
        b = r[BASELINE]
        print(f"\n{protocol}, {'gated' if gate else 'flat'}: "
              f"{b['n_known']} known / {b['n_new']} strangers")
        print(f"  {'model':28s} {'EER':>6s} {'TPIR@5%':>8s} {'TPIR@10%':>9s} {'closed':>7s}")
        for m, v in r.items():
            print(f"  {m:28s} {v['eer']*100:5.1f}% {v['tpir5']*100:7.1f}% "
                  f"{v['tpir10']*100:8.1f}% {v['closed']*100:6.1f}%")


def print_per_sensor(rows):
    print("\nacross days, flat - per known sensor:")
    for lab, n, ok, d, frac in rows:
        print(f"  {lab:24s} {ok}/{n} correct, median distance {d:.4f}, "
              f"strangers closer {frac*100:3.0f}%")


def print_simulation(sim):
    sigmas = sorted({s for _, s in sim})
    print("\nopen-set EER, single wheel / whole car (simulation, CFO only):")
    print(f"  {'cars':>5s}" + "".join(f"  sigma_w={s:<4d}Hz   " for s in sigmas))
    for n in sorted({n for n, _ in sim}):
        print(f"  {n:5d}" + "".join(f"  {sim[(n, s)][0]*100:5.1f}% / {sim[(n, s)][1]*100:4.1f}% "
                                    for s in sigmas))


COLORS = {"same day": "#257de0", "across days": "#f47230",
          "single": "#666666", "car": "#00b894"}


def plot_measured(ax, res):
    """TPIR vs FPIR of the nearest centroid + threshold, all four protocols."""
    for (protocol, gate), r in res.items():
        b = r[BASELINE]
        ax.step(b["fpir"] * 100, b["tpir"] * 100, where="post",
                color=COLORS[protocol], ls="--" if gate else "-",
                label=f"{protocol}, {'gated' if gate else 'flat'}: "
                      f"{b['eer']*100:.0f}%")
    ax.set(xlabel="unknown accepted [%]", ylabel="known identified [%]",
           xlim=(0, 100), ylim=(0, 100))
    ax.legend(loc="lower right", title="open set EER", handlelength=1.6)


def plot_simulation(ax, sim, sigma=300, band=(100, 500)):
    """Open-set EER vs enrolled cars: single wheel vs whole car; line at
    sigma, shaded band between the two band sigmas."""
    cars = np.array(sorted({n for n, _ in sim}))
    for idx, key, lab, mk in ((0, "single", "single wheel", "o"),
                              (1, "car", "whole car (4 wheels)", "^")):
        mid = [sim[(n, sigma)][idx] * 100 for n in cars]
        lo = [sim[(n, band[0])][idx] * 100 for n in cars]
        hi = [sim[(n, band[1])][idx] * 100 for n in cars]
        ax.fill_between(cars, lo, hi, color=COLORS[key], alpha=0.15, lw=0)
        ax.plot(cars, mid, marker=mk, color=COLORS[key], ms=4,
                markeredgecolor="white", markeredgewidth=0.4,
                label=f"{lab}, $\\sigma_w$={sigma} Hz")
    ax.set(xscale="log", xlabel="enrolled cars", ylabel="open set EER [%]",
           ylim=(0, 100))
    ax.legend(loc="center right")


def main():
    res, raw = evaluate()
    print_results(res)
    print_per_sensor(per_sensor(raw))
    sim = simulate()
    print_simulation(sim)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    plot_measured(a1, res)
    a1.set_title("measured: nearest centroid + rejection threshold")
    a1.grid(alpha=0.3)
    plot_simulation(a2, sim)
    a2.set_title("simulated: single wheel vs whole car (band: 100-500 Hz)")
    a2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out = os.path.join(REPO, "results", "analysis", "openset.png")
    fig.savefig(out, dpi=120)
    print(f"\nplot -> {out}")


if __name__ == "__main__":
    main()
