#!/usr/bin/env python3
"""
Open-set identification: nearest centroid with a rejection threshold, plus
seven alternative scorers (Mahalanobis, likelihood ratio, OSNN, simplified
EVM). Open-set EER and TPIR at 5 % of unknown bursts accepted, across days
(LOSO) and within a session (LOBO), flat and gated, with bootstrap CIs over
sensors.

  python3 analysis_openset.py      -> results/analysis/openset.png
"""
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

BASELINE = "Nearest centroid + threshold"
ALTERNATIVES = ["OSNN (standardized)", "OSNN (Mahalanobis)", "Mahalanobis",
                "Mahalanobis SNR-aware", "Likelihood ratio",
                "Likelihood ratio SNR-aware", "EVM (simplified)"]
PROTOCOLS = [("across days", False), ("across days", True),
             ("within session", False), ("within session", True)]


# ----------------------------------------------------------- data
def load(path=FEATURES, label_col="label"):
    df = pd.read_csv(path)
    lab = df["label"].fillna("")
    if label_col != "label":
        lab = lab.where(lab != "", df[label_col].fillna(""))
    df = df[lab != ""].copy()
    y = lab[lab != ""].to_numpy(str)
    X = df[AC.FP].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    return {"X": X, "y": y,
            "sess": df["file"].str.split("/").str[0].to_numpy(str),
            "proto": np.array([AC.family(v) for v in y]),
            "grp": df["mod_est"].to_numpy(str),
            "snr": 10 ** (df["snr_db"].to_numpy(float) / 10)}


# ----------------------------------------------------------- baseline
def nc_score(D, tr, i, gate):
    """Nearest centroid on the enrolled set -> (score = -distance, sensor)."""
    if not tr.any():
        return -np.inf, None
    nc = AC.NearestCentroid().fit(D["X"][tr], D["y"][tr])
    d = nc.distances(D["X"][i][None])[0]
    if gate:
        d = np.where([AC.family(c) == D["proto"][i] for c in nc.classes], d, np.inf)
    j = int(np.argmin(d))
    return (-d[j], nc.classes[j]) if np.isfinite(d[j]) else (-np.inf, None)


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
        # pooled within-sensor variance per modulation, and the constant c of
        # an SNR noise model var = c / snr (Cramer-Rao-like scaling)
        self.var, self.c = {}, {}
        for grp in ("FSK", "ASK"):
            r2, rs, w = np.zeros(X.shape[1]), np.zeros(X.shape[1]), 0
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
        if self.var["FSK"] is None:
            for grp in ("FSK", "ASK"):
                self.var[grp], self.c[grp] = (np.full(X.shape[1], FLOOR),
                                              np.full(X.shape[1], FLOOR))
        self.cvar_hom = np.array([self.var[cg] / n for cg, n in zip(self.cg, self.n)])
        self.cvar_snr = np.array([
            np.mean([np.maximum(self.c[cg] / q, FLOOR) for q in snr[y == c]], 0) / n
            for c, cg, n in zip(self.cls, self.cg, self.n)])
        self.evm = self._fit_evm()

    def _fit_evm(self, tail=10):
        """Per sensor, a Weibull fitted to the half-distances to the closest
        bursts of other sensors (Rudd et al.'s margin distribution)."""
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
    """Acceptance score (higher = more likely known) and predicted sensor for
    every alternative model."""
    x, grp, snr = D["X"][i], D["grp"][i], D["snr"][i]
    k = np.where(f.cp == D["proto"][i])[0] if gate else np.arange(len(f.cls))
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
        logn = -0.5 * d2 - 0.5 * np.log(2 * np.pi * S).sum(1)
        mus = f.mu[k]
        H = (len(k) ** (-1 / 6) * (mus.std(0) if len(k) > 1 else np.full(len(x), 1e3))) ** 2
        Sb = S + H
        lb = (-0.5 * (((x - mus) ** 2) / Sb).sum(1) - 0.5 * np.log(2 * np.pi * Sb).sum(1))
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
            if count[y[i]] >= 2:
                tr = np.ones(len(y), bool)
                tr[i] = False
                add(tr, i, True)
            add(y != y[i], i, False)
    return T


def _rates(kn, kc, un):
    th = np.unique(np.r_[kn, un, np.inf, -np.inf])
    tpir = np.array([np.mean((kn >= h) & kc) for h in th])
    fpir = np.array([np.mean(un >= h) for h in th])
    e = np.argmin(np.abs((1 - tpir) - fpir))
    return ((1 - tpir[e]) + fpir[e]) / 2, tpir[fpir <= 0.05].max(), tpir, fpir


def metrics(trials, boot=1000, seed=2):
    """Open-set EER, TPIR@5 %, closed-set accuracy, bootstrap intervals over
    sensors, and the TPIR-vs-FPIR curve."""
    lab = np.array([t[0] for t in trials])
    known = np.array([t[1] for t in trials], bool)
    score = np.array([t[2] for t in trials], float)
    corr = np.array([t[3] for t in trials], bool)
    eer, tpir5, tpir, fpir = _rates(score[known], corr[known], score[~known])
    out = {"eer": float(eer), "tpir5": float(tpir5), "closed": float(corr[known].mean()),
           "n_known": int(known.sum()), "n_new": int((~known).sum()),
           "known_sensors": int(len(np.unique(lab[known]))), "fpir": fpir, "tpir": tpir,
           "eer_ci": [np.nan, np.nan], "tpir5_ci": [np.nan, np.nan]}
    if boot == 0:
        return out
    rng = np.random.default_rng(seed)
    ks, us = np.unique(lab[known]), np.unique(lab[~known])
    kidx = {s: np.where(known & (lab == s))[0] for s in ks}
    uidx = {s: np.where(~known & (lab == s))[0] for s in us}
    be, bt = [], []
    for _ in range(boot):
        ki = np.concatenate([kidx[s] for s in rng.choice(ks, len(ks))])
        ui = np.concatenate([uidx[s] for s in rng.choice(us, len(us))])
        e, t5, _, _ = _rates(score[ki], corr[ki], score[ui])
        be.append(e)
        bt.append(t5)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out.update(eer_ci=ci(be), tpir5_ci=ci(bt))
    return out


def evaluate(D=None, alternatives=True, boot=1000):
    """{(protocol, gate): {model: metrics}} plus the raw trials."""
    D = load() if D is None else D
    res, raw = {}, {}
    for protocol, gate in PROTOCOLS:
        T = run(D, protocol, gate, alternatives)
        raw[(protocol, gate)] = T
        res[(protocol, gate)] = {m: metrics(t, boot=boot if m == BASELINE else 0)
                                 for m, t in T.items()}
    return res, raw


def per_sensor(raw):
    """Across days, flat: per known sensor, the share of unknown bursts closer to an
    enrolled sensor than its own bursts are to its centroid.
    """
    t = raw[("across days", False)][BASELINE]
    strangers = np.array([-s for _, k, s, _ in t if not k])
    rows = []
    for lab in sorted({lab for lab, k, _, _ in t if k}):
        d = np.array([-s for l, k, s, _ in t if l == lab and k])
        ok = sum(c for l, k, _, c in t if l == lab and k)
        rows.append((lab, len(d), ok, float(np.median(d)),
                     float(np.mean(strangers <= np.median(d)))))
    return rows


# ----------------------------------------------------------- simulation
from analysis_collision import simulate, print_simulation, plot_simulation  # noqa: E402,F401


# ----------------------------------------------------------- report + plot
def print_results(res):
    for (protocol, gate), r in res.items():
        b = r[BASELINE]
        print(f"\n{protocol}, {'gated' if gate else 'flat'}: {b['n_known']} known bursts "
              f"({b['known_sensors']} sensors) / {b['n_new']} unknown")
        print(f"  {'model':28s} {'EER':>6s} {'TPIR@5%':>8s} {'closed':>7s}")
        for m, v in r.items():
            ci = (f"  EER CI {v['eer_ci'][0] * 100:4.1f}-{v['eer_ci'][1] * 100:4.1f}%, "
                  f"TPIR CI {v['tpir5_ci'][0] * 100:4.1f}-{v['tpir5_ci'][1] * 100:5.1f}%"
                  if m == BASELINE else "")
            print(f"  {m:28s} {v['eer'] * 100:5.1f}% {v['tpir5'] * 100:7.1f}% "
                  f"{v['closed'] * 100:6.1f}%{ci}")


def print_per_sensor(rows):
    print("\nacross days, flat - per known sensor:")
    for lab, n, ok, d, frac in rows:
        print(f"  {lab:24s} {ok}/{n} correct, median distance {d:.4f}, "
              f"unknown bursts closer {frac * 100:3.0f}%")


COLORS = {"within session": "#257de0", "across days": "#f47230"}


def plot_measured(ax, res):
    """TPIR vs FPIR of the nearest centroid + threshold, all four protocols."""
    for (protocol, gate), r in res.items():
        b = r[BASELINE]
        ax.step(b["fpir"] * 100, b["tpir"] * 100, where="post",
                color=COLORS[protocol], ls="--" if gate else "-",
                label=f"{protocol}, {'gated' if gate else 'flat'} (EER {b['eer'] * 100:.1f}%)")
    ax.set(xlabel="unknown accepted [%]", ylabel="known identified [%]",
           xlim=(0, 100), ylim=(0, 100))
    ax.legend(loc="lower right", handlelength=1.6)


def main():
    D = load()
    res, raw = evaluate(D)
    print_results(res)
    print_per_sensor(per_sensor(raw))
    print("\nsensitivity (live-only labels accepted):")
    r2, _ = evaluate(load(label_col="label_live"), alternatives=False, boot=300)
    for k, r in r2.items():
        b = r[BASELINE]
        print(f"  {k[0]:14s} {'gated' if k[1] else 'flat ':5s} EER {b['eer'] * 100:5.1f}%  "
              f"TPIR@5% {b['tpir5'] * 100:5.1f}%  ({b['n_known']} known / {b['n_new']} new)")
    sim = simulate()
    print_simulation(sim)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    plot_measured(a1, res)
    a1.set_title("measured: nearest centroid + rejection threshold")
    a1.grid(alpha=0.3)
    plot_simulation(a2, sim, "open")
    a2.set_title("simulated: wheels heard per passage")
    a2.legend(loc="lower right", fontsize=7)
    a2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out = os.path.join(REPO, "results", "analysis", "openset.png")
    fig.savefig(out, dpi=120)
    print(f"\nplot -> {out}")


if __name__ == "__main__":
    main()
