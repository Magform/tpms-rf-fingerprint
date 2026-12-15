#!/usr/bin/env python3
"""
Monte Carlo of CFO collisions.

N enrolled cars of 4 wheels with CFO ~ N(0, sigma_b), with sigma_b from the
data. A known car is heard again with noise sigma_w, and k = 1, 2 or 4 of its
wheels are matched to every enrolled car with the best assignment. The closed
set misidentification and the open set EER come from the same draws.

  python3 analysis_collision.py      -> results/analysis/collision.png
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.path.join(REPO, "results", "analysis", "all", "features.csv")

SIM_CARS = (12, 30, 50, 100, 200, 300, 1000, 3000, 10000)
SIM_SIGMAS = (20, 200)
SIM_WHEELS = (1, 2, 4)
_ASSIGN = {k: np.array(list(itertools.permutations(range(4), k))) for k in SIM_WHEELS}


def sensor_means(path=FEATURES):
    """Mean CFO of every sensor with replay-verified bursts."""
    df = pd.read_csv(path)
    df = df[df["label"].notna() & (df["label"] != "")]
    return df.groupby("label")["cfo_hz"].mean().to_numpy()


SENSOR_CFO = sensor_means() if os.path.exists(FEATURES) else np.array([0.0, 1.0])
SIGMA_BETWEEN = float(np.std(SENSOR_CFO, ddof=1))


def nn_gaps(c):
    c = np.sort(c)
    g = np.diff(c)
    return np.minimum(np.r_[np.inf, g], np.r_[g, np.inf])


def nn_gap_check(sigma_b=SIGMA_BETWEEN, n=None, draws=20000, seed=3):
    """Median CFO gap between a sensor and its nearest neighbour, observed and for
    N(0, sigma_b) draws of as many sensors (median and 90 % range of the draws)."""
    n = n or len(SENSOR_CFO)
    rng = np.random.default_rng(seed)
    med = [np.median(nn_gaps(rng.normal(0, sigma_b, n))) for _ in range(draws)]
    return (float(np.median(nn_gaps(SENSOR_CFO))), float(np.median(med)),
            float(np.percentile(med, 5)), float(np.percentile(med, 95)))


def _population(rng, shape, population, sigma_b):
    if population == "gauss":
        return rng.normal(0, sigma_b, shape)
    bw = 1.06 * np.std(SENSOR_CFO) * len(SENSOR_CFO) ** -0.2      # Silverman
    return rng.choice(SENSOR_CFO, shape) + rng.normal(0, bw, shape)


def _best(q, fleet, k):
    """Best-match distance of k query wheels to every enrolled car (N,)."""
    cost = (q[None, :k, None] - fleet[:, None, :]) ** 2           # (N, k, 4)
    a = _ASSIGN[k]
    return np.sqrt(cost[:, np.arange(k)[None, :], a].sum(2).min(1))


def eer_dist(kn_d, kn_ok, st_d):
    """Open set EER from the best-match distances. A known query is accepted if
    it is under the threshold and matched to the right car, an unknown query if
    it is under the threshold."""
    th = np.unique(np.r_[kn_d, st_d, np.inf])
    tpir = np.array([np.mean((kn_d <= t) & kn_ok) for t in th])
    fpir = np.array([np.mean(st_d <= t) for t in th])
    e = np.argmin(np.abs((1 - tpir) - fpir))
    return float(((1 - tpir[e]) + fpir[e]) / 2)


def simulate(cars=SIM_CARS, sigmas=SIM_SIGMAS, wheels=SIM_WHEELS, trials=4000,
             seed=1, sigma_b=SIGMA_BETWEEN, population="gauss"):
    """{(n_cars, sigma_w, k): {"closed": misidentification, "open": open set EER}}"""
    rng = np.random.default_rng(seed)
    out = {}
    for n in cars:
        for sw in sigmas:
            kd = {k: [] for k in wheels}
            ko = {k: [] for k in wheels}
            ud = {k: [] for k in wheels}
            for _ in range(trials):
                fleet = _population(rng, (n, 4), population, sigma_b)
                q_known = fleet[0] + rng.normal(0, sw, 4)
                q_new = _population(rng, 4, population, sigma_b) + rng.normal(0, sw, 4)
                for k in wheels:
                    d = _best(q_known, fleet, k)
                    j = int(np.argmin(d))
                    kd[k].append(d[j])
                    ko[k].append(j == 0)
                    ud[k].append(_best(q_new, fleet, k).min())
            for k in wheels:
                out[(n, sw, k)] = {
                    "closed": 1 - float(np.mean(ko[k])),
                    "open": eer_dist(np.array(kd[k]), np.array(ko[k]), np.array(ud[k]))}
    return out


def print_simulation(sim):
    keys = sorted(sim)
    for sw in sorted({s for _, s, _ in keys}):
        ks = sorted({k for _, s, k in keys if s == sw})
        print(f"\nsimulation, CFO only, sigma_w = {sw} Hz, sigma_b = {SIGMA_BETWEEN:.0f} Hz "
              "(rates in %): closed-set misidentification | open-set EER")
        print(f"  {'cars':>6s}" + "".join(f"  closed k={k}" for k in ks)
              + "".join(f"    open k={k}" for k in ks))
        for n in sorted({n for n, s, _ in keys if s == sw}):
            print(f"  {n:6d}" + "".join(f"  {sim[(n, sw, k)]['closed'] * 100:10.2f}" for k in ks)
                  + "".join(f"  {sim[(n, sw, k)]['open'] * 100:10.2f}" for k in ks))


WHEEL_COLORS = {1: "#666666", 2: "#257de0", 4: "#00b894"}


def plot_simulation(ax, sim, kind):
    """Rates of kind "closed" or "open" against the number of cars, one colour
    per number of wheels, solid for the smallest sigma_w and dashed for the largest."""
    cars = np.array(sorted({n for n, _, _ in sim}))
    sigmas = sorted({s for _, s, _ in sim})
    for k in sorted({k for _, _, k in sim}):
        for i, s in enumerate(sigmas):
            ax.plot(cars, [sim[(n, s, k)][kind] * 100 for n in cars],
                    marker="o" if k == 1 else ("s" if k == 2 else "^"),
                    ls="-" if i == 0 else "--", color=WHEEL_COLORS.get(k, "k"), ms=3.5,
                    markeredgecolor="white", markeredgewidth=0.4,
                    label=f"{k} wheel{'s' if k > 1 else ''}, $\\sigma_w$={s} Hz")
    ax.set(xscale="log", xlabel="enrolled cars", ylim=(-2, 102),
           ylabel="misidentification [%]" if kind == "closed" else "open set EER [%]")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "analysis", "collision.png"))
    a = ap.parse_args()

    obs, med, lo, hi = nn_gap_check()
    print(f"{len(SENSOR_CFO)} sensors, CFO spread sigma_b = {SIGMA_BETWEEN:.0f} Hz")
    print(f"median nearest-neighbour gap: observed {obs:.0f} Hz; N(0, sigma_b) predicts "
          f"{med:.0f} Hz (90 % of draws {lo:.0f}-{hi:.0f})")
    sim = simulate()
    print_simulation(sim)
    kde = simulate(cars=(50, 100, 1000), sigmas=(200,), wheels=(1, 4), trials=2000,
                   population="kde")
    print("\nrobustness, population drawn from a KDE of the measured CFOs:")
    print_simulation(kde)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    plot_simulation(a1, sim, "closed")
    a1.set_title("closed set")
    plot_simulation(a2, sim, "open")
    a2.set_title("open set")
    for ax in (a1, a2):
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle(f"CFO only, sigma_b = {SIGMA_BETWEEN:.0f} Hz", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print(f"\nplot -> {a.out}")


if __name__ == "__main__":
    main()
