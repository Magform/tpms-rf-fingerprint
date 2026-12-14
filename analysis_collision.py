#!/usr/bin/env python3
"""
Task 2 - how identification breaks down as the number of sensors grows, and
how much a 4-wheel (whole-car) fingerprint helps.

Model (driven by the carrier-offset statistics measured so far):
  * between-sensor spread  sigma_between ~ 7300 Hz  (std of per-sensor CFO)
  * re-measurement spread   sigma_within           (CFO of the SAME sensor seen
      again). Now MEASURED on sensors heard on two different days:
        - clean FSK, good SNR (Ford:S010): ~15 Hz across-day  <-- the real
          across-day drift of the hardware is this small
        - lower-SNR FSK (Ford:S001):       ~300-500 Hz (measurement noise)
        - ASK/OOK (Schrader:S037):           ~500-700 Hz (hard to measure)
      So across-day DRIFT is tiny; the spread is dominated by CFO measurement
      precision, which collapses at low SNR and for ASK. Both regimes shown.

One Monte-Carlo (simulate) answers both the closed and the open set, with the
same draws, the same distance and the same population (N enrolled cars of 4
wheels), for sigma_within = 15 Hz and 500 Hz:
  single wheel: one wheel of the query against all 4N enrolled wheels.
  whole car:    the 4 wheels of the query against each enrolled car, best of
                the 24 wheel assignments (Euclidean distance).
  closed set:   P(mis-ID), the nearest match is not the right car.
  open set:     EER of a threshold on the best-match distance, a new car must
                be rejected (analysis_openset.py reuses this simulation).

Also plotted: the effect of adding ONE independent axis (e.g. symbol-rate
error, which measured corr ~ 0 with CFO) with a given separation ratio.

Everything here is a model built on a handful of same-session bursts; it shows
the SHAPE of the scaling and where single-wheel CFO fails, not a guaranteed
real-world number. Across-day sigma_within from real repeat passes would pin
the curve - that is what the multi-day captures are for.

  python3 analysis_collision.py
"""
import argparse
import os

import numpy as np

SIGMA_BETWEEN = 7300.0          # measured: std of per-sensor mean CFO (Hz)
RNG = np.random.default_rng(0)


import itertools

_PERMS = np.array(list(itertools.permutations(range(4))))   # 24 x 4

# shared by the closed set and the open set simulation (and the report figures)
SIM_CARS = (12, 30, 50, 100, 200, 300, 1000, 3000, 10000)
SIM_SIGMAS = (15, 500)    # measured re-measurement noise: clean FSK / ASK or low SNR
SIM_METRICS = ("closed_single", "closed_car", "open_single", "open_car")


def eer_dist(kn_d, kn_ok, st_d):
    """Open set EER from best-match distances: a known query counts as
    accepted only if it is under the threshold AND matched to the right car,
    an unknown query counts as accepted if it is under the threshold."""
    th = np.unique(np.r_[kn_d, st_d, np.inf])
    tpir = np.array([np.mean((kn_d <= t) & kn_ok) for t in th])
    fpir = np.array([np.mean(st_d <= t) for t in th])
    e = np.argmin(np.abs((1 - tpir) - fpir))
    return ((1 - tpir[e]) + fpir[e]) / 2


def _match(q, fleet):
    """Single wheel: nearest of the 4N enrolled wheels to q[0].
    Whole car: Euclidean distance between the 4 wheels of q and each enrolled
    car under the best of the 24 wheel assignments.
    Returns (wheel distance, wheel car index, car distance, car index)."""
    d = np.abs(fleet.ravel() - q[0])
    j = d.argmin()
    cost = (q[None, :, None] - fleet[:, None, :]) ** 2            # (N,4,4)
    dc = cost[:, np.arange(4)[None, :], _PERMS].sum(2).min(1)      # (N,)
    c = dc.argmin()
    return d[j], j // 4, np.sqrt(dc[c]), c


def simulate(cars=SIM_CARS, sigmas=SIM_SIGMAS, trials=4000, seed=1,
             sigma_b=SIGMA_BETWEEN):
    """CFO only Monte Carlo, the same draws for the closed and the open set.

    Each trial enrolls N cars of 4 wheels with CFO ~ N(0, sigma_b). The known
    query is car 0 measured again with noise sigma_w on every wheel, the
    unknown query is a new car measured with the same noise.
      closed set: misidentification rate of the known query
      open set:   EER of a threshold on the best-match distance (known
                  queries must also be matched to the right car)
    Single wheel uses the first wheel of the query against all 4N enrolled
    wheels, whole car uses all 4 wheels against each enrolled car.
    Returns {(n_cars, sigma_w): {metric: value}} with SIM_METRICS as keys."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in cars:
        for sw in sigmas:
            kd1, ko1, sd1, kd4, ko4, sd4 = ([] for _ in range(6))
            for _ in range(trials):
                fleet = rng.normal(0, sigma_b, (n, 4))
                q_known = fleet[0] + rng.normal(0, sw, 4)
                q_new = rng.normal(0, sigma_b, 4) + rng.normal(0, sw, 4)
                d1, c1, d4, c4 = _match(q_known, fleet)
                kd1.append(d1); ko1.append(c1 == 0)
                kd4.append(d4); ko4.append(c4 == 0)
                d1, _, d4, _ = _match(q_new, fleet)
                sd1.append(d1); sd4.append(d4)
            a = np.array
            out[(n, sw)] = {
                "closed_single": 1 - np.mean(ko1),
                "closed_car": 1 - np.mean(ko4),
                "open_single": eer_dist(a(kd1), a(ko1), a(sd1)),
                "open_car": eer_dist(a(kd4), a(ko4), a(sd4)),
            }
    return out


def print_simulation(sim):
    sigmas = sorted({s for _, s in sim})
    head = "".join(f"  {m:>13s}" for m in SIM_METRICS)
    for s in sigmas:
        print(f"\nsimulation, CFO only, sigma_w = {s} Hz (rates in %)")
        print(f"  {'cars':>6s}" + head)
        for n in sorted({n for n, _ in sim}):
            print(f"  {n:6d}" + "".join(f"  {sim[(n, s)][m]*100:13.2f}"
                                        for m in SIM_METRICS))


def plot_simulation(ax, sim, kind, colors=("#666666", "#00b894")):
    """kind = "closed" or "open": single wheel and whole car, one line per
    simulated sigma_w (solid for the smallest, dashed for the others)."""
    cars = np.array(sorted({n for n, _ in sim}))
    sigmas = sorted({s for _, s in sim})
    for (key, lab, mk), col in zip(((f"{kind}_single", "single wheel", "o"),
                                    (f"{kind}_car", "whole car", "^")), colors):
        for i, s in enumerate(sigmas):
            ax.plot(cars, [sim[(n, s)][key] * 100 for n in cars],
                    marker=mk, ls="-" if i == 0 else "--", color=col, ms=4,
                    markeredgecolor="white", markeredgewidth=0.4,
                    label=f"{lab}, $\\sigma_w$={s} Hz")
    ax.set(xscale="log", xlabel="enrolled cars", ylim=(-2, 102),
           ylabel="misidentification [%]" if kind == "closed"
           else "open set EER [%]")


def id_error_two_axis(n, sigma_w, ratio2, trials=4000, sigma_b=SIGMA_BETWEEN):
    """Single wheel, CFO plus one independent axis whose between/within ratio
    is `ratio2` (standardised); distance is Euclidean in the two axes."""
    errs = 0
    sb2, sw2 = ratio2, 1.0                          # standardised second axis
    for _ in range(trials):
        truth = np.c_[RNG.normal(0, sigma_b, n) / sigma_w,
                      RNG.normal(0, sb2, n)]
        q = truth[0] + np.r_[RNG.normal(0, 1.0), RNG.normal(0, sw2)]
        d = np.linalg.norm(truth - q, axis=1)
        if d.argmin() != 0:
            errs += 1
    return errs / trials


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "results", "analysis", "collision.png"))
    a = ap.parse_args()

    sim = simulate()
    print_simulation(sim)

    Ns = np.array(SIM_CARS)
    HARD = max(SIM_SIGMAS)
    print(f"\nAdding one independent axis (single sensor among N, sigma_within={HARD} Hz):")
    extra = {}
    for r in (0, 10, 50):
        extra[r] = [id_error_two_axis(n, HARD, r) for n in Ns]
        tag = "CFO only" if r == 0 else f"+axis ratio {r}"
        print(f"  {tag:16s} " + " ".join(f"{v*100:5.1f}%" for v in extra[r]))

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5.5))
    plot_simulation(a1, sim, "closed")
    a1.set_title("closed set: single wheel vs whole car")
    plot_simulation(a2, sim, "open")
    a2.set_title("open set: single wheel vs whole car")
    for r, c in ((0, "C3"), (10, "C2"), (50, "C1")):
        a3.plot(Ns, np.array(extra[r]) * 100, "^--", color=c,
                label="CFO only" if r == 0 else f"CFO + indep. axis (ratio {r})")
    a3.set(xscale="log", xlabel="number of sensors", ylabel="misidentification [%]",
           title=f"single sensor, extra axis (within {HARD} Hz)")
    for ax in (a1, a2, a3):
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Collision scaling - CFO stats measured on captured sensors "
                 f"(between {SIGMA_BETWEEN:.0f} Hz, within "
                 + " / ".join(f"{s} Hz" for s in SIM_SIGMAS) + ")", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print(f"\nplot -> {a.out}")


if __name__ == "__main__":
    main()
