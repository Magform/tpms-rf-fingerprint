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

Two questions:
  (A) single wheel: enrol N sensors by CFO, come back later, identify each.
      P(mis-ID) = chance the nearest other sensor is closer than the true one.
  (B) whole car: a car is its 4 wheels' CFOs together. A car is mis-identified
      only if its 4-wheel pattern is closer to some OTHER car.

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
CONF = 2.576                    # decision radius = CONF * sigma_within (99% TPR, 1-D)
RNG = np.random.default_rng(0)


def id_error_single(n, sigma_w, trials=4000, sigma_b=SIGMA_BETWEEN):
    """P(nearest enrolled sensor to a re-measurement is NOT the true one)."""
    errs = 0
    tau = CONF * sigma_w
    for _ in range(trials):
        truth = RNG.normal(0, sigma_b, n)
        q = truth[0] + RNG.normal(0, sigma_w)      # re-measure sensor 0
        d = np.abs(truth - q)
        if d.argmin() != 0 or d.min() > tau:
            errs += 1
    return errs / trials


import itertools

_PERMS = np.array(list(itertools.permutations(range(4))))   # 24 x 4


def id_error_car(n_cars, sigma_w, wheels=4, trials=3000, sigma_b=SIGMA_BETWEEN):
    """P(a car's 4-wheel CFO pattern is closer to another car than to itself).

    The whole car is one fingerprint: the SET of its 4 wheel CFOs. A query
    car (4 re-measured wheels) is matched to the enrolled car of smallest
    set distance (best wheel-to-wheel assignment, min over the 24 orderings).
    Mis-ID if that is not the true car. This uses all 4 wheels jointly, which
    is the point of a car-level fingerprint."""
    errs = 0
    for _ in range(trials):
        cars = RNG.normal(0, sigma_b, (n_cars, wheels))
        q = cars[0] + RNG.normal(0, sigma_w, wheels)
        # cost[c, i, j] = |q_i - wheel_j of car c|
        cost = np.abs(q[None, :, None] - cars[:, None, :])        # (N,4,4)
        # best assignment per car = min over 24 permutations
        perm_cost = cost[:, np.arange(4)[None, :], _PERMS].sum(2)  # (N,24)
        set_dist = perm_cost.min(1)                               # (N,)
        if set_dist.argmin() != 0:
            errs += 1
    return errs / trials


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

    Ns = np.array([10, 30, 100, 300, 1000, 3000, 10000])
    # Hz, from measured two-day repeats (see module docstring):
    sigmas = [15, 100, 300, 500]
    labels = {15: "15 Hz - clean FSK, measured across-day (Ford:S010)",
              100: "100 Hz", 300: "300 Hz - lower-SNR FSK (measured)",
              500: "500 Hz - ASK/low-SNR (measured)"}
    HARD = 500                                      # worst measured regime
    CLEAN = 15                                      # best measured regime

    print("Single-wheel CFO: P(mis-identify) vs population")
    print(f"{'N':>7s}" + "".join(f"  sw={s}Hz" for s in sigmas))
    single = {}
    for s in sigmas:
        single[s] = [id_error_single(n, s) for n in Ns]
    for i, n in enumerate(Ns):
        print(f"{n:>7d}" + "".join(f"  {single[s][i]*100:6.1f}%" for s in sigmas))

    print(f"\nWhole-car (4 wheels), sigma_within = {HARD} Hz "
          "(measured ASK/low-SNR, the hard case):")
    print(f"{'cars':>7s}  single-wheel  4-wheel-car")
    car = [id_error_car(n, HARD) for n in Ns]
    singles_hard = single[HARD]
    for i, n in enumerate(Ns):
        print(f"{n:>7d}  {singles_hard[i]*100:10.1f}%  {car[i]*100:9.2f}%")

    print(f"\nAdding one independent axis (single wheel, sigma_within={HARD} Hz):")
    for r in (0, 10, 50):
        row = [id_error_two_axis(n, HARD, r) for n in Ns]
        tag = "CFO only" if r == 0 else f"+axis ratio {r}"
        print(f"  {tag:16s} " + " ".join(f"{v*100:5.1f}%" for v in row))

    # ---- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    for s in sigmas:
        a1.plot(Ns, np.array(single[s]) * 100, "o-", label=labels[s])
    a1.set(xscale="log", xlabel="number of sensors", ylabel="mis-ID rate [%]",
           title="single-wheel CFO: identification vs population")
    a1.grid(alpha=0.3, which="both")
    a1.legend(fontsize=7.5, title="re-measurement spread (measured)")

    a2.plot(Ns, np.array(singles_hard) * 100, "o-", color="C3",
            label="single wheel, CFO only")
    a2.plot(Ns, np.array(car) * 100, "s-", color="C0",
            label="whole car (4 wheels, set match)")
    for r, c in ((10, "C2"), (50, "C1")):
        a2.plot(Ns, np.array([id_error_two_axis(n, HARD, r) for n in Ns]) * 100,
                "^--", color=c, label=f"single + indep. axis (ratio {r})")
    a2.set(xscale="log", xlabel="number of sensors / cars",
           ylabel="mis-ID rate [%]",
           title=f"whole-car & extra axis (hard case, within {HARD} Hz)")
    a2.grid(alpha=0.3, which="both")
    a2.legend(fontsize=8)
    fig.suptitle("Collision scaling - CFO stats measured on captured sensors "
                 f"(between {SIGMA_BETWEEN:.0f} Hz, within 15 Hz clean FSK to "
                 f"{HARD} Hz ASK/low-SNR, across-day)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print(f"\nplot -> {a.out}")


if __name__ == "__main__":
    main()
