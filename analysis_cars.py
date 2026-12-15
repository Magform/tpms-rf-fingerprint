#!/usr/bin/env python3
"""
What one receiver next to a road sees of the cars. Counts the wheels heard per
passage, finds candidate pairs of wheels of one car (same family, heard within
5 s) and their CFO gaps, and relates the CFO to the reported temperature.

  python3 analysis_cars.py      -> results/analysis/cars.json
"""
import glob
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

import rf_dna

REPO = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(REPO, "results", "tpms_data")
FEATURES = os.path.join(REPO, "results", "analysis", "all", "features.csv")
OUT = os.path.join(REPO, "results", "analysis", "cars.json")


def packages():
    """One live decode per package, chosen with rf_dna.pick_record."""
    rows = []
    for seg in glob.glob(os.path.join(DATA, "session_*", "seg_*")):
        sess = seg.split(os.sep)[-2]
        for pkg in rf_dna._packages(seg):
            r = rf_dna.pick_record(pkg["recs"])
            if r:
                rows.append({"session": sess, "t": float(r["time"]),
                             "family": r.get("model", "?"),
                             "sensor": f"{r.get('model', '?')}:{r['id']}",
                             "moving": r.get("moving")})
    return (pd.DataFrame(rows).sort_values(["session", "family", "t"])
              .reset_index(drop=True))


def passages(pk, gap):
    sizes = []
    for _, g in pk.groupby(["session", "family"]):
        pid = (g["t"].diff() > gap).cumsum()
        sizes += [int(s) for s in g.groupby(pid)["sensor"].nunique()]
    return sizes


def same_car_pairs(pk, window=5.0):
    pairs = {}
    for _, g in pk.groupby(["session", "family"]):
        t, s = g["t"].to_numpy(), g["sensor"].to_numpy()
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                if t[j] - t[i] > window:
                    break
                if s[i] != s[j]:
                    a, b = sorted((s[i], s[j]))
                    pairs[(a, b)] = min(pairs.get((a, b), np.inf), t[j] - t[i])
    return pairs


def main():
    pk = packages()
    out = {"frames": int(len(pk))}
    print(f"{len(pk)} decoded packages (one trustworthy record each)")
    for gap in (5, 15, 30):
        c = Counter(passages(pk, gap))
        out[f"passages_{gap}s"] = {str(k): v for k, v in sorted(c.items())}
        print(f"passages (frames <= {gap:2d} s apart): {sum(c.values())}; "
              f"distinct wheels per passage: {dict(sorted(c.items()))}")

    mv = pk["moving"].dropna()
    out["moving"] = {"frames_with_flag": int(len(mv)), "moving": int((mv == 1).sum())}
    print(f"'moving' flag: {int((mv == 1).sum())} of {len(mv)} frames that carry it")

    df = pd.read_csv(FEATURES)
    df = df[df["label"].notna() & (df["label"] != "")]
    m = df.groupby("label")["cfo_hz"].mean()
    fam = {s: s.split(":")[0] for s in m.index}
    car = same_car_pairs(pk)
    car = {p: dt for p, dt in car.items() if p[0] in m.index and p[1] in m.index}
    d_car = np.array([abs(m[a] - m[b]) for a, b in car])
    d_other = np.array([abs(m[a] - m[b]) for a in m.index for b in m.index
                        if a < b and fam[a] == fam[b] and (a, b) not in car])
    p = mannwhitneyu(d_car, d_other, alternative="less").pvalue
    out["same_car"] = {"pairs": len(car), "median_gap_car": float(np.median(d_car)),
                       "median_gap_other": float(np.median(d_other)), "p_value": float(p),
                       "closest": sorted([[a, b, round(float(abs(m[a] - m[b])), 1),
                                           round(float(dt), 1)] for (a, b), dt in car.items()],
                                         key=lambda r: r[2])[:3]}
    print(f"\ncandidate same-car pairs (same family, <= 5 s): {len(car)}; median CFO gap "
          f"{np.median(d_car):.0f} Hz vs {np.median(d_other):.0f} Hz for the other "
          f"same-family pairs (one-sided Mann-Whitney p = {p:.2f})")
    for a, b, g, dt in out["same_car"]["closest"]:
        print(f"    {a} / {b}: {g} Hz apart, heard {dt} s apart")

    temp = []
    for s, g in df.groupby("label"):
        g = g.dropna(subset=["sensor_temp_c"])
        if g["sensor_temp_c"].nunique() >= 2:
            k = np.polyfit(g["sensor_temp_c"], g["cfo_hz"], 1)[0]
            temp.append({"sensor": s, "n": int(len(g)),
                         "temps": sorted(g["sensor_temp_c"].unique().tolist()),
                         "hz_per_degc": float(k)})
    out["temperature"] = temp
    print("\nCFO vs reported sensor temperature:")
    for t in temp:
        print(f"    {t['sensor']:22s} n={t['n']} temps {t['temps']} -> {t['hz_per_degc']:+.0f} Hz/degC")
    odd = df[df["sensor_temp_c"] < -20]["label"].unique().tolist()
    out["implausible_temperature_sensors"] = odd
    print(f"sensors reporting below -20 degC (not plausible in November in Padova): {odd}")

    json.dump(out, open(OUT, "w"), indent=1)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
