#!/usr/bin/env python3
"""
Figures (and the numbers quoted in the report) for the course report.

Reads results/analysis/all/features.csv (made by run_analysis.py) and reuses
analysis_classify.py / analysis_collision.py / analysis_openset.py, so the
report shows exactly what the repository computes.

  python3 report/Paper_default/figures/make_figures.py
-> report/Paper_default/figures/{fingerprint.pdf, collision.pdf, openset.pdf}
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
import analysis_classify as AC   # noqa: E402
import analysis_collision as CO  # noqa: E402
import analysis_openset as AO    # noqa: E402

import matplotlib                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEAT = os.path.join(REPO, "results", "analysis", "all", "features.csv")

# validated categorical slots (light mode, all-pairs safe for <= 3 series)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.title_fontsize": 6.5, "pdf.fonttype": 42, "lines.linewidth": 1.4,
})


def load():
    df = pd.read_csv(FEAT)
    df = df[df["label"].notna() & (df["label"] != "")].copy()
    df["session"] = df["file"].str.split("/").str[0]
    return df


def per_sensor(df):
    return (df.groupby("label")
              .agg(n=("cfo_hz", "size"), mod=("mod_est", "first"),
                   cfo=("cfo_hz", "mean"), cfo_sd=("cfo_hz", "std"),
                   dev=("deviation_hz", "mean"), sess=("session", "nunique")))


def nn_spacing(st):
    """Distance from each sensor's mean CFO to the closest other sensor."""
    c = np.sort(st["cfo"].to_numpy())
    gaps = np.diff(c)
    nn = np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
    return nn


def fig_fingerprint(df, st):
    fig, (a1, a2, a3) = plt.subplots(
        1, 3, figsize=(7.16, 2.2), gridspec_kw={"width_ratios": [1.15, 1, 1]})

    # (a) fingerprint space
    for mod, col, mk, lab in (("FSK", BLUE, "o", "FSK bursts"),
                              ("ASK", ORANGE, "s", "ASK/OOK bursts")):
        d = df[df["mod_est"] == mod]
        a1.scatter(d["cfo_hz"] / 1e3, d["deviation_hz"] / 1e3, s=14, marker=mk,
                   color=col, edgecolor="white", linewidth=0.4, label=lab,
                   zorder=3)
    a1.set(xlabel="carrier frequency offset [kHz]",
           ylabel="FSK deviation [kHz]", ylim=(-3, 45))
    a1.set_title("(a) fingerprint space, 125 bursts", loc="left")
    a1.legend(loc="center right", handletextpad=0.2)

    # (b) within-sensor CFO spread vs spacing between sensors
    rep = st[st["n"] >= 2].sort_values("cfo_sd")
    y = np.arange(len(rep))
    for mod, col, mk, lab in (("FSK", BLUE, "o", "FSK"),
                              ("ASK", ORANGE, "s", "ASK/OOK")):
        m = (rep["mod"] == mod).to_numpy()
        a2.scatter(rep["cfo_sd"].to_numpy()[m], y[m], s=14, marker=mk,
                   color=col, edgecolor="white", linewidth=0.4, label=lab,
                   zorder=3)
    nn = nn_spacing(st)
    for x, yt, txt in (
            (np.median(nn), 9, f"median gap\nto nearest\nsensor\n"
                               f"{np.median(nn):.0f} Hz"),
            (st["cfo"].std(), 0, f"spread across\nsensors {st['cfo'].std()/1e3:.1f} kHz")):
        a2.axvline(x, color=INK2, lw=0.9, ls="--", zorder=2)
        right = x < 1e3
        a2.text(x * (1.15 if right else 0.87), yt, txt,
                ha="left" if right else "right", va="bottom", fontsize=6,
                color=INK2)
    a2.set_xscale("log")
    a2.set(xlim=(3, 3e4), yticks=[], xlabel="CFO std within a sensor [Hz]")
    a2.set_title(f"(b) repeatability, {len(rep)} sensors", loc="left")
    a2.legend(loc="upper left", handletextpad=0.2)
    a2.grid(axis="y", visible=False)

    # (c) verification ROC
    X, yl, sess = AC.load(FEAT, ["cfo_hz", "deviation_hz"])
    Xz = AC.standardize(X)
    res = {}
    for kind, col, ls, name in (("same", BLUE, "-", "same session"),
                                ("cross", ORANGE, "--", "across days")):
        d, s = AC.make_pairs(Xz, yl, sess, kind)
        r = AC.pair_eer(d, s)
        res[kind] = (r, int(s.sum()), int((~s).sum()))
        a3.plot(r["far"] * 100, r["tpr"] * 100, ls, color=col,
                label=f"{name} (EER {r['eer']*100:.1f}%)")
    a3.set(xlim=(0, 15), ylim=(0, 101), xlabel="false accept rate [%]",
           ylabel="true accept rate [%]")
    a3.set_title("(c) verification ROC", loc="left")
    a3.legend(loc="lower right")

    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(HERE, "fingerprint.pdf"))
    plt.close(fig)
    return res, nn


def fig_collision():
    Ns = np.array([10, 30, 100, 300, 1000, 3000, 10000])
    curves = [
        ("single wheel, $\\sigma_w$=15 Hz", BLUE, "o-",
         [CO.id_error_single(n, 15) for n in Ns]),
        ("single wheel, $\\sigma_w$=500 Hz", ORANGE, "s--",
         [CO.id_error_single(n, 500) for n in Ns]),
        ("whole car (4 wheels), $\\sigma_w$=500 Hz", AQUA, "^-",
         [CO.id_error_car(n, 500) for n in Ns]),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.15))
    for lab, col, st, v in curves:
        ax.plot(Ns, np.array(v) * 100, st, color=col, label=lab, ms=4,
                markeredgecolor="white", markeredgewidth=0.4)
    ax.set(xscale="log", xlabel="enrolled population (sensors or cars)",
           ylabel="misidentification [%]", ylim=(-2, 102))
    ax.grid(which="minor", color=GRID, linewidth=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.36), ncol=2,
              columnspacing=1.0, handlelength=2.2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "collision.pdf"), bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    return Ns, curves


def fig_openset():
    """(a) measured open-set curves of the nearest centroid + threshold;
    (b) simulated open-set EER, single wheel vs whole car."""
    res, raw = AO.evaluate(AO.load(FEAT), alternatives=False)
    sim = AO.simulate()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.1))
    AO.plot_measured(a1, res)
    a1.set_title("(a) measured: nearest centroid + rejection threshold",
                 loc="left")
    AO.plot_simulation(a2, sim)
    a2.set_title("(b) simulated: single wheel vs whole car", loc="left")
    a2.grid(which="minor", color=GRID, linewidth=0.3)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(HERE, "openset.pdf"))
    plt.close(fig)
    return res, raw, sim


def main():
    df = load()
    st = per_sensor(df)
    res, nn = fig_fingerprint(df, st)
    print("ROC/EER:")
    for k, (r, g, i) in res.items():
        print(f"  {k:6s} genuine {g:4d} impostor {i:5d} EER {r['eer']*100:.1f}%")
    print(f"nearest-neighbour CFO gap between sensor means: median "
          f"{np.median(nn):.0f} Hz, 10th pct {np.percentile(nn, 10):.0f} Hz, "
          f"min {nn.min():.0f} Hz")
    Ns, curves = fig_collision()
    print("collision model (mis-ID %):  N = " + " ".join(f"{n:>6d}" for n in Ns))
    for lab, _, _, v in curves:
        print(f"  {lab:42s} " + " ".join(f"{x*100:6.1f}" for x in v))
    ores, oraw, sim = fig_openset()
    print("open set, nearest centroid + threshold:")
    for (protocol, gate), r in ores.items():
        b = r[AO.BASELINE]
        print(f"  {protocol:11s} {'gated' if gate else 'flat ':5s} EER {b['eer']*100:5.1f}%  "
              f"TPIR@5% {b['tpir5']*100:5.1f}%  ({b['n_known']} known / {b['n_new']} new)")
    AO.print_per_sensor(AO.per_sensor(oraw))
    AO.print_simulation(sim)


if __name__ == "__main__":
    main()
