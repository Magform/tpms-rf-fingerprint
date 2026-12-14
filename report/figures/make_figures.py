#!/usr/bin/env python3
"""
Figures (and the numbers quoted in the report) for the course report.

Reads results/analysis/all/features.csv (made by run_analysis.py) and reuses
analysis_classify.py / analysis_collision.py / analysis_openset.py, so the
report shows exactly what the repository computes.

  python3 report/figures/make_figures.py
-> report/figures/{fingerprint.pdf, collision.pdf, openset.pdf}
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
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

    # (a) fingerprint space: every sensor has its own colour (colours repeat
    # with 58 sensors), marker shape gives the modulation
    labels = sorted(df["label"].unique(),
                    key=lambda lab: df.loc[df["label"] == lab, "cfo_hz"].mean())
    cmap = plt.get_cmap("tab20")
    colour = {lab: cmap(i % 20) for i, lab in enumerate(labels)}
    for mod, mk, lab in (("FSK", "o", "FSK bursts"),
                         ("ASK", "s", "ASK/OOK bursts")):
        d = df[df["mod_est"] == mod]
        a1.scatter(d["cfo_hz"] / 1e3, d["deviation_hz"] / 1e3, s=14, marker=mk,
                   c=[colour[x] for x in d["label"]], edgecolor="white",
                   linewidth=0.4, zorder=3)
        a1.scatter([], [], s=14, marker=mk, color=INK2, label=lab)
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


def fig_collision(sim):
    """Closed set simulation: single wheel vs whole car (same draws as (b) of
    the open set figure)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.15))
    CO.plot_simulation(ax, sim, "closed", colors=(INK2, AQUA))
    ax.grid(which="minor", color=GRID, linewidth=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.36), ncol=2,
              columnspacing=1.0, handlelength=2.2)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "collision.pdf"), bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)


def fig_openset(sim):
    """(a) measured open-set curves of the nearest centroid + threshold;
    (b) simulated open-set EER, single wheel vs whole car."""
    res, raw = AO.evaluate(AO.load(FEAT), alternatives=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.75))
    AO.plot_measured(a1, res)
    a1.set_title("(a) measured: nearest centroid + rejection threshold",
                 loc="left")
    CO.plot_simulation(a2, sim, "open", colors=(INK2, AQUA))
    a2.set_title("(b) simulated: single wheel vs whole car", loc="left")
    a2.grid(which="minor", color=GRID, linewidth=0.3)
    a2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=2,
              columnspacing=1.0, handlelength=2.2)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(HERE, "openset.pdf"), bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    return res, raw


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
    sim = CO.simulate()
    fig_collision(sim)
    ores, oraw = fig_openset(sim)
    print("open set, nearest centroid + threshold:")
    for (protocol, gate), r in ores.items():
        b = r[AO.BASELINE]
        print(f"  {protocol:11s} {'gated' if gate else 'flat ':5s} EER {b['eer']*100:5.1f}%  "
              f"TPIR@5% {b['tpir5']*100:5.1f}%  ({b['n_known']} known / {b['n_new']} new)")
    AO.print_per_sensor(AO.per_sensor(oraw))
    CO.print_simulation(sim)


if __name__ == "__main__":
    main()
