#!/usr/bin/env python3
"""
Figures and numbers for the report.

Reads results/analysis/all/features.csv and classify_results.json, reuses the
analysis_*.py modules, and writes fingerprint.pdf, decisions.pdf,
simulation.pdf and numbers.tex (a LaTeX macro for every number in the text)
in report/figures/.

  python3 report/figures/make_figures.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
import analysis_cars as CA       # noqa: E402
import analysis_classify as AC   # noqa: E402
import analysis_collision as CO  # noqa: E402
import analysis_explore as AE    # noqa: E402
import analysis_openset as AO    # noqa: E402

import matplotlib                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEAT = os.path.join(REPO, "results", "analysis", "all", "features.csv")
CLASSIFY = os.path.join(REPO, "results", "analysis", "classify_results.json")

# blue/orange for two classes, a blue ramp for the number of wheels
BLUE, ORANGE = "#257de0", "#f47230"
WHEELS = {1: "#6aabf1", 2: "#2370cd", 4: "#0e3d7e"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.title_fontsize": 6.5, "pdf.fonttype": 42,
    "lines.linewidth": 1.4,
})

N = {}                                   # macro name -> text
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def sid(label):
    """LaTeX-safe macro part for a sensor: 'Ford:S010' -> 'STen' (no digits)."""
    n = int(label.split(":")[1][1:])
    w = ONES[n] if n < 20 else TENS[n // 10] + (ONES[n % 10] if n % 10 else "")
    return "S" + w.capitalize()


def num(name, value, fmt="{:.1f}"):
    N[name] = fmt.format(value) if not isinstance(value, str) else value


def pct(name, x, d=1):
    N[name] = f"{x * 100:.{d}f}"


# ----------------------------------------------------------------- data
def load():
    df = pd.read_csv(FEAT)
    df["session"] = df["file"].str.split("/").str[0]
    return df


def session_reps(lab):
    """Per sensor and session (>= 2 bursts): within-session CFO std."""
    g = lab.groupby(["label", "session"])
    s = g.agg(n=("cfo_hz", "size"), mod=("mod_est", "first"),
              sd=("cfo_hz", lambda z: z.std(ddof=1)))
    return s[s["n"] >= 2].reset_index()


# ----------------------------------------------------------------- numbers
def dataset_numbers(df, lab):
    num("NBursts", len(df), "{:d}")
    num("NLabelled", len(lab), "{:d}")
    num("NSensors", lab["label"].nunique(), "{:d}")
    num("NFamilies", lab["label"].str.split(":").str[0].nunique(), "{:d}")
    src = df["label_src"].fillna("")
    num("NReplayLive", int((src == "replay+live").sum()), "{:d}")
    num("NReplayOnly", int((src == "replay").sum()), "{:d}")
    num("NLiveOnly", int((src == "live only").sum()), "{:d}")
    num("NConflict", int((src == "conflict").sum()), "{:d}")
    num("NUnlabelled", int((src == "").sum()), "{:d}")         # no decode at all
    num("NExactTime", int((df["time_src"] == "exact").sum()), "{:d}")
    c = lab["label"].value_counts()
    num("NRepeated", int((c >= 2).sum()), "{:d}")
    num("NRepeatedBursts", int(c[c >= 2].sum()), "{:d}")
    num("NSingle", int((c == 1).sum()), "{:d}")
    ns = lab.groupby("label")["session"].nunique()
    num("NCross", int((ns > 1).sum()), "{:d}")
    num("NCrossBursts", int(lab[lab["label"].isin(ns[ns > 1].index)].shape[0]), "{:d}")
    sess = pd.read_csv(os.path.join(REPO, "results", "analysis", "sessions.csv"))
    num("NSessions", len(sess), "{:d}")
    num("NSessionsBursts", int((sess["bursts"] > 0).sum()), "{:d}")
    num("NPackages", int(sess["packages"].sum()), "{:d}")
    num("CaptureHours", sess["minutes"].sum() / 60, "{:.0f}")
    win = [os.path.getsize(os.path.join(REPO, "results", "tpms_data", f)) / 4 / 2.048e6 * 1e3
           for f in df["file"]]
    num("WinMin", min(win), "{:.0f}")
    num("WinMax", max(win), "{:.0f}")
    cal = []
    for p in sorted(os.listdir(os.path.join(REPO, "results", "tpms_data"))):
        f = os.path.join(REPO, "results", "tpms_data", p, "rx_cal.json")
        if os.path.exists(f):
            try:
                cal += [e for e in json.load(open(f)).get("entries", []) if "ppm" in e]
            except ValueError:
                pass
    num("NCal", len(cal), "{:d}")
    sig = np.median([e["ppm_sigma"] for e in cal])
    num("CalSigmaPpm", sig, "{:.3f}")
    num("CalSigmaHz", sig * 433.92, "{:.1f}")
    num("CalMultiBand", sum(1 for e in cal if e.get("resolved_by", "").startswith("multi")), "{:d}")
    ppm = [e["ppm"] for e in cal]
    num("RxPpmMin", min(ppm), "{:+.2f}")
    num("RxPpmMax", max(ppm), "{:+.2f}")
    num("RxHzMin", min(ppm) * 433.92, "{:.0f}")
    num("RxHzMax", max(ppm) * 433.92, "{:.0f}")


def table_dataset(lab, reps):
    """Rows of Table I: per decoder family."""
    rows = []
    fam = lab["label"].str.split(":").str[0]
    for f in fam.value_counts().index:
        d = lab[fam == f]
        mod = d["mod_est"].iloc[0]
        r = reps[reps["label"].str.split(":").str[0] == f]
        sd = f"{r['sd'].median():.0f} ({len(r)})" if len(r) else "n/a"
        rows.append(f"{f} & {mod} & {d['label'].nunique()} & {len(d)} & "
                    f"{d['dur_us'].median() / 1e3:.1f} & {d['chip_rate_hz'].median() / 1e3:.2f} & {sd} \\\\")
    N["TabDatasetRows"] = "\n".join(rows)


def fingerprint_numbers(lab, reps, rank):
    st = lab.groupby("label")["cfo_hz"].mean()
    num("CfoMinK", st.min() / 1e3, "{:.0f}")
    num("CfoMaxK", st.max() / 1e3, "{:+.0f}")
    num("CfoMinPpm", st.min() / 433.92, "{:.0f}")
    num("CfoMaxPpm", st.max() / 433.92, "{:+.0f}")
    num("SigmaBetweenK", CO.SIGMA_BETWEEN / 1e3, "{:.1f}")
    for mod in ("FSK", "ASK"):
        r = reps[reps["mod"] == mod]
        num(f"Rep{mod}", r["sd"].median(), "{:.1f}")
        num(f"Rep{mod}N", len(r), "{:d}")
        num(f"Rep{mod}Max", r["sd"].max(), "{:.0f}")
        num(f"Rep{mod}Below", int((r["sd"] < 30).sum()), "{:d}")
    num("RepFSKBelowExS", int(((reps["mod"] == "FSK") & (reps["sd"] < 30)).sum()), "{:d}")
    gaps = CO.nn_gaps(st.to_numpy())
    num("NNGapMedian", np.median(gaps), "{:.0f}")
    num("NNGapPten", np.percentile(gaps, 10), "{:.0f}")
    num("NNGapMin", gaps.min(), "{:.0f}")
    obs, med, lo, hi = CO.nn_gap_check()
    num("NNGapGauss", med, "{:.0f}")
    num("NNGapGaussLo", lo, "{:.0f}")
    num("NNGapGaussHi", hi, "{:.0f}")
    r = rank.set_index("feature")
    for f, name in (("cfo_hz", "Cfo"), ("deviation_hz", "Dev"), ("chip_rate_hz", "Chip"),
                    ("obw_hz", "Obw"), ("rise_us", "Rise"), ("drift_hz", "Drift"),
                    ("tone_asym_hz", "Asym")):
        num(f"Ratio{name}", r.loc[f, "ratio"], "{:.0f}" if r.loc[f, "ratio"] >= 10 else "{:.1f}")
        num(f"Corr{name}", abs(r.loc[f, "corr_cfo"]), "{:.2f}")
        num(f"Between{name}", r.loc[f, "between"], "{:.0f}")
        num(f"Within{name}", r.loc[f, "within_session"], "{:.0f}" if r.loc[f, "within_session"] >= 10 else "{:.1f}")
    num("WeakRatioMax", max(r.loc[f, "ratio"] for f in ("obw_hz", "rise_us", "drift_hz", "tone_asym_hz")), "{:.1f}")
    num("WeakRatioMin", min(r.loc[f, "ratio"] for f in ("obw_hz", "rise_us", "drift_hz", "tone_asym_hz")), "{:.1f}")
    fsk = lab[lab["mod_est"] == "FSK"]
    num("ObwFSKK", fsk["obw_hz"].median() / 1e3, "{:.0f}")
    num("ObwSnrRho", abs(fsk[["obw_hz", "snr_db"]].corr("spearman").iloc[0, 1]), "{:.2f}")
    num("ChipFSKK", fsk["chip_rate_hz"].median() / 1e3, "{:.1f}")
    ask = lab[lab["mod_est"] == "ASK"]
    num("FrameASKMin", ask["dur_us"].min() / 1e3, "{:.0f}")
    num("FrameASKMax", ask["dur_us"].max() / 1e3, "{:.0f}")
    num("FrameFSKMin", fsk["dur_us"].min() / 1e3, "{:.1f}")
    num("FrameFSKMax", fsk["dur_us"].max() / 1e3, "{:.1f}")
    # closest pair of sensors in CFO + deviation within a family
    m = lab.groupby("label").agg(c=("cfo_hz", "mean"), d=("deviation_hz", "mean"))
    best = None
    for a in m.index:
        for b in m.index:
            if a < b and a.split(":")[0] == b.split(":")[0]:
                dd = np.hypot(m.loc[a, "c"] - m.loc[b, "c"], m.loc[a, "d"] - m.loc[b, "d"])
                if best is None or dd < best[0]:
                    best = (dd, a, b)
    _, a, b = best
    N["ClosePairA"], N["ClosePairB"] = a.split(":")[1], b.split(":")[1]
    N["ClosePairFam"] = a.split(":")[0]
    num("ClosePairDc", abs(m.loc[a, "c"] - m.loc[b, "c"]), "{:.0f}")
    num("ClosePairDd", abs(m.loc[a, "d"] - m.loc[b, "d"]), "{:.0f}")


def crossday_numbers(lab):
    rows = []
    for s in sorted(lab.groupby("label")["session"].nunique().loc[lambda x: x > 1].index):
        d = lab[lab["label"] == s]
        g = d.groupby("session").agg(n=("cfo_hz", "size"), c=("cfo_hz", "mean"),
                                     sd=("cfo_hz", lambda z: z.std(ddof=1)),
                                     dev=("deviation_hz", "mean"), chip=("chip_rate_hz", "mean"),
                                     t=("pkg_time", "median"))
        g = g.sort_values("t")
        gap = (g["t"].iloc[1] - g["t"].iloc[0]) / 3600
        shift = g["c"].iloc[1] - g["c"].iloc[0]
        dshift = g["dev"].iloc[1] - g["dev"].iloc[0]
        cshift = g["chip"].iloc[1] - g["chip"].iloc[0]
        key = sid(s)
        num(f"Shift{key}", abs(shift), "{:.0f}")
        num(f"Gap{key}", gap, "{:.0f}")
        num(f"DevShift{key}", abs(dshift), "{:.0f}")
        num(f"ChipShift{key}", abs(cshift), "{:.1f}")
        num(f"ChipShiftPpm{key}", abs(cshift) / g["chip"].mean() * 1e6, "{:.0f}")
        num(f"ShiftPpm{key}", abs(shift) / 433.92, "{:.2f}")
        rows.append(f"{s.replace('-EG53MA4', '-EG53')} & {d['mod_est'].iloc[0]} & {gap:.0f} & "
                    f"{int(g['n'].iloc[0])} + {int(g['n'].iloc[1])} & "
                    f"{g['sd'].iloc[0]:.0f} / {g['sd'].iloc[1]:.0f} & {abs(shift):.0f} & "
                    f"{abs(dshift):.0f} & {abs(cshift):.1f} \\\\")
    N["TabCrossRows"] = "\n".join(rows)
    s1 = lab[lab["label"] == "Ford:S001"]
    hot, cold = s1[s1["sensor_temp_c"] == s1["sensor_temp_c"].max()], s1[s1["sensor_temp_c"] == s1["sensor_temp_c"].min()]
    num("TempHot", hot["sensor_temp_c"].iloc[0], "{:.0f}")
    num("TempCold", cold["sensor_temp_c"].iloc[0], "{:.0f}")
    num("TempHotN", len(hot), "{:d}")
    num("TempHotSpread", hot["cfo_hz"].max() - hot["cfo_hz"].min(), "{:.0f}")
    num("TempStep", cold["cfo_hz"].mean() - hot["cfo_hz"].mean(), "{:.0f}")
    num("TempSlope", abs((cold["cfo_hz"].mean() - hot["cfo_hz"].mean())
                         / (cold["sensor_temp_c"].iloc[0] - hot["sensor_temp_c"].iloc[0])), "{:.0f}")
    num("TempSlopePpm", abs((cold["cfo_hz"].mean() - hot["cfo_hz"].mean())
                            / (cold["sensor_temp_c"].iloc[0] - hot["sensor_temp_c"].iloc[0])) / 433.92, "{:.2f}")
    num("TempDevSpread", s1["deviation_hz"].max() - s1["deviation_hz"].min(), "{:.0f}")
    num("TempChipSpread", s1["chip_rate_hz"].max() - s1["chip_rate_hz"].min(), "{:.1f}")


def identification_numbers():
    res = json.load(open(CLASSIFY))
    ident = res["identification"]
    rows = []
    spec = [("Nearest centroid", "nearest centroid | cfo+deviation", "CFO, dev."),
            ("1-NN", "1-NN | cfo+deviation", "CFO, dev."),
            ("Random forest", "random forest | cfo+deviation", "CFO, dev."),
            ("Random forest", "random forest | cfo+deviation+chip_rate+obw+rise+drift", "all six"),
            ("Nearest centroid", "nearest centroid | cfo+deviation+chip_rate+obw+rise+drift", "all six"),
            ("Nearest centroid$^\\ast$", "nearest centroid | cfo+deviation+chip_rate", "+ chip rate")]
    for name, key, feats in spec:
        r = ident[key]
        cells = []
        for test, gate in (("lobo", "flat"), ("lobo", "gated"), ("loso", "flat")):
            k, n = r[test][gate]
            cells.append(f"{k / n * 100:.1f}")
        rows.append(f"{name} & {feats} & " + " & ".join(cells) + " \\\\")
    N["TabIdentRows"] = "\n".join(rows)
    nc = ident["nearest centroid | cfo+deviation"]
    for test, gate, nm in (("lobo", "flat", "Lobo"), ("lobo", "gated", "LoboGated"),
                           ("loso", "flat", "Loso"), ("loso", "gated", "LosoGated")):
        k, n = nc[test][gate]
        lo, hi = AC.clopper_pearson(k, n)
        num(f"NC{nm}K", k, "{:d}")
        num(f"NC{nm}N", n, "{:d}")
        pct(f"NC{nm}", k / n)
        pct(f"NC{nm}Lo", lo, 0)
        pct(f"NC{nm}Hi", hi, 0)
    for key, nm in (("random forest | cfo+deviation", "RFtwo"),
                    ("random forest | cfo+deviation+chip_rate+obw+rise+drift", "RFsix"),
                    ("nearest centroid | cfo+deviation+chip_rate+obw+rise+drift", "NCsix"),
                    ("nearest centroid | cfo+deviation+chip_rate", "NCthree"),
                    ("1-NN | cfo+deviation", "OneNN")):
        k, n = ident[key]["lobo"]["flat"]
        pct(f"{nm}Lobo", k / n)
        k, n = ident[key]["loso"]["flat"]
        pct(f"{nm}Loso", k / n)
    imp = res["importance"]
    lr = imp["leak_rank"]
    num("LeakRankSnr", lr["snr_db"], "{:d}")
    num("LeakRankDur", lr["dur_us"], "{:d}")
    sens = res["sensitivity_live_labels"]
    num("SensBursts", sens["n_bursts"], "{:d}")
    k, n = sens["loso"]["flat"]
    num("SensLosoK", k, "{:d}")
    num("SensLosoN", n, "{:d}")
    pct("SensEerCross", sens["eer_cross_family"])


def verification_numbers(ax):
    X, y, sess, fam = AC.load(FEAT, AC.FP)
    out = {}
    for kind, col in (("same", BLUE), ("cross", ORANGE)):
        for sf, ls in ((True, "-"), (False, ":")):
            r = AC.verification(X, y, sess, fam, kind, sf)
            out[(kind, sf)] = r
            tag = f"{'Same' if kind == 'same' else 'Cross'}{'Fam' if sf else 'All'}"
            pct(f"Eer{tag}", r["eer"])
            pct(f"Eer{tag}Lo", r["ci"][0])
            pct(f"Eer{tag}Hi", r["ci"][1])
            num(f"Gen{tag}", r["genuine"], "{:d}")
            num(f"Imp{tag}", r["impostor"], "{:d}")
            ax.plot(r["far"] * 100, r["tpr"] * 100, ls, color=col, lw=1.3 if sf else 1.1,
                    label=f"{'same session' if kind == 'same' else 'other day'}, "
                          f"{'same family' if sf else 'all'}: {r['eer'] * 100:.1f}%")
    ax.set(xlim=(0, 20), ylim=(0, 101), xlabel="false accept rate [%]",
           ylabel="true accept rate [%]")
    ax.set_title("(a) verification ROC", loc="left")
    ax.legend(loc="lower right", title="pairs, impostors: EER", handlelength=2.2)
    return out


def openset_numbers(ax):
    res, raw = AO.evaluate(AO.load(FEAT), alternatives=False)
    rows = []
    for (protocol, gate), r in res.items():
        b = r[AO.BASELINE]
        tag = f"{'Across' if protocol == 'across days' else 'Within'}{'Gated' if gate else 'Flat'}"
        pct(f"Os{tag}Eer", b["eer"])
        pct(f"Os{tag}EerLo", b["eer_ci"][0])
        pct(f"Os{tag}EerHi", b["eer_ci"][1])
        pct(f"Os{tag}Tpir", b["tpir5"])
        pct(f"Os{tag}Closed", b["closed"])
        num(f"Os{tag}Known", b["n_known"], "{:d}")
        num(f"Os{tag}New", b["n_new"], "{:d}")
        rows.append(f"{protocol.capitalize()}, {'gated' if gate else 'flat'} & "
                    f"{b['n_known']} / {b['n_new']} & {b['closed'] * 100:.1f} & "
                    f"{b['eer'] * 100:.1f} [{b['eer_ci'][0] * 100:.0f}--{b['eer_ci'][1] * 100:.0f}] & "
                    f"{b['tpir5'] * 100:.1f} \\\\")
        ax.step(b["fpir"] * 100, b["tpir"] * 100, where="post",
                color=BLUE if protocol == "within session" else ORANGE,
                ls="--" if gate else "-", lw=1.2,
                label=f"{protocol}, {'gated' if gate else 'flat'}: {b['eer'] * 100:.0f}%")
    N["TabOpenRows"] = "\n".join(rows)
    ps = AO.per_sensor(raw)
    for lab, n, ok, d, frac in ps:
        pct(f"OsClose{sid(lab)}", frac, 0)
    ax.set(xlabel="unknown bursts accepted [%]", ylabel="known bursts identified [%]",
           xlim=(0, 100), ylim=(0, 100))
    ax.set_title("(b) measured open set, nearest centroid", loc="left")
    ax.legend(loc="lower right", title="test: open-set EER", handlelength=2.2)
    sens, _ = AO.evaluate(AO.load(FEAT, label_col="label_live"), alternatives=False, boot=0)
    pct("SensOsAcrossFlatEer", sens[("across days", False)][AO.BASELINE]["eer"])
    pct("SensOsAcrossGatedEer", sens[("across days", True)][AO.BASELINE]["eer"])


def cars_numbers():
    pk = CA.packages()
    for gap in (5,):
        sizes = CA.passages(pk, gap)
        n = len(sizes)
        num("NPassages", n, "{:d}")
        for k in (1, 2, 3, 4):
            num(f"PassK{'one two three four'.split()[k - 1].capitalize()}",
                sum(1 for s in sizes if s == k), "{:d}")
        pct("PassOneShare", sum(1 for s in sizes if s == 1) / n, 0)
    mv = pk["moving"].dropna()
    num("MovingN", int((mv == 1).sum()), "{:d}")
    num("MovingOf", len(mv), "{:d}")
    df = pd.read_csv(FEAT)
    df = df[df["label"].notna()]
    m = df.groupby("label")["cfo_hz"].mean()
    car = {p: dt for p, dt in CA.same_car_pairs(pk).items() if p[0] in m.index and p[1] in m.index}
    fam = {s: s.split(":")[0] for s in m.index}
    d_car = np.array([abs(m[a] - m[b]) for a, b in car])
    d_oth = np.array([abs(m[a] - m[b]) for a in m.index for b in m.index
                      if a < b and fam[a] == fam[b] and (a, b) not in car])
    from scipy.stats import mannwhitneyu
    num("CarPairs", len(car), "{:d}")
    num("CarGapMedian", np.median(d_car), "{:.0f}")
    num("OtherGapMedian", np.median(d_oth), "{:.0f}")
    num("CarP", mannwhitneyu(d_car, d_oth, alternative="less").pvalue, "{:.2f}")
    odd = df[df["sensor_temp_c"] < -20]["label"].nunique()
    num("OddTempSensors", odd, "{:d}")
    num("OddTempMin", df["sensor_temp_c"].min(), "{:.0f}")


# ----------------------------------------------------------------- figures
def fig_fingerprint(lab, reps, rank):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.16, 2.1),
                                     gridspec_kw={"width_ratios": [1.15, 1, 0.95]})
    for mod, mk, col, lbl in (("FSK", "o", BLUE, "FSK"), ("ASK", "s", ORANGE, "ASK/OOK")):
        d = lab[lab["mod_est"] == mod]
        a1.scatter(d["cfo_hz"] / 1e3, d["deviation_hz"] / 1e3, s=11, marker=mk, color=col,
                   edgecolor="white", linewidth=0.4, zorder=3, label=f"{lbl} ({len(d)} bursts)")
    a1.set(xlabel="carrier frequency offset [kHz]", ylabel="FSK deviation [kHz]", ylim=(-3, 45))
    a1.set_title(f"(a) fingerprint space, {lab['label'].nunique()} sensors", loc="left")
    a1.legend(loc="center right", handletextpad=0.2)

    r = reps.sort_values("sd").reset_index(drop=True)
    for mod, col, mk, lbl in (("FSK", BLUE, "o", "FSK"), ("ASK", ORANGE, "s", "ASK/OOK")):
        m = r["mod"] == mod
        a2.scatter(r.loc[m, "sd"], r.index[m], s=12, marker=mk, color=col,
                   edgecolor="white", linewidth=0.4, zorder=3, label=lbl)
    st = lab.groupby("label")["cfo_hz"].mean()
    gap = np.median(CO.nn_gaps(st.to_numpy()))
    for x, yt, txt, right in ((gap, len(r) * 0.42, f"median gap to\nnearest sensor\n{gap:.0f} Hz", True),
                              (CO.SIGMA_BETWEEN, 0, f"spread across\nsensors\n{CO.SIGMA_BETWEEN / 1e3:.1f} kHz", False)):
        a2.axvline(x, color=INK2, lw=0.9, ls="--", zorder=2)
        a2.text(x * (1.18 if right else 0.85), yt, txt, ha="left" if right else "right",
                va="bottom", fontsize=6, color=INK2)
    top = r.iloc[-1]
    if top["sd"] > 100:                                   # the temperature case
        a2.annotate(top["label"].split(":")[1], (top["sd"], len(r) - 1), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6, color=INK)
    a2.set_xscale("log")
    a2.set(xlim=(0.8, 3e4), yticks=[], xlabel="CFO std within a session [Hz]")
    a2.set_title(f"(b) repeatability, {len(r)} sensor-sessions", loc="left")
    a2.legend(loc="upper left", handletextpad=0.2)
    a2.grid(axis="y", visible=False)

    names = {"cfo_hz": "CFO", "deviation_hz": "deviation", "chip_rate_hz": "chip rate",
             "obw_hz": "occupied BW", "rise_us": "rise time", "drift_hz": "turn-on drift",
             "tone_asym_hz": "tone asymmetry"}
    rk = rank.sort_values("ratio")
    a3.barh([names[f] for f in rk["feature"]], rk["ratio"], color=INK2, height=0.6, zorder=3)
    for i, v in enumerate(rk["ratio"]):
        a3.text(v * 1.08, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", va="center", fontsize=6, color=INK)
    a3.set_xscale("log")
    a3.set(xlim=(0.8, 400), xlabel="between / within spread")
    a3.set_title("(c) feature ranking", loc="left")
    a3.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(HERE, "fingerprint.pdf"))
    plt.close(fig)


def fig_decisions():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.3))
    verification_numbers(a1)
    openset_numbers(a2)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(HERE, "decisions.pdf"))
    plt.close(fig)


def fig_simulation(sim):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    for ax, kind, title in ((axes[0], "closed", "(a) simulated closed set"),
                            (axes[1], "open", "(b) simulated open set")):
        cars = np.array(sorted({n for n, _, _ in sim}))
        sigmas = sorted({s for _, s, _ in sim})
        for k in sorted({k for _, _, k in sim}):
            for i, s in enumerate(sigmas):
                ax.plot(cars, [sim[(n, s, k)][kind] * 100 for n in cars],
                        marker={1: "o", 2: "s", 4: "^"}[k], ls="-" if i == 0 else "--",
                        color=WHEELS[k], ms=3.5, markeredgecolor="white", markeredgewidth=0.4,
                        label=f"{k} wheel{'s' if k > 1 else ''}, $\\sigma_w$ = {s} Hz")
        ax.set(xscale="log", xlabel="enrolled cars", ylim=(-2, 102),
               ylabel="misidentification [%]" if kind == "closed" else "open set EER [%]")
        ax.grid(which="minor", color=GRID, linewidth=0.3)
        ax.set_title(title, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               columnspacing=1.2, handlelength=2.4)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
    fig.savefig(os.path.join(HERE, "simulation.pdf"))
    plt.close(fig)


def simulation_numbers(sim):
    for (n, s, k), v in sim.items():
        if n in (12, 50, 100, 1000, 10000):
            word = {12: "Twelve", 50: "Fifty", 100: "Hundred", 1000: "Thousand", 10000: "TenK"}[n]
            sw = {20: "Low", 200: "High"}[s]
            kw = {1: "One", 2: "Two", 4: "Four"}[k]
            pct(f"Sim{kw}{sw}{word}Closed", v["closed"])
            pct(f"Sim{kw}{sw}{word}Open", v["open"])
    kde = CO.simulate(cars=(50,), sigmas=(200,), wheels=(1, 4), trials=2000, population="kde")
    pct("KdeOneFiftyOpen", kde[(50, 200, 1)]["open"])
    pct("KdeFourFiftyOpen", kde[(50, 200, 4)]["open"])
    hot = CO.simulate(cars=(50, 1000), sigmas=(1000,), wheels=(1, 2, 4), trials=2000)
    for n, word in ((50, "Fifty"), (1000, "Thousand")):
        for k, kw in ((1, "One"), (2, "Two"), (4, "Four")):
            pct(f"Sim{kw}TempHz{word}Open", hot[(n, 1000, k)]["open"])


def synthetic_numbers():
    syn = json.load(open(os.path.join(REPO, "results", "analysis", "synthetic.json")))
    f0 = syn["fsk"]["jitter0ns_snr12"]
    num("SynFskSpecBias", f0["spectral"]["bias"], "{:.0f}")
    num("SynFskSpecStd", f0["spectral"]["std"], "{:.0f}")
    worst = max(v["data_aided"]["std"] for k, v in syn["fsk"].items() if k.startswith("jitter0"))
    num("SynFskDaStd", worst, "{:.1f}")
    num("SynFskDaBias", max(abs(v["data_aided"]["bias"]) for k, v in syn["fsk"].items()
                            if k.startswith("jitter0")), "{:.1f}")
    num("SynFskDaJitStd", syn["fsk"]["jitter50ns_snr12"]["data_aided"]["std"], "{:.0f}")
    num("SynOokPulseStd", min(v["longest_pulse"]["std"] for v in syn["ook"].values()), "{:.0f}")
    num("SynOokPulseStdMax", max(v["longest_pulse"]["std"] for v in syn["ook"].values()), "{:.0f}")
    num("SynOokFrameStd", max(v["whole_frame"]["std"] for v in syn["ook"].values()), "{:.2f}")


def write_numbers():
    with open(os.path.join(HERE, "numbers.tex"), "w") as f:
        f.write("% generated by report/figures/make_figures.py - do not edit\n")
        for k in sorted(N):
            f.write(f"\\newcommand{{\\{k}}}{{{N[k]}}}\n")


def main():
    df = load()
    lab = df[df["label"].notna() & (df["label"] != "")].copy()
    reps = session_reps(lab)
    rank = AE.ranking(AE.load(FEAT))
    dataset_numbers(df, lab)
    table_dataset(lab, reps)
    fingerprint_numbers(lab, reps, rank)
    crossday_numbers(lab)
    identification_numbers()
    cars_numbers()
    synthetic_numbers()
    fig_fingerprint(lab, reps, rank)
    fig_decisions()
    sim = CO.simulate()
    fig_simulation(sim)
    simulation_numbers(sim)
    write_numbers()
    print(f"wrote {len(N)} numbers -> {os.path.join(HERE, 'numbers.tex')}")
    for k in sorted(N):
        if "\n" not in N[k]:
            print(f"  {k:28s} {N[k]}")


if __name__ == "__main__":
    main()
