#!/usr/bin/env python3
"""
Rank the features of results/analysis/all/features.csv.

For each feature: spread of the sensor means around their family mean,
pooled within-sensor spread (per session and overall, ddof=1), their ratio,
and the correlation with the CFO. Deviation and tone asymmetry use FSK
sensors only.

  python3 analysis_explore.py      -> results/analysis/feature_ranking.csv
"""
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.path.join(REPO, "results", "analysis", "all", "features.csv")
OUT = os.path.join(REPO, "results", "analysis", "feature_ranking.csv")
COLS = [("cfo_hz", "all"), ("deviation_hz", "FSK"), ("chip_rate_hz", "all"),
        ("obw_hz", "all"), ("rise_us", "all"), ("drift_hz", "all"),
        ("tone_asym_hz", "FSK")]


def load(path=FEATURES):
    df = pd.read_csv(path)
    df = df[df["label"].notna() & (df["label"] != "")].copy()
    df["session"] = df["file"].str.split("/").str[0]
    df["family"] = df["label"].str.split(":").str[0]
    return df


def pooled_std(df, col, keys):
    """sqrt( sum (n_i - 1) s_i^2 / sum (n_i - 1) ) over groups with n_i >= 2."""
    g = df.dropna(subset=[col]).groupby(keys)[col]
    n, v = g.size(), g.var(ddof=1)
    ok = n >= 2
    return float(np.sqrt((v[ok] * (n[ok] - 1)).sum() / (n[ok] - 1).sum()))


def between_std(df, col):
    """Pooled std of the sensor means around their family mean."""
    m = df.dropna(subset=[col]).groupby("label").agg(x=(col, "mean"),
                                                      family=("family", "first"))
    fam = m.groupby("family")["x"]
    resid = m["x"] - fam.transform("mean")
    dof = len(m) - m["family"].nunique()
    return float(np.sqrt((resid ** 2).sum() / dof)), m.assign(r=resid)


def ranking(df):
    rows = []
    cfo_c = between_std(df, "cfo_hz")[1]["r"]
    for col, scope in COLS:
        d = df if scope == "all" else df[df["mod_est"] == "FSK"]
        b, m = between_std(d, col)
        w_s = pooled_std(d, col, ["label", "session"])
        w_a = pooled_std(d, col, ["label"])
        r = m["r"].corr(cfo_c.reindex(m.index)) if col != "cfo_hz" else 1.0
        rows.append({"feature": col, "scope": scope, "sensors": len(m),
                     "between": b, "within_session": w_s, "within_all": w_a,
                     "ratio": b / w_s, "ratio_all": b / w_a, "corr_cfo": r})
    return pd.DataFrame(rows)


def repeatability(df):
    """Median within-session CFO std (ddof = 1) per modulation."""
    s = (df.groupby(["label", "session"])
           .agg(n=("cfo_hz", "size"), mod=("mod_est", "first"),
                sd=("cfo_hz", lambda z: z.std(ddof=1))))
    s = s[s["n"] >= 2]
    return s.groupby("mod")["sd"].agg(["median", "count", "max"])


def main():
    df = load()
    rank = ranking(df)
    rank.to_csv(OUT, index=False)
    print(f"{len(df)} labelled bursts, {df['label'].nunique()} sensors\n")
    pd.set_option("display.width", 120)
    print(rank.round({"between": 1, "within_session": 1, "within_all": 1,
                      "ratio": 1, "ratio_all": 1, "corr_cfo": 2}).to_string(index=False))
    print("\nwithin-session CFO std (Hz) per modulation:")
    print(repeatability(df).round(1).to_string())
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
