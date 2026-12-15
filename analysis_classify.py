#!/usr/bin/env python3
"""
Verification and closed-set identification on the hardware features.

  A  random forest importances, with an SNR/duration leakage check
  B  verification EER on the fingerprint (CFO, deviation, chip rate), same or
     other session, all or same-family impostors, bootstrap CI over sensors
  C  nearest centroid, 1-NN and random forest, LOBO and LOSO, flat and gated
  D  part of B and C with the live-only labels accepted

  python3 analysis_classify.py   -> results/analysis/classify.png, classify_results.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta

REPO = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.path.join(REPO, "results", "analysis", "all", "features.csv")
OUT_JSON = os.path.join(REPO, "results", "analysis", "classify_results.json")
RNG = np.random.default_rng(0)

FP = ["cfo_hz", "deviation_hz", "chip_rate_hz"]       # the fingerprint
FP2 = FP[:2]                                          # the same without the chip rate
# every hardware feature that exists for ASK and FSK (tone asymmetry is FSK only)
PHYS = ["cfo_hz", "deviation_hz", "chip_rate_hz", "obw_hz", "rise_us", "drift_hz"]
LEAK = ["snr_db", "dur_us"]                           # confounds, never used


# ----------------------------------------------------------- tiny random forest
class Tree:
    def __init__(self, max_depth=8, min_leaf=1, n_feat=None):
        self.max_depth, self.min_leaf, self.n_feat = max_depth, min_leaf, n_feat

    def fit(self, X, y, n_classes):
        self.n_classes = n_classes
        self.imp = np.zeros(X.shape[1])
        self.root = self._grow(X, y, 0)
        return self

    @staticmethod
    def _gini(y):
        _, c = np.unique(y, return_counts=True)
        p = c / c.sum()
        return 1 - (p ** 2).sum()

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(y) <= self.min_leaf or len(set(y)) == 1:
            return self._leaf(y)
        n, m = X.shape
        best, g0 = None, self._gini(y)
        for f in RNG.choice(m, self.n_feat or m, replace=False):
            xs = np.unique(X[:, f])
            for thr in (xs[:-1] + xs[1:]) / 2:
                L = X[:, f] <= thr
                if L.sum() < self.min_leaf or (~L).sum() < self.min_leaf:
                    continue
                gain = g0 - (L.sum() * self._gini(y[L]) +
                             (~L).sum() * self._gini(y[~L])) / n
                if best is None or gain > best[0]:
                    best = (gain, f, thr, L)
        if best is None or best[0] <= 0:
            return self._leaf(y)
        gain, f, thr, L = best
        self.imp[f] += gain * n
        return {"f": f, "thr": thr, "L": self._grow(X[L], y[L], depth + 1),
                "R": self._grow(X[~L], y[~L], depth + 1)}

    def _leaf(self, y):
        p = np.bincount(y, minlength=self.n_classes).astype(float)
        return {"leaf": p / p.sum()}

    def predict_proba(self, X):
        out = []
        for x in X:
            node = self.root
            while "leaf" not in node:
                node = node["L"] if x[node["f"]] <= node["thr"] else node["R"]
            out.append(node["leaf"])
        return np.array(out)


class Forest:
    def __init__(self, n_trees=120, max_depth=8):
        self.n_trees, self.max_depth = n_trees, max_depth

    def fit(self, X, y):
        self.classes = np.unique(y)
        yi = np.searchsorted(self.classes, y)
        nf = max(1, int(np.sqrt(X.shape[1])))
        self.trees, imp = [], np.zeros(X.shape[1])
        for _ in range(self.n_trees):
            b = RNG.integers(0, len(X), len(X))
            t = Tree(self.max_depth, 1, nf).fit(X[b], yi[b], len(self.classes))
            self.trees.append(t)
            imp += t.imp
        self.importances = imp / (imp.sum() + 1e-12)
        return self

    def scores(self, X):
        return sum(t.predict_proba(X) for t in self.trees)


# ----------------------------------------------------------- data
def load(path=FEATURES, cols=FP, label_col="label"):
    """X (missing values -> column median), labels, sessions, families."""
    df = pd.read_csv(path)
    lab = df[label_col].fillna("")
    if label_col != "label":                        # sensitivity: label or live label
        lab = df["label"].fillna("").where(df["label"].notna(), lab)
    df = df[lab != ""].copy()
    df["y"] = lab[lab != ""]
    X = df[cols].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    y = df["y"].to_numpy(str)
    return (X, y, df["file"].str.split("/").str[0].to_numpy(str),
            np.array([v.split(":")[0] for v in y]))


def family(label):
    return label.split(":")[0]


def standardize(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    return (X - mu) / sd


def clopper_pearson(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


# ----------------------------------------------------------- part A
def part_a(path=FEATURES):
    print("=" * 70, "\nPART A - feature importance (random forest, all bursts)\n")
    X, y, _, _ = load(path, PHYS)
    imp = Forest(n_trees=300).fit(X, y).importances
    for c, v in sorted(zip(PHYS, imp), key=lambda t: -t[1]):
        print(f"    {c:14s} {v * 100:5.1f}%")
    Xl, yl, _, _ = load(path, PHYS + LEAK)
    impl = Forest(n_trees=300).fit(Xl, yl).importances
    rank = [c for c, _ in sorted(zip(PHYS + LEAK, impl), key=lambda t: -t[1])]
    print("\n  with SNR and duration added (channel/message, not hardware):")
    for c, v in sorted(zip(PHYS + LEAK, impl), key=lambda t: -t[1]):
        print(f"    {c:14s} {v * 100:5.1f}%{'  <- confound' if c in LEAK else ''}")
    return {"importance": dict(zip(PHYS, imp.tolist())),
            "leak_rank": {c: rank.index(c) + 1 for c in LEAK}}


# ----------------------------------------------------------- part B
def pair_eer(dist, same):
    """EER and ROC arrays from pair distances and same/different labels."""
    order = np.argsort(dist, kind="stable")
    s = same[order]
    P, N = s.sum(), (~s).sum()
    if P == 0 or N == 0:
        return None
    tpr, fpr = np.cumsum(s) / P, np.cumsum(~s) / N
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    return {"eer": float((fpr[i] + 1 - tpr[i]) / 2), "far": fpr, "tpr": tpr}


def pair_mask(sess, fam, kind, same_family):
    n = len(sess)
    iu = np.triu(np.ones((n, n), bool), 1)
    cross = sess[:, None] != sess[None, :]
    m = iu & (cross if kind == "cross" else ~cross)
    if same_family:
        m &= fam[:, None] == fam[None, :]
    return m


def verification(X, y, sess, fam, kind, same_family, boot=2000, seed=1):
    """EER of one pair set with its bootstrap CI over sensors, pair counts and ROC."""
    Z = standardize(X)
    D = np.linalg.norm(Z[:, None] - Z[None], axis=2)
    S = y[:, None] == y[None, :]
    m = pair_mask(sess, fam, kind, same_family)
    r = pair_eer(D[m], S[m])
    sensors = np.unique(y)
    idx_of = {s: np.where(y == s)[0] for s in sensors}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boot):
        pick = rng.choice(sensors, len(sensors), replace=True)
        idx = np.concatenate([idx_of[s] for s in pick])
        copy = np.concatenate([np.full(len(idx_of[s]), k) for k, s in enumerate(pick)])
        mm = pair_mask(sess[idx], fam[idx], kind, same_family)
        same_copy = copy[:, None] == copy[None, :]
        same_sensor = y[idx][:, None] == y[idx][None, :]
        mm &= same_copy | ~same_sensor            # no pairs between copies of a sensor
        rb = pair_eer(D[np.ix_(idx, idx)][mm], same_copy[mm])
        if rb:
            bs.append(rb["eer"])
    return {"eer": r["eer"], "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "genuine": int(S[m].sum()), "impostor": int((~S[m]).sum()),
            "genuine_sensors": int(len(np.unique(y[np.where(m & S)[0]]))),
            "far": r["far"], "tpr": r["tpr"]}


def part_b(path=FEATURES):
    print("\n" + "=" * 70, "\nPART B - verification on CFO, deviation and chip rate (95 % CI over sensors)\n")
    X, y, sess, fam = load(path, FP)
    out = {}
    print(f"{'pairs':16s} {'impostors':16s} {'genuine':>8s} {'impostor':>9s} {'EER':>6s}  95% CI")
    for kind, kname in (("same", "same session"), ("cross", "other session")):
        for sf, iname in ((False, "all"), (True, "same family")):
            r = verification(X, y, sess, fam, kind, sf)
            out[(kind, sf)] = r
            print(f"{kname:16s} {iname:16s} {r['genuine']:8d} {r['impostor']:9d} "
                  f"{r['eer'] * 100:5.1f}%  {r['ci'][0] * 100:4.1f}-{r['ci'][1] * 100:4.1f}%"
                  f"  ({r['genuine_sensors']} sensors with genuine pairs)")
    return out


# ----------------------------------------------------------- part C
class NearestCentroid:
    """Standardised nearest centroid (scaling fitted on the training bursts)."""

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1
        Z = (X - self.mu) / self.sd
        self.classes = np.unique(y)
        self.cent = np.array([Z[y == c].mean(0) for c in self.classes])
        return self

    def distances(self, X):
        Z = (X - self.mu) / self.sd
        return np.linalg.norm(Z[:, None, :] - self.cent[None], axis=2)


class OneNN(NearestCentroid):
    """Nearest single burst instead of nearest sensor mean."""

    def distances(self, X):
        Z = (X - self.mu) / self.sd
        d = np.linalg.norm(Z[:, None, :] - self.Z[None], axis=2)
        return np.array([[r[self.y == c].min() for c in self.classes] for r in d])

    def fit(self, X, y):
        super().fit(X, y)
        self.Z, self.y = (X - self.mu) / self.sd, y
        return self


class ForestModel:
    """Random forest with the NearestCentroid interface (score = -votes)."""

    def fit(self, X, y):
        self.f = Forest().fit(X, y)
        self.classes = self.f.classes
        return self

    def distances(self, X):
        return -self.f.scores(X)


def predict(model, x, label, gate):
    """Predicted sensor of one burst; with gate, only the burst's own family competes."""
    d = model.distances(x[None])[0].astype(float)
    if gate:
        d = np.where([family(c) == family(label) for c in model.classes], d, np.inf)
    return model.classes[int(np.argmin(d))]


def eval_lobo(model_cls, X, y):
    """Leave one burst out on sensors heard >= 2 times -> {gate: (correct, n)}."""
    counts = {u: (y == u).sum() for u in set(y)}
    res = {False: 0, True: 0}
    idx = [i for i in range(len(y)) if counts[y[i]] >= 2]
    for i in idx:
        m = np.ones(len(y), bool)
        m[i] = False
        model = model_cls().fit(X[m], y[m])
        for g in (False, True):
            res[g] += predict(model, X[i], y[i], g) == y[i]
    return {g: (int(k), len(idx)) for g, k in res.items()}


def eval_loso(model_cls, X, y, sess):
    """Leave one session out on sensors heard in another session.
    Returns ({gate: (correct, n)}, [sensor, gate, correct, n] per sensor).
    """
    res = {False: [0, 0], True: [0, 0]}
    per = {}
    for s in np.unique(sess):
        tr = sess != s
        test = [i for i in np.where(~tr)[0] if y[i] in set(y[tr])]
        if not test:
            continue
        model = model_cls().fit(X[tr], y[tr])
        for i in test:
            for g in (False, True):
                ok = predict(model, X[i], y[i], g) == y[i]
                res[g][0] += ok
                res[g][1] += 1
                c = per.setdefault((y[i], g), [0, 0])
                c[0] += ok
                c[1] += 1
    return ({g: (int(k), int(n)) for g, (k, n) in res.items()},
            [[s, g, k, n] for (s, g), (k, n) in sorted(per.items())])


MODELS = {"nearest centroid": NearestCentroid, "1-NN": OneNN,
          "random forest": ForestModel}


def part_c(path=FEATURES, include_forest=True):
    print("\n" + "=" * 70, "\nPART C - closed-set identification (exact 95 % CI)\n")
    runs = [("nearest centroid", FP), ("1-NN", FP), ("nearest centroid", FP2),
            ("nearest centroid", PHYS)]
    if include_forest:
        runs += [("random forest", FP), ("random forest", PHYS)]
    out = {}
    print(f"{'model':17s} {'features':30s} {'test':5s} {'flat':>18s} {'gated':>18s}")
    for name, cols in runs:
        X, y, sess, _ = load(path, cols)
        lobo = eval_lobo(MODELS[name], X, y)
        loso, per = eval_loso(MODELS[name], X, y, sess)
        key = f"{name} | {'+'.join(c.replace('_hz', '').replace('_us', '') for c in cols)}"
        out[key] = {"lobo": lobo, "loso": loso, "loso_per_sensor": per}
        for test, r in (("LOBO", lobo), ("LOSO", loso)):
            cells = []
            for g in (False, True):
                k, n = r[g]
                lo, hi = clopper_pearson(k, n)
                cells.append(f"{k:3d}/{n:<3d}{k / n * 100:5.1f}% [{lo * 100:2.0f}-{hi * 100:3.0f}]")
            print(f"{name:17s} {'+'.join(cols):30s} {test:5s} {cells[0]:>18s} {cells[1]:>18s}")
    print("\nLOSO per sensor (nearest centroid, CFO + deviation + chip rate, flat):")
    for s, g, k, n in out["nearest centroid | cfo+deviation+chip_rate"]["loso_per_sensor"]:
        if not g:
            print(f"    {s:24s} {k}/{n}")
    return out


# ----------------------------------------------------------- part D
def part_d(path=FEATURES):
    print("\n" + "=" * 70, "\nPART D - sensitivity: live-only labels accepted\n")
    X, y, sess, fam = load(path, FP, label_col="label_live")
    lobo = eval_lobo(NearestCentroid, X, y)
    loso, per = eval_loso(NearestCentroid, X, y, sess)
    ver = verification(X, y, sess, fam, "cross", True, boot=500)
    print(f"{len(y)} bursts, {len(np.unique(y))} sensors")
    print(f"nearest centroid LOBO {lobo[False][0]}/{lobo[False][1]}, LOSO "
          f"{loso[False][0]}/{loso[False][1]} (gated {loso[True][0]}/{loso[True][1]}); "
          f"verification across sessions, same family: EER {ver['eer'] * 100:.1f}%")
    return {"n_bursts": int(len(y)), "lobo": lobo, "loso": loso,
            "loso_per_sensor": per, "eer_cross_family": ver["eer"]}


# ----------------------------------------------------------- main
def jsonable(o):
    if isinstance(o, dict):
        return {str(k) if not isinstance(k, (bool, np.bool_)) else ("gated" if k else "flat"):
                jsonable(v) for k, v in o.items() if k not in ("far", "tpr")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer, np.bool_)):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def main():
    if not os.path.exists(FEATURES):
        sys.exit(f"missing {FEATURES}; run run_analysis.py first")
    a = part_a()
    b = part_b()
    c = part_c()
    d = part_d()
    res = {"importance": a, "verification": {f"{k}|{'family' if sf else 'all'}": v
                                             for (k, sf), v in b.items()},
           "identification": c, "sensitivity_live_labels": d}
    json.dump(jsonable(res), open(OUT_JSON, "w"), indent=1)
    print(f"\nresults -> {OUT_JSON}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    imp = a["importance"]
    order = sorted(imp, key=lambda k: -imp[k])
    a1.bar(order, [imp[k] * 100 for k in order], color="C0", edgecolor="k")
    a1.set(ylabel="Gini importance [%]", title="random forest: which features carry identity")
    a1.tick_params(axis="x", rotation=30)
    a1.grid(alpha=0.3, axis="y")
    for (kind, sf), r in b.items():
        a2.plot(r["far"] * 100, r["tpr"] * 100, "-" if sf else ":",
                color="C2" if kind == "same" else "C3",
                label=f"{'same session' if kind == 'same' else 'other session'}, "
                      f"{'same-family' if sf else 'all'} impostors (EER {r['eer'] * 100:.1f}%)")
    a2.set(xlabel="false accept rate [%]", ylabel="true accept rate [%]",
           title="verification ROC (CFO, deviation, chip rate)", xlim=(0, 40))
    a2.grid(alpha=0.3)
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = os.path.join(REPO, "results", "analysis", "classify.png")
    fig.savefig(out, dpi=120)
    print(f"plot -> {out}")


if __name__ == "__main__":
    main()
