#!/usr/bin/env python3
"""
Task - supervised baselines on the hand-crafted features, evaluated HONESTLY.

A self-contained random forest (numpy only; sklearn has no wheels for the
system Python here). Two parts:

  PART A - closed-set classifier + feature importance
    Which features actually carry the sensor identity? Leave-one-burst-out
    accuracy on sensors heard >= 2 times, plus Gini importances. A second run
    adds SNR and duration to SHOW they leak (channel/message, not hardware).

  PART B - verification (the realistic, open-set threat)
    "Are these two bursts the same sensor?" - a distance question that works
    for sensors never seen in training, unlike a classifier. ROC + equal error
    rate (EER) for:
      * same-session pairs  (optimistic - same temperature, position, minutes apart)
      * cross-session pairs (the real across-day test, from repeat sensors)
    Scored by standardised Euclidean distance on CFO+deviation. (A learned
    verifier isn't used: Part A shows the forest only matches the simple
    distance, so on 2 features with this little data it would not help.)

  PART C - recommended classifier (standardised NEAREST CENTROID on cfo+dev)
    Won a 10-model benchmark. Scored leave-one-burst-out and
    leave-one-SESSION-out (across-day), flat and gated by decoded protocol,
    with 1-NN alongside for reference.

  python3 analysis_classify.py
Reads results/analysis/all/features.csv ; writes classify.png + prints a report.
"""
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(0)
PHYS = ["cfo_hz", "deviation_hz", "obw_hz", "rise_us", "drift_hz"]  # hardware
LEAK = ["snr_db", "dur_us"]                                         # confounds


# ----------------------------------------------------------- tiny random forest
class Tree:
    def __init__(self, max_depth=8, min_leaf=1, n_feat=None):
        self.max_depth, self.min_leaf, self.n_feat = max_depth, min_leaf, n_feat
        self.imp = None

    def fit(self, X, y, classes):
        self.classes = classes
        self.imp = np.zeros(X.shape[1])
        self.root = self._grow(X, y, 0)
        return self

    def _gini(self, y):
        _, c = np.unique(y, return_counts=True)
        p = c / c.sum()
        return 1 - (p ** 2).sum()

    def _grow(self, X, y, depth):
        if depth >= self.max_depth or len(y) <= self.min_leaf or len(set(y)) == 1:
            return self._leaf(y)
        n, m = X.shape
        feats = RNG.choice(m, self.n_feat or m, replace=False)
        best = None
        g0 = self._gini(y)
        for f in feats:
            xs = np.unique(X[:, f])
            if len(xs) < 2:
                continue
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
        return {"f": f, "thr": thr,
                "L": self._grow(X[L], y[L], depth + 1),
                "R": self._grow(X[~L], y[~L], depth + 1)}

    def _leaf(self, y):
        vals, c = np.unique(y, return_counts=True)
        p = np.zeros(len(self.classes))
        for v, cnt in zip(vals, c):
            p[v] = cnt
        return {"leaf": p / p.sum()}

    def predict_proba(self, X):
        return np.array([self._one(x, self.root) for x in X])

    def _one(self, x, node):
        while "leaf" not in node:
            node = node["L"] if x[node["f"]] <= node["thr"] else node["R"]
        return node["leaf"]


class Forest:
    def __init__(self, n_trees=200, max_depth=8, min_leaf=1):
        self.n_trees, self.max_depth, self.min_leaf = n_trees, max_depth, min_leaf

    def fit(self, X, y):
        self.classes = np.unique(y)
        ymap = {c: i for i, c in enumerate(self.classes)}
        yi = np.array([ymap[v] for v in y])
        nf = max(1, int(np.sqrt(X.shape[1])))
        self.trees, imp = [], np.zeros(X.shape[1])
        for _ in range(self.n_trees):
            b = RNG.integers(0, len(X), len(X))        # bootstrap
            t = Tree(self.max_depth, self.min_leaf, nf).fit(
                X[b], yi[b], range(len(self.classes)))
            self.trees.append(t)
            imp += t.imp
        self.importances = imp / (imp.sum() + 1e-12)
        return self

    def predict(self, X):
        p = sum(t.predict_proba(X) for t in self.trees)
        return self.classes[p.argmax(1)]


# ----------------------------------------------------------- data
def load(path, cols):
    rows = [r for r in csv.DictReader(open(path)) if r["label"]]
    X, y, sess = [], [], []
    for r in rows:
        try:
            v = [float(r[c]) for c in cols]
        except ValueError:
            continue
        v = [0.0 if np.isnan(z) else z for z in v]
        X.append(v)
        y.append(r["label"])
        sess.append(r["file"].split("/")[0])        # session folder
    return np.array(X), np.array(y), np.array(sess)


def standardize(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    return (X - mu) / sd


# ----------------------------------------------------------- part A
def leave_one_burst_out(X, y, cols):
    """Accuracy on bursts of sensors heard >= 2 times (train has the rest)."""
    counts = {u: (y == u).sum() for u in set(y)}
    idx = [i for i in range(len(y)) if counts[y[i]] >= 2]
    ok = 0
    for i in idx:
        mask = np.ones(len(y), bool)
        mask[i] = False
        f = Forest(n_trees=120).fit(X[mask], y[mask])
        if f.predict(X[i:i + 1])[0] == y[i]:
            ok += 1
    return ok / len(idx), len(idx)


def part_a(path):
    print("=" * 66, "\nPART A - closed-set random forest + feature importance\n")
    Xp, y, sess = load(path, PHYS)
    acc, n = leave_one_burst_out(standardize(Xp), y, PHYS)
    print(f"physical features {PHYS}")
    print(f"  leave-one-burst-out accuracy: {acc*100:.0f}% of {n} bursts "
          "(sensors heard >= 2x)")
    imp = Forest(n_trees=300).fit(standardize(Xp), y).importances
    for c, v in sorted(zip(PHYS, imp), key=lambda t: -t[1]):
        print(f"    {c:14s} {v*100:5.1f}%")
    # leakage demonstration
    Xl, y2, _ = load(path, PHYS + LEAK)
    impl = Forest(n_trees=300).fit(standardize(Xl), y2).importances
    print(f"\n  with SNR+duration added (CONFOUND check - these are channel/"
          "message,\n  not hardware; if they rank high the model is cheating):")
    for c, v in sorted(zip(PHYS + LEAK, impl), key=lambda t: -t[1]):
        flag = "  <- confound" if c in LEAK else ""
        print(f"    {c:14s} {v*100:5.1f}%{flag}")
    return imp


# ----------------------------------------------------------- part B
def pair_eer(dist, same):
    """EER and ROC arrays from pair distances + same/different labels."""
    order = np.argsort(dist)
    d, s = dist[order], same[order]
    P, N = s.sum(), (~s).sum()
    if P == 0 or N == 0:
        return None
    tp = np.cumsum(s)                      # genuine accepted as threshold rises
    fp = np.cumsum(~s)
    tpr = tp / P                           # = 1 - FRR
    fpr = fp / N                           # = FAR
    frr = 1 - tpr
    eer_i = np.argmin(np.abs(fpr - frr))
    return {"eer": (fpr[eer_i] + frr[eer_i]) / 2, "far": fpr, "tpr": tpr,
            "thr": d[eer_i]}


def make_pairs(Xz, y, sess, kind):
    """All burst pairs of a given kind -> (distance, is_same)."""
    d, same = [], []
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            cross = sess[i] != sess[j]
            if kind == "same" and cross:
                continue
            if kind == "cross" and not cross:
                continue
            d.append(np.linalg.norm(Xz[i] - Xz[j]))
            same.append(y[i] == y[j])
    return np.array(d), np.array(same, bool)


def part_b(path):
    print("\n" + "=" * 66,
          "\nPART B - verification (open-set): same sensor or not?\n")
    feats = ["cfo_hz", "deviation_hz"]
    X, y, sess = load(path, feats)
    Xz = standardize(X)
    out = {}
    print(f"features {feats}; distance = standardised Euclidean")
    print(f"{'pair set':16s} {'genuine':>8s} {'impostor':>9s} {'EER':>7s}")
    for kind, name in (("all", "all pairs"), ("same", "same-session"),
                       ("cross", "cross-session")):
        d, s = make_pairs(Xz, y, sess, kind)
        r = pair_eer(d, s)
        if r is None:
            print(f"{name:16s}   (no genuine cross-session pairs)")
            continue
        out[kind] = r
        print(f"{name:16s} {int(s.sum()):>8d} {int((~s).sum()):>9d} "
              f"{r['eer']*100:>6.1f}%")
    print("\nEER = equal error rate: lower is a better/more dangerous "
          "fingerprint.\nThe cross-session row is the real 'recognise it a "
          "different day' test.")
    return out


# ----------------------------------------------------------- part C
CENTROID_FEATS = ["cfo_hz", "deviation_hz"]


class NearestCentroid:
    """Standardised nearest-centroid classifier: one mean point per sensor.

    Chosen by a 10-model x 5-feature-set benchmark (sklearn, 2026-11-22):
    on cfo+deviation it tied/beat 1-NN, LDA, SVM, logistic regression,
    random forest, extra trees and gradient boosting, both leave-one-burst-out
    and across sessions. More features or flexible models fit session quirks
    and lose across days. Scaling is fit on the TRAINING data only.
    """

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

    def predict(self, X):
        return self.classes[self.distances(X).argmin(1)]


class OneNN(NearestCentroid):
    """Reference: nearest single burst instead of nearest sensor mean."""

    def fit(self, X, y):
        super().fit(X, y)
        self.Z, self.y = (X - self.mu) / self.sd, y
        return self

    def predict(self, X):
        Z = (X - self.mu) / self.sd
        d = np.linalg.norm(Z[:, None, :] - self.Z[None], axis=2)
        return self.y[d.argmin(1)]


def protocol(label):
    return label.split(":")[0]


def _predict_one(model_cls, Xtr, ytr, x, lab, gate):
    """Predict one burst; with gate, only sensors of its decoded protocol
    compete (the attacker reads the protocol from the packet for free)."""
    if gate:
        m = np.array([protocol(v) == protocol(lab) for v in ytr])
        Xtr, ytr = Xtr[m], ytr[m]
    if len(ytr) == 0:
        return None
    if len(np.unique(ytr)) == 1:
        return ytr[0]
    return model_cls().fit(Xtr, ytr).predict(x[None])[0]


def eval_lobo(model_cls, X, y, gate):
    """Leave-one-burst-out, scored on sensors heard >= 2 times; the
    single-burst sensors stay in training as distractors."""
    counts = {u: (y == u).sum() for u in set(y)}
    idx = [i for i in range(len(y)) if counts[y[i]] >= 2]
    ok = 0
    for i in idx:
        m = np.ones(len(y), bool)
        m[i] = False
        ok += _predict_one(model_cls, X[m], y[m], X[i], y[i], gate) == y[i]
    return ok / len(idx), len(idx)


def eval_loso(model_cls, X, y, sess, gate):
    """Leave-one-SESSION-out: train only on other sessions, score bursts of
    sensors that were also heard in another session (across-day re-ID)."""
    ok = n = 0
    for s in np.unique(sess):
        tr = sess != s
        for i in np.where(~tr)[0]:
            if y[i] not in set(y[tr]):
                continue
            ok += _predict_one(model_cls, X[tr], y[tr], X[i], y[i], gate) == y[i]
            n += 1
    return (ok / n if n else float("nan")), n


def part_c(path):
    print("\n" + "=" * 66,
          "\nPART C - recommended classifier: standardised nearest centroid\n")
    X, y, sess = load(path, CENTROID_FEATS)
    print(f"features {CENTROID_FEATS}; 'gated' = compete only within the "
          "decoded protocol")
    print(f"{'model':16s} {'test':22s} {'n':>4s} {'flat':>7s} {'gated':>7s}")
    out = {}
    for name, cls in (("nearest centroid", NearestCentroid), ("1-NN", OneNN)):
        for test in ("leave-one-burst-out", "leave-one-session-out"):
            res = []
            for gate in (False, True):
                if test == "leave-one-burst-out":
                    acc, n = eval_lobo(cls, X, y, gate)
                else:
                    acc, n = eval_loso(cls, X, y, sess, gate)
                res.append(acc)
            out[(name, test)] = (n, *res)
            print(f"{name:16s} {test:22s} {n:>4d} {res[0]*100:>6.1f}% "
                  f"{res[1]*100:>6.1f}%")
    print("\nleave-one-session-out = the across-day test (only sensors heard "
          "in >1 session).\nThe centroid averages each sensor's bursts, so "
          "one noisy burst moves it less\nthan it moves 1-NN.")
    return out


# ----------------------------------------------------------- main
def main():
    path = os.path.join(REPO, "results", "analysis", "all", "features.csv")
    if not os.path.exists(path):
        sys.exit(f"missing {path}; run run_analysis.py first")
    imp = part_a(path)
    roc = part_b(path)
    part_c(path)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5))
    order = np.argsort(imp)[::-1]
    a1.bar([PHYS[i] for i in order], [imp[i] * 100 for i in order],
           color="C0", edgecolor="k")
    a1.set(ylabel="Gini importance [%]",
           title="random forest: which features carry identity")
    a1.tick_params(axis="x", rotation=30)
    a1.grid(alpha=0.3, axis="y")
    for kind, name, c in (("same", "same-session", "C2"),
                          ("cross", "cross-session (across-day)", "C3")):
        if kind in roc:
            r = roc[kind]
            a2.plot(r["far"] * 100, r["tpr"] * 100, "-", color=c,
                    label=f"{name}  (EER {r['eer']*100:.0f}%)")
    a2.plot([0, 100], [100, 0], "k:", lw=0.8, label="EER line")
    a2.set(xlabel="false accept rate [%]", ylabel="true accept rate [%]",
           title="verification ROC (same sensor or not?)")
    a2.grid(alpha=0.3)
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = os.path.join(REPO, "results", "analysis", "classify.png")
    fig.savefig(out, dpi=120)
    print(f"\nplot -> {out}")


if __name__ == "__main__":
    main()
