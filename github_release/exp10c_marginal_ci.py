"""Marginal bootstrap intervals for the composition and chroma baselines.

These two intervals appear in Table 2 of the paper but were originally computed inline and never
written to results/. Every other number in the paper has a file behind it; these must too.
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from build_midi import prepared_notes
from probe_data import DROPPED, best_layer, load

B, LAYER = 4000, best_layer()
rng = np.random.default_rng(2021)
meta, X, _, tr, te = load(LAYER, with_random=False)
y = meta["func"].to_numpy(); kid = meta["key_id"].to_numpy().astype(int)
root = meta["root_pc"].to_numpy().astype(int)
sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
f = lambda t: LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(Xs[tr], t[tr]).predict(Xs)
rh, kh = f(root).astype(int), f(kid).astype(int)
d = ((root[tr] - kid[tr] // 2) % 12, kid[tr] % 2)
G = {(int(a), int(b)): g["y"].value_counts().idxmax()
     for (a, b), g in pd.DataFrame({"d": d[0], "m": d[1], "y": y[tr]}).groupby(["d", "m"])}
fb = pd.Series(y[tr]).value_counts().idxmax()
comp = np.array([G.get((int((r - k // 2) % 12), int(k % 2)), fb) for r, k in zip(rh, kh)])

LOC, GLB = 2.0, 8.0
def chroma(mv):
    n, _, _ = prepared_notes(mv)
    qb, du = n.qb.to_numpy(), n.duration_qb.to_numpy()
    pc = (n.midi.to_numpy() % 12).astype(int); N = len(n)
    own = np.zeros((N, 12), np.float32); own[np.arange(N), pc] = 1
    def w(ww):
        o = np.zeros((N, 12), np.float32); lo = hi = 0
        for i in range(N):
            t = qb[i]
            while lo < N and qb[lo] < t - ww: lo += 1
            while hi < N and qb[hi] <= t + ww: hi += 1
            np.add.at(o[i], pc[lo:hi], du[lo:hi])
        return o / np.maximum(o.sum(1, keepdims=True), 1e-9)
    return np.hstack([own, w(LOC), w(GLB)])

movs = sorted(meta.movement.unique())
keep = (pd.read_csv("aligned_all.csv")["func"] != DROPPED).to_numpy()
F = np.concatenate([chroma(m) for m in movs])[keep]
scc = StandardScaler().fit(F[tr])
chp = LogisticRegression(max_iter=1000, C=0.1, n_jobs=-1).fit(scc.transform(F[tr]), y[tr]).predict(scc.transform(F))

tmv = meta.loc[te, "movement"].to_numpy()
mvs = sorted(set(tmv)); by = {m: np.where(tmv == m)[0] for m in mvs}
out = {}
for name, p in [("composition g(r-hat, k-hat)", comp), ("chroma features (36-d, no model)", chp)]:
    c = (p[te] == y[te]).astype(float)
    bs = np.array([c[np.concatenate([by[m] for m in rng.choice(mvs, len(mvs), replace=True)])].mean()
                   for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"{name:<34} acc={c.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    out[name] = dict(acc=float(c.mean()), lo=float(lo), hi=float(hi))
json.dump({"layer": LAYER, "B": B, "marginal": out}, open("results/exp10c_marginal_ci.json", "w"), indent=2)
print("saved results/exp10c_marginal_ci.json")
