"""Robustness + permutation test for the pairwise-difference model (protocol C of exo_v3.py)."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import binomtest
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import exo_deep as ed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
df = pd.read_csv(os.path.join(HERE, "exo_deep_features.csv"))
tr = df[df.scale == "trial"].reset_index(drop=True)
people = sorted(tr.pid.unique())

def make_pairs(feats, norm="person_task"):
    keys = [tr.pid, tr.tr] if norm == "person_task" else [tr.pid]
    Z = tr[feats].groupby(keys).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)) if norm else tr[feats]
    Z = pd.concat([tr[["pid", "task", "heat", "exo"]], Z], axis=1)
    out = []
    for (p, t, h), g in Z.groupby(["pid", "task", "heat"]):
        if g.exo.nunique() == 2:
            out.append((p, t, h, g[g.exo == 1][feats].values[0] - g[g.exo == 0][feats].values[0]))
    return out

def run(pairs, C=0.1, signs=None):
    ok = []
    for outer in people:
        trn = [(x, s) for x, s in zip(pairs, signs) if x[0] != outer]
        tst = [(x, s) for x, s in zip(pairs, signs) if x[0] == outer]
        D = np.vstack([s * x[3] for x, s in trn])
        Xtr = np.vstack([D, -D]); ytr = np.r_[np.ones(len(D)), np.zeros(len(D))]
        m = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(C=C, max_iter=5000, fit_intercept=False)).fit(Xtr, ytr)
        for x, s in tst:
            ok.append((m.predict(np.nan_to_num(s * x[3])[None])[0] == 1, x[0], x[1]))
    return ok

def acc(ok): return np.mean([o[0] for o in ok])
base = make_pairs(ed.SETS["all"]); ones = [1] * len(base)
ok = run(base, 0.1, ones)
print("C=0.1 all features: %d/%d = %.3f" % (sum(o[0] for o in ok), len(ok), acc(ok)))
print("per person:", pd.DataFrame(ok, columns=["ok", "pid", "task"]).groupby("pid").ok.agg(["sum", "count"]).T.to_dict())
print("per task:", pd.DataFrame(ok, columns=["ok", "pid", "task"]).groupby("task").ok.agg(["sum", "count"]).T.to_dict())
print("\nSensitivity to regularisation C:")
for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]:
    print("  C=%-5s %.3f" % (C, acc(run(base, C, ones))))
print("\nFeature sets (C=0.1):")
for n, f in ed.SETS.items():
    for norm in ["person_task", "person", None]:
        print("  %-7s norm=%-11s %.3f" % (n, norm, acc(run(make_pairs(f, norm), 0.1, [1] * len(base)))))
rng = np.random.default_rng(3); N = 2000; obs = acc(ok); ge = 0
for i in range(N):
    s = list(rng.choice([-1, 1], len(base)))   # swap which trial of each pair is called 'exo'
    ge += acc(run(base, 0.1, s)) >= obs - 1e-12
print("\nPermutation test (swap exo/no-exo within pairs, %d perms): p = %.4f" % (N, (ge + 1) / (N + 1)))
print("Binomial 95%% CI for %d/%d:" % (sum(o[0] for o in ok), len(ok)), binomtest(int(sum(o[0] for o in ok)), len(ok)).proportion_ci())
# what drives it: mean coefficient over folds
m = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(C=0.1, max_iter=5000, fit_intercept=False))
D = np.vstack([x[3] for x in base]); m.fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
w = pd.Series(m[-1].coef_[0], index=ed.SETS["all"]).sort_values(key=abs, ascending=False)
print("\nTop weights (positive = higher with exo):\n", w.head(10).round(3).to_string())
