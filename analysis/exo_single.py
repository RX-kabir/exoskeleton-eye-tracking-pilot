"""Single-recording exo ON/OFF. Each test recording gets its own label; no pairing at test time.
Reference for normalisation = the same person's other recordings of that task (unlabelled calibration).
Leave-one-person-out: test person never in training."""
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
FEATS = ed.SETS["all"]

def znorm(norm, loo):
    keys = ["pid", "tr"] if norm == "person_task" else ["pid"]
    Z = pd.DataFrame(index=tr.index, columns=FEATS, dtype=float)
    for _, g in tr.groupby(keys):
        for i in g.index:
            ref = g.drop(index=i) if loo else g      # loo: reference excludes the recording itself
            Z.loc[i] = (tr.loc[i, FEATS].astype(float) - ref[FEATS].mean()) / (ref[FEATS].std() + 1e-9)
    return Z.astype(float)

def run(norm, loo, C=0.1, model="pair", labels=None):
    Z = znorm(norm, loo); y = tr.exo.values if labels is None else labels
    pred = np.zeros(len(tr), int)
    for outer in people:
        te = (tr.pid == outer).values
        if model == "pair":   # learn direction from within-pair differences of training people
            D = []
            for (p, t, h), g in tr[~te].assign(y=y[~te]).groupby(["pid", "tr", "heat"]):
                if g.y.nunique() == 2:
                    D.append(Z.loc[g[g.y == 1].index[0]].values - Z.loc[g[g.y == 0].index[0]].values)
            D = np.nan_to_num(np.vstack(D))
            m = LogisticRegression(C=C, max_iter=5000, fit_intercept=False).fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
            pred[te] = (np.nan_to_num(Z[te].values) @ m.coef_[0] > 0).astype(int)
        else:                 # ordinary pointwise logistic regression
            m = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
            m.fit(Z[~te], y[~te]); pred[te] = m.predict(Z[te])
    return pred

y = tr.exo.values
res = []
for model in ["pair", "pointwise"]:
    for norm in ["person_task", "person"]:
        for loo in [False, True]:
            for C in [0.03, 0.1, 0.3, 1]:
                p = run(norm, loo, C, model)
                res.append(dict(model=model, norm=norm, ref_excludes_self=loo, C=C, correct=int((p == y).sum()), n=len(y), acc=round((p == y).mean(), 3)))
R = pd.DataFrame(res); print(R.to_string(index=False))
R.to_csv(os.path.join(HERE, "exo_single_results.csv"), index=False)
best = dict(model="pair", norm="person_task", loo=True, C=0.1)
p = run(best["norm"], best["loo"], best["C"], best["model"])
k = int((p == y).sum())
print("\nPRE-DECLARED (pair weights, person_task, reference excludes self, C=0.1): %d/%d = %.3f, CI %s" % (k, len(y), k / len(y), binomtest(k, len(y)).proportion_ci()))
t = tr.assign(ok=(p == y)); print(t.groupby("pid").ok.agg(["sum", "count"]).T.to_string()); print(t.groupby("task").ok.agg(["sum", "count"]).T.to_string())
rng = np.random.default_rng(5); ge = 0; N = 500
for i in range(N):
    lab = y.copy()
    for _, g in tr.groupby(["pid", "tr", "heat"]):
        if len(g) == 2 and rng.random() < .5: lab[g.index] = lab[g.index][::-1]
    ge += (run(best["norm"], best["loo"], best["C"], best["model"], lab) == lab).mean() >= k / len(y)
print("permutation p (%d perms) = %.4f" % (N, (ge + 1) / (N + 1)))
