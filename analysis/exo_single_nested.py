"""Fully nested version of exo_single.py: for each outer person, the variant (model, norm, reference, C)
is chosen using ONLY the other 4 people (inner leave-one-person-out). Outer person untouched."""
import os, sys, warnings, itertools
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "exo_single.py"), encoding="utf8").read().split("y = tr.exo.values\nres = []")[0]
exec(src)
from sklearn.linear_model import LogisticRegression
y = tr.exo.values
variants = list(itertools.product(["pair", "pointwise"], ["person_task", "person"], [False, True], [0.03, 0.1, 0.3, 1]))
Zc = {(n, l): znorm(n, l) for n in ["person_task", "person"] for l in [False, True]}

def predict(model, norm, loo, C, train_people, test_person):
    Z = Zc[(norm, loo)]; trm = tr.pid.isin(train_people).values; te = (tr.pid == test_person).values
    if model == "pair":
        D = []
        for _, g in tr[trm].groupby(["pid", "tr", "heat"]):
            if g.exo.nunique() == 2:
                D.append(Z.loc[g[g.exo == 1].index[0]].values - Z.loc[g[g.exo == 0].index[0]].values)
        D = np.nan_to_num(np.vstack(D))
        m = LogisticRegression(C=C, max_iter=5000, fit_intercept=False).fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
        return (np.nan_to_num(Z[te].values) @ m.coef_[0] > 0).astype(int), te
    m = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    m.fit(Z[trm], y[trm]); return m.predict(Z[te]), te

people = sorted(tr.pid.unique()); tot = 0; n = 0
for outer in people:
    inner = [p for p in people if p != outer]
    scores = []
    for v in variants:
        c = 0; k = 0
        for ip in inner:
            pr, te = predict(*v, [p for p in inner if p != ip], ip)
            c += (pr == y[te]).sum(); k += te.sum()
        scores.append(c / k)
    best = variants[int(np.argmax(scores))]
    pr, te = predict(*best, inner, outer)
    tot += (pr == y[te]).sum(); n += te.sum()
    print(outer, best, "inner %.3f" % max(scores), "outer %d/%d" % ((pr == y[te]).sum(), te.sum()), flush=True)
print("NESTED single-recording accuracy: %d/%d = %.3f" % (tot, n, tot / n))
