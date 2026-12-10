"""4-condition (WC1-4) and heat-only tests, using the SAME fixed setup as the exo classifier
(pointwise logistic regression, person x task z-score, reference includes self, C=0.3). No tuning."""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import binomtest
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import exo_deep as ed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
tr = pd.read_csv(os.path.join(HERE, "exo_deep_features.csv"))
tr = tr[tr.scale == "trial"].reset_index(drop=True)
people = sorted(tr.pid.unique()); F = ed.SETS["all"]
Z = tr[F].astype(float).groupby([tr.pid, tr.tr]).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))

def lopo(y, C=0.3):
    pred = np.empty(len(tr), dtype=object)
    for p in people:
        te = (tr.pid == p).values
        m = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        m.fit(Z[~te], y[~te]); pred[te] = m.predict(Z[te])
    return pred

def perm(y, k, N=1000, seed=1):  # shuffle labels within each person x task
    rng = np.random.default_rng(seed); ge = 0
    for _ in range(N):
        lab = y.copy()
        for _, g in tr.groupby(["pid", "tr"]): lab[g.index] = rng.permutation(lab[g.index])
        ge += (lopo(lab) == lab).sum() >= k
    return (ge + 1) / (N + 1)

out = {}
for name, y, chance in [("exo ON/OFF", tr.exo.values, .5), ("heat 22/31", tr.heat.values, .5), ("4 conditions", tr.wc.values, .25)]:
    p = lopo(y); k = int((p == y).sum()); ci = binomtest(k, len(y), chance).proportion_ci()
    pv = perm(y, k)
    print(f"\n== {name}: {k}/{len(y)} = {k/len(y):.3f}  (chance {chance:.0%})  95% CI {ci.low:.2f}-{ci.high:.2f}  permutation p = {pv:.4f}")
    labs = sorted(set(y)); print("rows=true, cols=pred", labs); print(confusion_matrix(y.astype(str), p.astype(str), labels=[str(l) for l in labs]))
    out[name] = p
# combined: exo model x heat model -> condition
pe, ph = out["exo ON/OFF"].astype(int), out["heat 22/31"].astype(int)
inv = {v: k for k, v in ed.ra.MAP.items()} if hasattr(ed, "ra") else None
import run_analysis as ra; inv = {v: k for k, v in ra.MAP.items()}
comb = np.array([inv[(a, b)] for a, b in zip(pe, ph)])
print("\n== 4 conditions via (exo model + heat model): %d/40" % (comb == tr.wc.values).sum())
