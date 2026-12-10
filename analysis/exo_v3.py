"""Exoskeleton decoding, round 3. All protocols leave the test person out of training AND selection.

A  Pre-declared ensemble: average the votes of ALL 96 configs from exo_deep.py (no picking the best
   -> no selection bias, so no nesting needed). Question: "is the exo on in this trial?"
B  Paired comparison within temperature: for each person x task x temperature there are exactly two
   trials, one with and one without the exo (by design). Question: "which of these two is the exo
   trial?" Uses the ensemble scores from A. Also at session level (MH+TR pooled).
C  Pairwise difference model: train on within-pair feature DIFFERENCES from 4 people, test on the 5th.
D  Sign-vote rule learned on 4 people: for each feature, direction of the exo effect in training
   people; score = sum of signed z-features. Applied to pairs.
Significance: exact binomial vs 50% chance, and a within-person label-permutation test for A.
"""
import os, sys, warnings, itertools
import numpy as np, pandas as pd
from scipy.stats import binomtest
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exo_deep as ed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

RNG = np.random.default_rng(11)
df = pd.read_csv(os.path.join(HERE, "exo_deep_features.csv"))
people = sorted(df.pid.unique())
cfgs = list(itertools.product(ed.SCALES, ed.SETS, ed.NORMS, ed.MODELS))
trial_meta = df[df.scale == "trial"][["trial", "pid", "task", "tr", "exo", "heat", "wc"]].drop_duplicates("trial").set_index("trial")


def lopo_trial_votes(labels=None):
    """Return trial x cfg matrix of vote fractions from plain LOPO (every cfg)."""
    cols = {}
    for c in cfgs:
        d = df[df.scale == c[0]].reset_index(drop=True)
        X = ed.prep(d, ed.SETS[c[1]], c[2])
        y = d.exo.values if labels is None else d.trial.map(labels).values
        pr = np.zeros(len(d))
        for p in people:
            te = (d.pid == p).values
            pr[te] = ed.fit_pred(X[~te], y[~te], X[te], c[3])
        cols[c] = d.assign(p=pr).groupby("trial").p.mean()
    return pd.DataFrame(cols)


def binom(k, n):
    return binomtest(int(k), int(n), 0.5, alternative="greater").pvalue


out = []
P = lambda *a: (print(*a, flush=True), out.append(" ".join(str(x) for x in a)))

# ---------------- A: pre-declared ensemble --------------------------------
V = lopo_trial_votes()
score = V.mean(axis=1)  # ensemble score per trial (mean over available cfgs)
T = trial_meta.join(score.rename("score"))
T["pred"] = (T.score >= 0.5).astype(int)
kA = int((T.pred == T.exo).sum()); nA = len(T)
P("A ensemble of all 96 configs, single-trial decision: %d/%d = %.3f (binomial p=%.4f)" % (kA, nA, kA / nA, binom(kA, nA)))
# per-person balanced assignment (design: 2 of 4 sessions are exo) - session score = mean of its trials
S = T.groupby(["pid", "wc"]).agg(score=("score", "mean"), exo=("exo", "first")).reset_index()
S["rank"] = S.groupby("pid").score.rank(ascending=False, method="first")
S["pred"] = (S["rank"] <= 2).astype(int)
kC = int((S.pred == S.exo).sum())
P("A' balanced assignment per person (top-2 of 4 sessions = exo): %d/%d sessions = %.3f" % (kC, len(S), kC / len(S)))

# ---------------- B: paired within temperature ----------------------------
def paired(T, key):
    res = []
    for k, g in T.groupby(key):
        if g.exo.nunique() < 2:
            continue
        on = g[g.exo == 1].score.mean(); off = g[g.exo == 0].score.mean()
        res.append(dict(zip(key, k), correct=int(on > off), tie=int(on == off)))
    return pd.DataFrame(res)

BT = paired(T, ["pid", "task", "heat"])
kB = BT.correct.sum(); nB = len(BT)
P("B paired, trial pairs (person x task x temperature): %d/%d = %.3f (binomial p=%.4f; ties=%d)" % (kB, nB, kB / nB, binom(kB, nB), BT.tie.sum()))
BS = paired(T, ["pid", "heat"])
kBs = BS.correct.sum(); nBs = len(BS)
P("B paired, session pairs (person x temperature, MH+TR pooled): %d/%d = %.3f (binomial p=%.4f)" % (kBs, nBs, kBs / nBs, binom(kBs, nBs)))
for t in ["MH", "TR"]:
    b = BT[BT.task == t]
    P("   pairs in %s: %d/%d = %.3f" % (t, b.correct.sum(), len(b), b.correct.mean()))

# ---------------- C: pairwise-difference model -----------------------------
tr = df[df.scale == "trial"].reset_index(drop=True)
feats = ed.SETS["all"]
Z = tr[feats].groupby([tr.pid, tr.tr]).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))
Z = pd.concat([tr[["pid", "task", "heat", "exo"]], Z], axis=1)
pairs = []
for (p, t, h), g in Z.groupby(["pid", "task", "heat"]):
    if g.exo.nunique() < 2:
        continue
    on = g[g.exo == 1][feats].values[0]; off = g[g.exo == 0][feats].values[0]
    pairs.append((p, t, h, on - off))
resC, resD = [], []
for outer in people:
    trn = [x for x in pairs if x[0] != outer]; tst = [x for x in pairs if x[0] == outer]
    Xtr = np.vstack([x[3] for x in trn] + [-x[3] for x in trn]); ytr = np.r_[np.ones(len(trn)), np.zeros(len(trn))]
    m = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(C=0.1, max_iter=3000, fit_intercept=False))
    m.fit(Xtr, ytr)
    # D: sign-vote using training-people mean differences
    diffs = np.vstack([x[3] for x in trn]); sign = np.sign(np.nanmean(diffs, 0))
    for x in tst:
        # randomise presentation order so the model cannot exploit position
        flip = RNG.random() < 0.5
        v = -x[3] if flip else x[3]
        pr = m.predict(np.nan_to_num(v[None]))[0]
        resC.append(int(pr == (0 if flip else 1)))
        s = np.nansum(sign * x[3])
        resD.append(int(s > 0))
kCm = sum(resC); kD = sum(resD); nC = len(resC)
P("C pairwise-difference logistic model (LOPO): %d/%d = %.3f (binomial p=%.4f)" % (kCm, nC, kCm / nC, binom(kCm, nC)))
P("D sign-vote rule learned on other 4 people (LOPO): %d/%d = %.3f (binomial p=%.4f)" % (kD, nC, kD / nC, binom(kD, nC)))

# ---------------- permutation check for B (the headline paired result) -----
# shuffle exo labels within each person x task x temperature pair (i.e. swap which member is 'exo'),
# re-run the whole ensemble LOPO; how often is paired accuracy >= observed?
NPERM = int(os.environ.get("NPERM", "20"))
ge = 0
for i in range(NPERM):  # set NPERM=0 to skip (each perm re-runs 96 configs)
    lab = {}
    for (p, t, h), g in trial_meta.groupby(["pid", "task", "heat"]):
        v = g.exo.values.copy()
        if len(v) == 2 and RNG.random() < 0.5:
            v = v[::-1]
        lab.update(dict(zip(g.index, v)))
    Vp = lopo_trial_votes(lab)
    Tp = trial_meta.copy(); Tp["exo"] = Tp.index.map(lab); Tp = Tp.join(Vp.mean(axis=1).rename("score"))
    bp = paired(Tp, ["pid", "task", "heat"]).correct.mean()
    ge += bp >= kB / nB
    print("perm", i, round(bp, 3), flush=True)
if NPERM: P("Permutation p for B (label swaps within pairs, full LOPO re-run, %d perms): %.3f" % (NPERM, (ge + 1) / (NPERM + 1)))

T.to_csv(os.path.join(HERE, "exo_v3_trial_scores.csv"))
open(os.path.join(HERE, "exo_v3_summary.txt"), "w").write("\n".join(out))
