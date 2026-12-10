"""Person-specific protocol: leave-one-SESSION-out within each person (needs a short calibration with that
person in both states). Held-out session (MH+TR trials together) is never seen in training."""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exo_classifier as ec
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
warnings.filterwarnings("ignore")
df = pd.read_csv(os.path.join(ec.HERE, "exo_windows.csv"))
out = []
for fs_name, fs in ec.SETS.items():
    for mn in ec.MODELS:
        X = df[fs].groupby(df.pid).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))
        y = df.exo.values
        pred = np.full(len(df), -1)
        for p in df.pid.unique():
            for wc in df[df.pid == p].wc.unique():
                te = ((df.pid == p) & (df.wc == wc)).values
                tr = ((df.pid == p) & (df.wc != wc)).values
                m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), ec.MODELS[mn]())
                m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
        d = df.assign(pred=pred)
        t = d.groupby("trial").agg(y=("exo", "first"), v=("pred", "mean"))
        t["p"] = (t.v >= .5).astype(int)
        s = d.groupby(["pid", "wc"]).agg(y=("exo", "first"), v=("pred", "mean")); s["p"] = (s.v >= .5).astype(int)
        out.append(dict(features=fs_name, model=mn, window_acc=round((pred == y).mean(), 3),
                        trial_acc=round((t.y == t.p).mean(), 3), session_acc=round((s.y == s.p).mean(), 3), n_sessions=len(s)))
R = pd.DataFrame(out).sort_values("trial_acc", ascending=False)
R.to_csv(os.path.join(ec.HERE, "exo_within_person_results.csv"), index=False)
print(R.to_string(index=False)); print("median trial acc", R.trial_acc.median())
