"""Deep dive, legitimate protocol only.
 * Richer features (per-eye, eyelid-pupil coupling, blink structure, spectra) at 4 time scales
 * label-free normalisation options (within person; within person x task)
 * NESTED leave-one-person-out: the (scale, features, normalisation, model) used for each outer person
   is chosen using ONLY the other 4 people (inner LOPO). Outer person is never touched during selection.
"""
import os, sys, glob, warnings, itertools, pickle
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_analysis as ra
import exo_classifier as ec
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC

FS = 200
SCALES = {"5s": (5.0, 2.5), "10s": (10.0, 5.0), "20s": (20.0, 10.0), "trial": (None, None)}


def feats(L, R, EL, ER, pdm, asym, ea, blink, bad, ea_ref):
    ok = ~np.isnan(pdm)
    if ok.sum() < 0.4 * len(pdm) or ok.sum() < 200:
        return None
    v = pdm[ok]
    t = np.arange(len(pdm))[ok] / FS
    d = dict(pd_mean=v.mean(), pd_med=np.median(v), pd_sd=v.std(), pd_cv=v.std() / v.mean(),
             pd_p10=np.percentile(v, 10), pd_p90=np.percentile(v, 90), pd_skew=skew(v), pd_kurt=kurtosis(v),
             pd_slope=np.polyfit(t, v, 1)[0], pd_speed=np.mean(np.abs(np.diff(v))) * FS, pd_asym=np.nanmean(asym),
             pdL=np.nanmean(np.where(bad, np.nan, L)), pdR=np.nanmean(np.where(bad, np.nan, R)))
    d["pd_LminusR"] = d["pdL"] - d["pdR"]
    x = np.interp(np.arange(len(pdm)), np.arange(len(pdm))[ok], v)
    for n, b in zip(["pd_vlf", "pd_lf", "pd_mf", "pd_hf"], ec.bands(x - x.mean())):
        d[n] = b
    d.update(ea_mean=ea.mean(), ea_sd=ea.std(), ea_p10=np.percentile(ea, 10), ea_p90=np.percentile(ea, 90),
             ea_skew=skew(ea), ea_L=EL.mean(), ea_R=ER.mean(), ea_LminusR=EL.mean() - ER.mean(),
             pd_ea_corr=np.corrcoef(x, ea)[0, 1], pd_over_ea=v.mean() / ea[ok].mean())
    on = np.flatnonzero(np.diff(blink.astype(int)) == 1)
    off = np.flatnonzero(np.diff(blink.astype(int)) == -1)
    nb = len(on)
    dur = len(ea) / FS
    ibi = np.diff(on) / FS if nb > 2 else np.array([np.nan])
    d.update(blink_rate=nb / dur * 60, perclos=np.mean(ea < 0.5 * ea_ref), blink_frac=blink.mean(),
             ibi_cv=np.nanstd(ibi) / (np.nanmean(ibi) + 1e-9) if nb > 2 else np.nan, loss=bad.mean())
    return d


def build():
    rows = []
    for f in ra.data_files():
        pid = os.path.basename(f)[:3]
        sheets = ra.load_sheets(f)
        ea_ref = np.median(np.concatenate(
            [((d["eyelid aperture left [mm]"] + d["eyelid aperture right [mm]"]) / 2).values for d in sheets.values()]))
        seen = set()
        for s, d in sheets.items():
            key = (len(d), str(d["timestamp [ns]"].iloc[0]))
            if key in seen:
                continue
            seen.add(key)
            wc, task = s.split("-")
            exo, heat = ra.MAP[wc]
            g, o, ea, missing = ra.clean_trial(d)
            _, pdm, asym, _, blink, bad = ra.trial_signals(d, ea_ref)
            n = len(ea)
            for sc, (w, st) in SCALES.items():
                if w is None:
                    spans = [(0, n)]
                else:
                    spans = [(a, a + int(w * FS)) for a in range(0, n - int(w * FS) + 1, int(st * FS))]
                for a, b in spans:
                    sl = slice(a, b)
                    ft = feats(o["L"][sl], o["R"][sl], o["EL"][sl], o["ER"][sl], pdm[sl], asym[sl], ea[sl], blink[sl], bad[sl], ea_ref)
                    if ft is None:
                        continue
                    ft.update(pid=pid, trial=f"{pid}-{s}", task=task, tr=int(task == "TR"), exo=exo, heat=heat, wc=wc, scale=sc)
                    rows.append(ft)
    return pd.DataFrame(rows)


PUP = ["pd_mean", "pd_med", "pd_sd", "pd_cv", "pd_p10", "pd_p90", "pd_skew", "pd_kurt", "pd_slope", "pd_speed", "pd_asym",
       "pdL", "pdR", "pd_LminusR", "pd_vlf", "pd_lf", "pd_mf", "pd_hf"]
LID = ["ea_mean", "ea_sd", "ea_p10", "ea_p90", "ea_skew", "ea_L", "ea_R", "ea_LminusR", "blink_rate", "perclos", "blink_frac", "ibi_cv"]
COUP = ["pd_ea_corr", "pd_over_ea"]
SETS = {"pupil": PUP, "eyelid": LID, "all": PUP + LID + COUP}
MODELS = {
    "LogReg": lambda: LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000),
    "LogRegL1": lambda: LogisticRegression(C=0.3, penalty="l1", solver="liblinear", class_weight="balanced"),
    "SVM": lambda: SVC(C=1.0, class_weight="balanced"),
    "ExtraTrees": lambda: ExtraTreesClassifier(150, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1),
}
NORMS = ["person", "person_task"]


def prep(d, feats_, norm):
    X = d[feats_].copy()
    keys = [d.pid] if norm == "person" else [d.pid, d.tr]
    X = X.groupby(keys).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))
    X["tr"] = d.tr.values
    return X


def fit_pred(Xtr, ytr, Xte, mn):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MODELS[mn]())
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def trial_acc(d, pred):
    t = d.assign(p=pred).groupby("trial").agg(y=("exo", "first"), v=("p", "mean"))
    return ((t.v >= .5).astype(int) == t.y).mean(), len(t)


def main():
    cache = os.path.join(HERE, "exo_deep_features.csv")
    df = pd.read_csv(cache) if os.path.exists(cache) else build()
    df.to_csv(cache, index=False)
    print(df.groupby("scale").agg(n=("trial", "size"), trials=("trial", "nunique")).to_string())
    cfgs = list(itertools.product(SCALES, SETS, NORMS, MODELS))
    people = sorted(df.pid.unique())
    # prepare per-(scale,set,norm) matrices once; normalisation uses only that person's own unlabeled data
    P = {}
    for sc in SCALES:
        d = df[df.scale == sc].reset_index(drop=True)
        for fs, fl in SETS.items():
            for nm in NORMS:
                P[(sc, fs, nm)] = (d, prep(d, fl, nm))
    # inner-loop table: acc of each cfg for each (outer, inner) pair; outer prediction table
    chosen, outer_rows, nonnested = [], [], []
    full = {}
    for c in cfgs:
        d, X = P[c[:3]]
        y = d.exo.values
        pred_lopo = np.zeros(len(d), int)
        for p in people:
            te = (d.pid == p).values
            pred_lopo[te] = fit_pred(X[~te], y[~te], X[te], c[3])
        full[c] = (d, pred_lopo)
    # plain LOPO table (all cfgs) for transparency
    tab = []
    for c, (d, pr) in full.items():
        a, n = trial_acc(d, pr)
        tab.append(dict(scale=c[0], feats=c[1], norm=c[2], model=c[3], trial_acc=round(a, 3), n=n))
    tab = pd.DataFrame(tab).sort_values("trial_acc", ascending=False)
    tab.to_csv(os.path.join(HERE, "exo_deep_all_configs.csv"), index=False)
    print("\nTop 10 configs (NOT nested; optimistic):\n", tab.head(10).to_string(index=False))
    print("median over all %d configs: %.3f" % (len(tab), tab.trial_acc.median()))

    # nested selection
    correct = 0
    total = 0
    per_person = {}
    for outer in people:
        inner_people = [p for p in people if p != outer]
        best, best_score = None, -1
        for c in cfgs:
            d, X = P[c[:3]]
            y = d.exo.values
            pr = np.zeros(len(d), int)
            mask_in = (d.pid != outer).values
            for p in inner_people:
                te = (d.pid == p).values
                trn = mask_in & ~te
                pr[te] = fit_pred(X[trn], y[trn], X[te], c[3])
            di = d[mask_in]
            a, _ = trial_acc(di, pr[mask_in])
            if a > best_score:
                best, best_score = c, a
        d, X = P[best[:3]]
        y = d.exo.values
        te = (d.pid == outer).values
        pr = fit_pred(X[~te], y[~te], X[te], best[3])
        a, n = trial_acc(d[te], pr)
        correct += a * n
        total += n
        per_person[outer] = (round(a, 2), n, best, round(best_score, 3))
        print(outer, "outer trial acc %.2f (%d trials) | chosen on inner data:" % (a, n), best, "inner %.3f" % best_score, flush=True)
    print("\nNESTED leave-one-person-out trial accuracy: %.3f  (%d/%d trials)" % (correct / total, round(correct), total))


if __name__ == "__main__":
    main()
