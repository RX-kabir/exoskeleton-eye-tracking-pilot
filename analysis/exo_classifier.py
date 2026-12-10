"""Exoskeleton ON/OFF classification from pupil + eyelid signals.
Protocol (fixed in advance, no tuning on test people):
  * leave-one-person-out (LOPO) over 5 people
  * features computed per 5 s window (2.5 s step); optional per-person z-scoring (label-free)
  * models with fixed, default-ish hyper-parameters; ALL results are reported, not just the best
  * trial-level decision = majority vote over that trial's windows
"""
import os, sys, glob, warnings
import numpy as np, pandas as pd
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_analysis as ra

FS, WIN, STEP = 200, 5.0, 2.5


def bands(x):
    f, p = welch(x, fs=FS, nperseg=min(len(x), 512))
    out = []
    for lo, hi in [(0.04, 0.15), (0.15, 0.5), (0.5, 1.5), (1.5, 4)]:
        out.append(np.log(p[(f >= lo) & (f < hi)].sum() + 1e-9))
    return out


def window_feats(pdm, asym, ea, blink, bad, ea_ref):
    ok = ~np.isnan(pdm)
    d = dict(loss=np.mean(bad))
    if ok.sum() < 0.5 * len(pdm):
        return None
    v = pdm[ok]
    t = np.arange(len(pdm))[ok] / FS
    d.update(pd_mean=v.mean(), pd_med=np.median(v), pd_sd=v.std(), pd_p10=np.percentile(v, 10),
             pd_p90=np.percentile(v, 90), pd_slope=np.polyfit(t, v, 1)[0],
             pd_speed=np.nanmean(np.abs(np.diff(v))) * FS, pd_asym=np.nanmean(asym))
    x = np.interp(np.arange(len(pdm)), np.arange(len(pdm))[ok], v)
    for n, b in zip(["pd_vlf", "pd_lf", "pd_mf", "pd_hf"], bands(x - x.mean())):
        d[n] = b
    d.update(ea_mean=ea.mean(), ea_sd=ea.std(), ea_p10=np.percentile(ea, 10), ea_p90=np.percentile(ea, 90))
    nb = np.sum(np.diff(blink.astype(int)) == 1)
    d.update(blink_rate=nb / (len(ea) / FS) * 60, perclos=np.mean(ea < 0.5 * ea_ref),
             blink_frac=blink.mean())
    return d


def build():
    rows = []
    for f in ra.data_files():
        pid = os.path.basename(f)[:3]
        sheets = ra.load_sheets(f)
        ea_ref = np.median(np.concatenate(
            [((d["eyelid aperture left [mm]"] + d["eyelid aperture right [mm]"]) / 2).values for d in sheets.values()]))
        seen = {}
        for s, d in sheets.items():
            key = (len(d), str(d["timestamp [ns]"].iloc[0]))
            if key in seen:           # exact duplicate recording (PP1 WC4-TR == WC3-TR): drop
                continue
            seen[key] = s
            wc, task = s.split("-")
            exo, heat = ra.MAP[wc]
            g, pdm, asym, ea, blink, bad = ra.trial_signals(d, ea_ref)
            w, st = int(WIN * FS), int(STEP * FS)
            for k, a in enumerate(range(0, len(ea) - w + 1, st)):
                sl = slice(a, a + w)
                ft = window_feats(pdm[sl], asym[sl], ea[sl], blink[sl], bad[sl], ea_ref)
                if ft is None:
                    continue
                ft.update(pid=pid, trial=f"{pid}-{s}", task=task, exo=exo, heat=heat, wc=wc)
                rows.append(ft)
    return pd.DataFrame(rows)


PUPIL = ["pd_mean", "pd_med", "pd_sd", "pd_p10", "pd_p90", "pd_slope", "pd_speed", "pd_asym", "pd_vlf", "pd_lf", "pd_mf", "pd_hf"]
EYELID = ["ea_mean", "ea_sd", "ea_p10", "ea_p90", "blink_rate", "perclos", "blink_frac"]
SETS = {"pupil only": PUPIL, "eyelid+blink only": EYELID, "pupil+eyelid": PUPIL + EYELID}

MODELS = {
    "LogReg": lambda: LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000),
    "SVM-RBF": lambda: SVC(C=1.0, class_weight="balanced"),
    "RandForest": lambda: RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1),
    "ExtraTrees": lambda: ExtraTreesClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1),
}


def evaluate(df, feats, model_name, norm, subset):
    d = df if subset is None else df[df.task == subset]
    X = d[feats].copy()
    if norm:  # label-free within-person z-score
        X = X.groupby(d.pid).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))
    y = d.exo.values
    pred = np.zeros(len(d), int)
    for p in d.pid.unique():
        te = (d.pid == p).values
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MODELS[model_name]())
        m.fit(X[~te], y[~te])
        pred[te] = m.predict(X[te])
    win_acc = balanced_accuracy_score(y, pred)
    t = d.assign(pred=pred).groupby("trial").agg(y=("exo", "first"), v=("pred", "mean"), pid=("pid", "first"))
    t["p"] = (t.v >= 0.5).astype(int)
    trial_acc = balanced_accuracy_score(t.y, t.p)
    per_person = t.groupby("pid").apply(lambda g: (g.y == g.p).mean()).round(2).to_dict()
    return win_acc, trial_acc, int(len(t)), per_person


def main():
    df = build()
    df.to_csv(os.path.join(HERE, "exo_windows.csv"), index=False)
    print("windows:", len(df), " trials:", df.trial.nunique(), " exo share:", round(df.exo.mean(), 3))
    res = []
    for subset in [None, "MH", "TR"]:
        for fs_name, fs in SETS.items():
            for norm in [True, False]:
                for mn in MODELS:
                    w, t, nt, pp = evaluate(df, fs, mn, norm, subset)
                    res.append(dict(task=subset or "both", features=fs_name, person_zscore=norm, model=mn,
                                    window_bal_acc=round(w, 3), trial_bal_acc=round(t, 3), n_trials=nt, per_person_trial_acc=pp))
    R = pd.DataFrame(res)
    R.to_csv(os.path.join(HERE, "exo_classifier_results.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(R.sort_values("trial_bal_acc", ascending=False).head(15).to_string(index=False))
    print("\nMedian over ALL configs: window %.3f, trial %.3f" % (R.window_bal_acc.median(), R.trial_bal_acc.median()))
    print("Best window-level: %.3f; best trial-level: %.3f" % (R.window_bal_acc.max(), R.trial_bal_acc.max()))
    print(R.groupby(["task", "person_zscore"])[["window_bal_acc", "trial_bal_acc"]].agg(["median", "max"]).round(3))


if __name__ == "__main__":
    main()
