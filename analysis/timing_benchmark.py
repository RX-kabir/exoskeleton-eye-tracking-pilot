"""Computing-time benchmark for the exo classifier pipeline and the alternative models tried.
Measures, on this machine:
  1. signal cleaning + feature extraction for one whole recording (Excel loading timed separately)
  2. within-person x task z-scoring
  3. model training on one leave-one-person-out fold (32 recordings)
  4. inference for one recording
Wall-clock time with time.perf_counter; medians over repeats."""
import os, sys, time, platform, warnings, subprocess
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_analysis as ra
import exo_deep as ed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import sklearn

T = time.perf_counter
rows = []

# ---------- 1. cleaning + features per recording ----------
load_t, feat_t, dur_s = [], [], []
for f in ra.data_files():
    t0 = T(); sheets = ra.load_sheets(f); load_t.append((T() - t0) / len(sheets))
    ea_ref = np.median(np.concatenate([((d["eyelid aperture left [mm]"] + d["eyelid aperture right [mm]"]) / 2).values for d in sheets.values()]))
    for s, d in sheets.items():
        best = []
        for _ in range(3):
            t0 = T()
            g, o, ea, missing = ra.clean_trial(d)
            _, pdm, asym, _, blink, bad = ra.trial_signals(d, ea_ref)
            ed.feats(o["L"], o["R"], o["EL"], o["ER"], pdm, asym, ea, blink, bad, ea_ref)
            best.append(T() - t0)
        feat_t.append(np.median(best)); dur_s.append(len(ea) / ra.FS)
feat_t, dur_s = np.array(feat_t), np.array(dur_s)
print("recordings timed:", len(feat_t), " median duration %.1f s" % np.median(dur_s))

# ---------- 2. normalisation ----------
tr = pd.read_csv(os.path.join(HERE, "exo_deep_features.csv"))
tr = tr[tr.scale == "trial"].reset_index(drop=True)
F = ed.SETS["all"]
nt = []
for _ in range(50):
    t0 = T(); Z = tr[F].astype(float).groupby([tr.pid, tr.tr]).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)); nt.append(T() - t0)
norm_per_rec = np.median(nt) / len(tr)
y = tr.exo.values
people = sorted(tr.pid.unique())

# ---------- 3 + 4. models ----------
MODELS = {"Logistic regression (final)": lambda: LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000)}
MODELS.update({{"LogReg": None, "LogRegL1": "Logistic regression L1", "SVM": "SVM (RBF)", "ExtraTrees": "Extra Trees (150 trees)"}[k]: v
               for k, v in ed.MODELS.items() if k != "LogReg"})
REP_FIT, REP_PRED = 20, 200
model_rows = []
for name, mk in MODELS.items():
    fit_t, pred_t = [], []
    for r in range(REP_FIT):
        for p in people:
            te = (tr.pid == p).values
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mk())
            t0 = T(); m.fit(Z[~te], y[~te]); fit_t.append(T() - t0)
            if r == 0:
                Xone = Z[te].iloc[[0]]
                m.predict(Xone)  # warm-up
                for _ in range(REP_PRED):
                    t0 = T(); m.predict(Xone); pred_t.append(T() - t0)
    model_rows.append(dict(model=name, train_ms_median=np.median(fit_t) * 1e3, train_ms_p95=np.percentile(fit_t, 95) * 1e3,
                           infer_ms_median=np.median(pred_t) * 1e3, infer_ms_p95=np.percentile(pred_t, 95) * 1e3))
M = pd.DataFrame(model_rows)

# ---------- summary for the final model, per recording ----------
fin = M.iloc[0]
S = pd.DataFrame([
    dict(stage="Load one recording from Excel (offline only)", ms_median=np.median(load_t) * 1e3, ms_p95=np.percentile(load_t, 95) * 1e3),
    dict(stage="Signal cleaning + 32 features", ms_median=np.median(feat_t) * 1e3, ms_p95=np.percentile(feat_t, 95) * 1e3),
    dict(stage="Normalisation (z-score)", ms_median=norm_per_rec * 1e3, ms_p95=np.nan),
    dict(stage="Prediction (logistic regression)", ms_median=fin.infer_ms_median, ms_p95=fin.infer_ms_p95),
])
online = np.median(feat_t) * 1e3 + norm_per_rec * 1e3 + fin.infer_ms_median
per_min = np.median(feat_t / dur_s * 60) * 1e3
cpu = subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip()
ram = subprocess.run(["powershell", "-c", "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)"], capture_output=True, text=True).stdout.strip()
env = f"{cpu}, {ram} GB RAM, {platform.system()} {platform.release()}, Python {platform.python_version()}, scikit-learn {sklearn.__version__}"
info = dict(environment=env, recordings=len(feat_t), median_recording_s=float(np.median(dur_s)),
            online_total_ms=online, feature_ms_per_minute_of_data=per_min,
            realtime_factor=float(np.median(dur_s / feat_t)))
pd.set_option("display.width", 200)
print(env); print(S.round(3).to_string(index=False)); print(M.round(3).to_string(index=False))
print("Total per recording after it ends (features+norm+predict): %.1f ms" % online)
print("Feature extraction cost per minute of eye data: %.1f ms  -> %.0fx faster than real time" % (per_min, info["realtime_factor"]))
S.to_csv(os.path.join(HERE, "timing_pipeline.csv"), index=False)
M.to_csv(os.path.join(HERE, "timing_models.csv"), index=False)
pd.Series(info).to_csv(os.path.join(HERE, "timing_info.csv"))
