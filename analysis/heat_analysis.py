"""Heat (22 vs 31 C) deep dive on the eye data and NASA-TLX.
All heat comparisons are PAIRED: same participant, same task, same exoskeleton state, hot minus normal
(5 participants x 2 tasks x 2 exo states = 20 pairs). Nothing is tuned; every feature is reported.
Outputs -> ../results/heat/*.csv"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr, binomtest
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_analysis as ra
import exo_deep as ed
from sklearn.linear_model import LogisticRegression
import statsmodels.formula.api as smf

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "heat"); os.makedirs(OUT, exist_ok=True)
F = ed.SETS["all"] + ["loss"]
NICE = dict(pd_mean="Pupil mean", pd_med="Pupil median", pd_sd="Pupil SD", pd_cv="Pupil CV", pd_p10="Pupil 10th pct",
            pd_p90="Pupil 90th pct", pd_skew="Pupil skew", pd_kurt="Pupil kurtosis", pd_slope="Pupil slope",
            pd_speed="Pupil speed", pd_asym="Pupil L-R abs diff", pdL="Pupil left", pdR="Pupil right",
            pd_LminusR="Pupil L minus R", pd_vlf="Pupil power 0.04-0.15 Hz", pd_lf="Pupil power 0.15-0.5 Hz",
            pd_mf="Pupil power 0.5-1.5 Hz", pd_hf="Pupil power 1.5-4 Hz", ea_mean="Eyelid mean", ea_sd="Eyelid SD",
            ea_p10="Eyelid 10th pct", ea_p90="Eyelid 90th pct", ea_skew="Eyelid skew", ea_L="Eyelid left",
            ea_R="Eyelid right", ea_LminusR="Eyelid L minus R", blink_rate="Blink rate", perclos="Eye-closure fraction",
            blink_frac="Time eyes closed", ibi_cv="Blink irregularity", pd_ea_corr="Pupil-eyelid correlation",
            pd_over_ea="Pupil / eyelid ratio", loss="Data loss (fraction masked)")


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = ~np.isnan(p); pv = p[ok]; n = len(pv); o = np.argsort(pv); r = np.empty(n)
    r[o] = np.minimum.accumulate((pv[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    q[ok] = np.minimum(r, 1); return q


def paired(df, a_col, a_hi, keys, cols):
    """hi minus lo within groups defined by keys; returns long table of differences."""
    rows = []
    for k, g in df.groupby(keys):
        hi, lo = g[g[a_col] == a_hi], g[g[a_col] != a_hi]
        if len(hi) == 1 and len(lo) == 1:
            r = dict(zip(keys, k)); r.update({c: hi[c].values[0] - lo[c].values[0] for c in cols}); rows.append(r)
    return pd.DataFrame(rows)


def test_table(D, cols, label):
    out = []
    for c in cols:
        d = D[c].dropna().values
        if len(d) < 5 or np.all(d == 0):
            continue
        p = wilcoxon(d).pvalue
        out.append(dict(effect=label, feature=c, name=NICE.get(c, c), n_pairs=len(d), mean_diff=d.mean(), median_diff=np.median(d),
                        dz=d.mean() / (d.std(ddof=1) + 1e-12), n_increase=int((d > 0).sum()), n_decrease=int((d < 0).sum()), p_wilcoxon=p))
    T = pd.DataFrame(out); T["q_fdr"] = bh(T.p_wilcoxon); return T


# ---------------- data ----------------
tr = pd.read_csv(os.path.join(HERE, "exo_deep_features.csv"))
tr = tr[tr.scale == "trial"].reset_index(drop=True)
meta, halves = [], []
for f in ra.data_files():
    pid = os.path.basename(f)[:3]; sh = ra.load_sheets(f)
    ea_ref = np.median(np.concatenate([((d["eyelid aperture left [mm]"] + d["eyelid aperture right [mm]"]) / 2).values for d in sh.values()]))
    for s, d in sh.items():
        ts = d["timestamp [ns]"].astype("int64")
        meta.append(dict(pid=pid, wc=s.split("-")[0], task=s.split("-")[1], t0=ts.iloc[0], dur_s=(ts.iloc[-1] - ts.iloc[0]) / 1e9))
        g, o, ea, missing = ra.clean_trial(d)
        _, pdm, asym, _, blink, bad = ra.trial_signals(d, ea_ref)
        n = len(ea); h = n // 2
        for part, sl in [("first", slice(0, h)), ("second", slice(h, n))]:
            ft = ed.feats(o["L"][sl], o["R"][sl], o["EL"][sl], o["ER"][sl], pdm[sl], asym[sl], ea[sl], blink[sl], bad[sl], ea_ref)
            if ft is not None:
                ft.update(pid=pid, wc=s.split("-")[0], task=s.split("-")[1], half=part); halves.append(ft)
M = pd.DataFrame(meta)
first = M.groupby("pid").t0.transform("min")
M["min_into_session"] = (M.t0 - first) / 6e10
blk = M.groupby(["pid", "wc"]).t0.min().reset_index()
blk["position"] = blk.groupby("pid").t0.rank().astype(int)
M = M.merge(blk[["pid", "wc", "position"]], on=["pid", "wc"])
tr = tr.merge(M[["pid", "wc", "task", "position", "min_into_session", "dur_s"]], on=["pid", "wc", "task"])
tr["exo_state"] = np.where(tr.exo == 1, "ON", "OFF")
tr.drop(columns=["scale"]).to_csv(os.path.join(OUT, "recording_features_with_order.csv"), index=False)
M.sort_values(["pid", "t0"]).drop(columns="t0").to_csv(os.path.join(OUT, "session_order.csv"), index=False)
COLS = F + ["dur_s"]; NICE["dur_s"] = "Recording length (s)"

# ---------------- 1. paired heat and exo effects ----------------
DH = paired(tr, "heat", 1, ["pid", "task", "exo_state"], COLS)
DE = paired(tr, "exo", 1, ["pid", "task", "heat"], COLS)
TH = test_table(DH, COLS, "heat (31 minus 22 C)")
TE = test_table(DE, COLS, "exo (ON minus OFF)")
TH_off = test_table(DH[DH.exo_state == "OFF"], COLS, "heat, exo OFF")
TH_on = test_table(DH[DH.exo_state == "ON"], COLS, "heat, exo ON")
ALL = pd.concat([TH, TE, TH_off, TH_on])
ALL.to_csv(os.path.join(OUT, "paired_effects.csv"), index=False)
DH.to_csv(os.path.join(OUT, "heat_pair_differences.csv"), index=False)
print("HEAT: features with p<.05:", TH[TH.p_wilcoxon < .05][["name", "dz", "n_increase", "n_decrease", "p_wilcoxon", "q_fdr"]].round(3).to_string(index=False))
print("HEAT min q:", TH.q_fdr.min().round(3), "| EXO: n p<.05 =", (TE.p_wilcoxon < .05).sum(), "min q", TE.q_fdr.min().round(3))
print("median |dz| heat %.2f  exo %.2f" % (TH.dz.abs().median(), TE.dz.abs().median()))
for lab, T in [("exo OFF", TH_off), ("exo ON", TH_on)]:
    print(lab, "heat p<.05:", T[T.p_wilcoxon < .05][["name", "dz", "p_wilcoxon"]].round(3).values.tolist())

# ---------------- 2. order / time-on-study ----------------
Z = tr.copy()
for c in COLS:
    Z[c] = Z[c] - Z.groupby(["pid", "task"])[c].transform("mean")
ordr = []
for c in COLS:
    rho, p = spearmanr(Z.position, Z[c], nan_policy="omit")
    m = smf.ols(f"{c} ~ heat + exo + position", data=Z).fit()
    ordr.append(dict(feature=c, name=NICE[c], rho_position=rho, p_position=p, heat_coef_adj=m.params["heat"], heat_p_adj=m.pvalues["heat"],
                     position_coef=m.params["position"], position_p=m.pvalues["position"]))
O = pd.DataFrame(ordr); O["q_position"] = bh(O.p_position); O["q_heat_adj"] = bh(O.heat_p_adj)
O.to_csv(os.path.join(OUT, "order_effects.csv"), index=False)
print("\nORDER: p<.05:", O[O.p_position < .05][["name", "rho_position", "p_position", "q_position"]].round(3).to_string(index=False))
print("HEAT adjusted for order, all eyelid:", O[O.feature.str.startswith("ea")][["name", "heat_coef_adj", "heat_p_adj", "q_heat_adj"]].round(3).values.tolist())
print("HEAT adjusted for order, p<.05:", O[O.heat_p_adj < .05][["name", "heat_coef_adj", "heat_p_adj", "q_heat_adj"]].round(3).values.tolist())
hp = blk.assign(hot=blk.wc.isin(["WC3", "WC4"]))
print("hot block positions per person:", hp[hp.hot].groupby("pid").position.apply(list).to_dict())

# ---------------- 3. within-recording change (second half minus first half) ----------------
Hh = pd.DataFrame(halves)
KEY = ["pd_mean", "pd_sd", "ea_mean", "blink_rate", "perclos", "pd_lf"]
w = Hh.pivot_table(index=["pid", "wc", "task"], columns="half", values=KEY)
chg = pd.DataFrame({k: w[(k, "second")] - w[(k, "first")] for k in KEY}).reset_index()
chg["heat"] = chg.wc.map(lambda x: ra.MAP[x][1]); chg["exo_state"] = chg.wc.map(lambda x: "ON" if ra.MAP[x][0] else "OFF")
chg.to_csv(os.path.join(OUT, "within_recording_change.csv"), index=False)
DC = paired(chg, "heat", 1, ["pid", "task", "exo_state"], KEY)
TC = test_table(DC, KEY, "heat effect on within-recording change")
TC.to_csv(os.path.join(OUT, "within_recording_change_tests.csv"), index=False)
print("\nWITHIN-RECORDING change, heat:", TC[["name", "dz", "n_increase", "p_wilcoxon"]].round(3).values.tolist())

# ---------------- 4. heat detection ----------------
FE = ed.SETS["all"]
Zn = tr[FE].astype(float).groupby([tr.pid, tr.tr]).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9)).fillna(0)
people = sorted(tr.pid.unique())

def pair_heat(labels_flip=None, C=0.1):
    """forced choice: in each (person, task, exo) pair, which recording is the hot one? weights learnt on other people."""
    groups = list(tr.groupby(["pid", "task", "exo_state"]))
    vec = {}
    for k, g in groups:
        hot, cold = g[g.heat == 1].index[0], g[g.heat == 0].index[0]
        s = 1 if labels_flip is None or not labels_flip.get(k, False) else -1
        vec[k] = s * (Zn.loc[hot].values - Zn.loc[cold].values)
    ok = 0
    for p in people:
        D = np.vstack([v for k, v in vec.items() if k[0] != p])
        m = LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
        ok += sum((v @ m.coef_[0] > 0) for k, v in vec.items() if k[0] == p)
    return ok

k_pair = pair_heat()
rng = np.random.default_rng(3); keys = [k for k, _ in tr.groupby(["pid", "task", "exo_state"])]
null = [pair_heat({k: rng.random() < .5 for k in keys}) for _ in range(1000)]
p_pair = (1 + sum(n >= k_pair for n in null)) / 1001
print("\nHEAT forced-choice (which of two is hot): %d/20, permutation p = %.3f" % (k_pair, p_pair))

# simple single-feature rules applied to pairs (no training): pick the recording with higher X as hot
rule = []
for c in FE + ["loss"]:
    d = DH[c].dropna(); rule.append(dict(feature=c, name=NICE[c], pairs_hot_higher=int((d > 0).sum()), pairs=len(d)))
pd.DataFrame(rule).to_csv(os.path.join(OUT, "single_feature_pair_rule.csv"), index=False)

# ---------------- 5. exo detection and exo effect by temperature ----------------
pred_path = os.path.join(ROOT, "results", "Exo_classifier_results.xlsx")
P = pd.read_excel(pred_path, sheet_name="Predictions")
print("\nPredictions columns:", P.columns.tolist())
exo_by_heat = []
for h, g in DE.groupby("heat"):
    for c in ["blink_rate", "ibi_cv", "ea_mean", "ea_p90", "pd_kurt", "pd_mean"]:
        d = g[c].dropna()
        exo_by_heat.append(dict(temperature="31 C" if h else "22 C", feature=c, name=NICE[c], exo_dz=d.mean() / (d.std(ddof=1) + 1e-12),
                                n_on_higher=int((d > 0).sum()), n=len(d)))
EB = pd.DataFrame(exo_by_heat); EB.to_csv(os.path.join(OUT, "exo_effect_by_temperature.csv"), index=False)
print(EB.round(2).to_string(index=False))

# ---------------- 6. NASA-TLX ----------------
X = pd.read_csv(os.path.join(ROOT, "data", "nasa_tlx.csv"))
X.columns = [c.strip() for c in X.columns]
print("TLX rows dropped (subtask not MH/T):", X[~X.Subtask.isin(["MH", "T"])][["Participant", "Condition", "Subtask"]].values.tolist())
X = X[X.Subtask.isin(["MH", "T"])].copy()
X["pid"] = X.Participant.str.replace("P0", "PP"); X["task"] = X.Subtask.replace({"T": "TR"}); X["wc"] = X.Condition
X["heat"] = X.wc.map(lambda x: ra.MAP[x][1]); X["exo"] = X.wc.map(lambda x: ra.MAP[x][0]); X["exo_state"] = np.where(X.exo == 1, "ON", "OFF")
SC = ["Mental Demand", "Physical Demand", "Temporal Demand", "Performance", "Effort", "Frustration"]
X["TLX mean"] = X[SC].mean(axis=1); SC2 = SC + ["TLX mean"]
X.to_csv(os.path.join(OUT, "nasa_tlx_long.csv"), index=False)
for c in SC2: NICE[c] = c
TLX = pd.concat([test_table(paired(X, "heat", 1, ["pid", "task", "exo_state"], SC2), SC2, "heat (31 minus 22 C)"),
                 test_table(paired(X, "exo", 1, ["pid", "task", "heat"], SC2), SC2, "exo (ON minus OFF)")])
TLX.to_csv(os.path.join(OUT, "nasa_tlx_effects.csv"), index=False)
print("\nTLX:\n", TLX[["effect", "name", "mean_diff", "n_increase", "n_decrease", "p_wilcoxon"]].round(3).to_string(index=False))
print(X.groupby("wc")[SC2].mean().round(2).to_string())
X.groupby("wc")[SC2].mean().round(3).to_csv(os.path.join(OUT, "nasa_tlx_condition_means.csv"))
pd.Series(dict(pair_correct=k_pair, pair_n=20, pair_perm_p=p_pair)).to_csv(os.path.join(OUT, "heat_detection_pairs.csv"))

# ---------------- 7. exact permutation check of the order-adjusted heat effect ----------------
# Swap the hot/normal block labels within each participant x exo state (both tasks move together),
# 2^10 = 1024 relabelings, refit heat + exo + position each time. Respects the 5-person structure.
import itertools
blocks = sorted({(p, e) for p, e in zip(Z.pid, Z.exo)})
Xd = np.column_stack([np.ones(len(Z)), Z.heat.values, Z.exo.values, Z.position.values]).astype(float)
def coef(Xm, y):
    ok = ~np.isnan(y); return np.linalg.lstsq(Xm[ok], y[ok], rcond=None)[0][1]
obs = {c: coef(Xd, Z[c].values.astype(float)) for c in COLS}
null = {c: [] for c in COLS}
for flips in itertools.product([0, 1], repeat=len(blocks)):
    h = Z.heat.values.copy()
    for (p, e), fl in zip(blocks, flips):
        if fl:
            m = ((Z.pid == p) & (Z.exo == e)).values; h[m] = 1 - h[m]
    Xp = Xd.copy(); Xp[:, 1] = h
    for c in COLS: null[c].append(coef(Xp, Z[c].values.astype(float)))
PERM = pd.DataFrame([dict(feature=c, name=NICE[c], heat_coef_adj=obs[c],
                          p_perm=np.mean(np.abs(null[c]) >= abs(obs[c]) - 1e-12)) for c in COLS])
PERM["q_perm"] = bh(PERM.p_perm)
# max-statistic family-wise check on standardised coefficients
sd = {c: np.std(null[c]) + 1e-12 for c in COLS}
maxnull = np.max(np.abs(np.array([np.array(null[c]) / sd[c] for c in COLS])), axis=0)
PERM["p_familywise"] = [np.mean(maxnull >= abs(obs[c]) / sd[c] - 1e-12) for c in COLS]
PERM.to_csv(os.path.join(OUT, "heat_order_adjusted_permutation.csv"), index=False)
print("\nPERMUTATION (order-adjusted heat), p<.1:\n", PERM[PERM.p_perm < .1].round(4).to_string(index=False))
