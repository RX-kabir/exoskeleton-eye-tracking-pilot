"""Builds the results workbook (Exo_classifier_results.xlsx), figures Fig1-8 and numbers.json from the analysis outputs.
Run after exo_deep.py, exo_single.py, exo_single_nested.py and run_analysis.py."""
import os, sys, re, json, shutil, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import binomtest
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_analysis as ra
import exo_deep as ed

OUT = os.path.join(os.path.dirname(HERE), "results", "rebuilt_package")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# ---- palette (dataviz reference instance, light mode) ----
OFF, ON = "#2a78d6", "#eb6834"         # exo OFF = blue, exo ON = orange
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

FEATURE_INFO = {
    "pd_mean": ("Pupil", "Mean pupil diameter (mm), both eyes averaged"),
    "pd_med": ("Pupil", "Median pupil diameter (mm)"),
    "pd_sd": ("Pupil", "Standard deviation of pupil diameter (mm)"),
    "pd_cv": ("Pupil", "Coefficient of variation of pupil diameter (SD / mean)"),
    "pd_p10": ("Pupil", "10th percentile of pupil diameter (mm)"),
    "pd_p90": ("Pupil", "90th percentile of pupil diameter (mm)"),
    "pd_skew": ("Pupil", "Skewness of the pupil-diameter distribution"),
    "pd_kurt": ("Pupil", "Kurtosis of the pupil-diameter distribution"),
    "pd_slope": ("Pupil", "Linear trend of pupil diameter over the recording (mm/s)"),
    "pd_speed": ("Pupil", "Mean absolute rate of change of pupil diameter (mm/s)"),
    "pd_asym": ("Pupil", "Mean absolute left-right pupil difference (mm)"),
    "pdL": ("Pupil", "Mean left pupil diameter (mm)"),
    "pdR": ("Pupil", "Mean right pupil diameter (mm)"),
    "pd_LminusR": ("Pupil", "Mean signed left minus right pupil diameter (mm)"),
    "pd_vlf": ("Pupil", "Log power of pupil signal, 0.04-0.15 Hz"),
    "pd_lf": ("Pupil", "Log power of pupil signal, 0.15-0.5 Hz"),
    "pd_mf": ("Pupil", "Log power of pupil signal, 0.5-1.5 Hz"),
    "pd_hf": ("Pupil", "Log power of pupil signal, 1.5-4 Hz"),
    "ea_mean": ("Eyelid/blink", "Mean eyelid aperture (mm), both eyes averaged"),
    "ea_sd": ("Eyelid/blink", "Standard deviation of eyelid aperture (mm)"),
    "ea_p10": ("Eyelid/blink", "10th percentile of eyelid aperture (mm)"),
    "ea_p90": ("Eyelid/blink", "90th percentile of eyelid aperture (mm)"),
    "ea_skew": ("Eyelid/blink", "Skewness of eyelid aperture"),
    "ea_L": ("Eyelid/blink", "Mean left eyelid aperture (mm)"),
    "ea_R": ("Eyelid/blink", "Mean right eyelid aperture (mm)"),
    "ea_LminusR": ("Eyelid/blink", "Mean signed left minus right eyelid aperture (mm)"),
    "blink_rate": ("Eyelid/blink", "Blinks per minute (blink = aperture < 50% of person's median)"),
    "perclos": ("Eyelid/blink", "Fraction of time eyelid aperture < 50% of person's median"),
    "blink_frac": ("Eyelid/blink", "Fraction of samples inside a blink"),
    "ibi_cv": ("Eyelid/blink", "Coefficient of variation of inter-blink intervals"),
    "pd_ea_corr": ("Coupling", "Correlation between pupil diameter and eyelid aperture"),
    "pd_over_ea": ("Coupling", "Mean pupil diameter divided by mean eyelid aperture"),
}
FEATS = ed.SETS["all"]
assert set(FEATS) == set(FEATURE_INFO)

# ---------------------------------------------------------------- data
F = pd.read_csv(os.path.join(HERE, "exo_deep_features.csv"))
tr = F[F.scale == "trial"].reset_index(drop=True)
tr["cond"] = tr.wc.map({"WC1": "No exo, 22 °C", "WC2": "Exo, 22 °C", "WC3": "Exo, 31 °C", "WC4": "No exo, 31 °C"})
people = sorted(tr.pid.unique())
y = tr.exo.values


def znorm(df):
    Z = df[FEATS].groupby([df.pid, df.tr]).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))
    return Z


Z = znorm(tr)
prob = np.zeros(len(tr))
coefs = []
for p in people:
    te = (tr.pid == p).values
    m = make_pipeline(SimpleImputer(strategy="median"), LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000))
    m.fit(Z[~te], y[~te])
    prob[te] = m.predict_proba(Z[te])[:, 1]
    coefs.append(m[-1].coef_[0])
pred = (prob >= 0.5).astype(int)
tr["prob_on"] = prob
tr["pred"] = pred
tr["correct"] = (pred == y)
k, n = int(tr.correct.sum()), len(tr)
ci = binomtest(k, n).proportion_ci()
assert k == 33 and n == 40, (k, n)   # must reproduce the reported result

W = pd.DataFrame(coefs, columns=FEATS, index=people)
wsum = pd.DataFrame({"feature": FEATS, "group": [FEATURE_INFO[f][0] for f in FEATS],
                     "mean_weight": W.mean().values, "sd_across_folds": W.std().values,
                     "same_sign_in_folds": [int(max((W[f] > 0).sum(), (W[f] < 0).sum())) for f in FEATS]})
wsum["description"] = [FEATURE_INFO[f][1] for f in FEATS]
wsum = wsum.reindex(wsum.mean_weight.abs().sort_values(ascending=False).index).reset_index(drop=True)

# nested folds from log
nested = []
for line in open(os.path.join(HERE, "rerun_nested.log")):
    mm = re.match(r"(PP\d) \('(\w+)', '(\w+)', (True|False), ([\d.]+)\) inner ([\d.]+) outer (\d+)/(\d+)", line)
    if mm:
        g = mm.groups()
        nested.append(dict(test_person=g[0], chosen_model=g[1], chosen_normalisation=g[2],
                           reference_excludes_self=g[3] == "True", chosen_C=float(g[4]), inner_accuracy=float(g[5]),
                           test_correct=int(g[6]), test_n=int(g[7])))
nested = pd.DataFrame(nested)
nk, nn = int(nested.test_correct.sum()), int(nested.test_n.sum())
assert (nk, nn) == (32, 40)

variants = pd.read_csv(os.path.join(HERE, "exo_single_results.csv"))
deep = pd.read_csv(os.path.join(HERE, "exo_deep_all_configs.csv"))
mixed = pd.read_csv(os.path.join(HERE, "mixed_models.csv"))
perm = pd.read_csv(os.path.join(HERE, "permutation_tests.csv"))
qc = pd.read_csv(os.path.join(HERE, "trial_features.csv"))

# ---------------------------------------------------------------- tables
def grp(col, labels=None):
    g = tr.groupby(col).correct.agg(["sum", "count"]).reset_index()
    g["accuracy"] = g["sum"] / g["count"]
    g.columns = [col, "correct", "n", "accuracy"]
    if labels:
        g[col] = g[col].map(labels)
    return g

by_person = grp("pid")
by_task = grp("task", {"MH": "Carrying (MH)", "TR": "Trunk rotation (TR)"})
by_temp = grp("heat", {0: "22 °C (normal)", 1: "31 °C (hot)"})
by_cond = grp("cond")
cm = pd.crosstab(pd.Series(y, name="True").map({0: "Exo OFF", 1: "Exo ON"}),
                 pd.Series(pred, name="Predicted").map({0: "Exo OFF", 1: "Exo ON"}))

recordings = qc.rename(columns={"pid": "participant"})[["participant", "wc", "task", "exo", "heat", "order", "dur", "loss", "pd_mean", "pd_sd", "ea_mean", "blink_rate", "perclos"]]
recordings = recordings.rename(columns={"wc": "condition_code", "exo": "exo_on", "heat": "hot_31C", "order": "session_position",
                                        "dur": "duration_s", "loss": "fraction_samples_masked", "pd_mean": "mean_pupil_mm",
                                        "pd_sd": "sd_pupil_mm", "ea_mean": "mean_eyelid_mm", "blink_rate": "blinks_per_min",
                                        "perclos": "perclos"}).sort_values(["participant", "condition_code", "task"])

preds = tr[["pid", "wc", "cond", "task", "exo", "prob_on", "pred", "correct"]].rename(columns={
    "pid": "participant", "wc": "condition_code", "cond": "condition", "exo": "true_exo_on",
    "prob_on": "model_probability_exo_on", "pred": "predicted_exo_on"}).sort_values(["participant", "condition_code", "task"])

feat_table = tr[["pid", "wc", "task", "exo", "heat"] + FEATS].rename(columns={"pid": "participant", "wc": "condition_code"})
featz = pd.concat([tr[["pid", "wc", "task", "exo"]].rename(columns={"pid": "participant", "wc": "condition_code"}), Z], axis=1)
fdef = pd.DataFrame([(f, FEATURE_INFO[f][0], FEATURE_INFO[f][1]) for f in FEATS], columns=["feature", "group", "definition"])

summary = pd.DataFrame([
    ["Recordings analysed", "40 (5 participants x 4 conditions x 2 tasks)"],
    ["Validation", "Leave-one-participant-out (train on 4, test on the 5th, repeat 5 times)"],
    ["Final model", "Logistic regression (L2, C = 0.3, balanced class weights), 32 features, z-scored within participant x task"],
    ["Accuracy, final model", f"{k}/{n} = {k/n:.1%}"],
    ["95% CI (Clopper-Pearson)", f"{ci.low:.1%} to {ci.high:.1%}"],
    ["Chance level", "50%"],
    ["Accuracy, fully nested cross-validation", f"{nk}/{nn} = {nk/nn:.1%}"],
    ["Same model, reference excludes the test recording", "31/40 = 77.5%"],
    ["Pre-specified paired-weight model (exo_single.py)", "27/40 = 67.5%, permutation p = 0.044"],
], columns=["Item", "Value"])

dev = pd.DataFrame([
    ["Window-level search (exo_deep.py): 96 configs (4 time scales x 3 feature sets x 2 normalisations x 4 models)", "median 65.1%, best 82.5%", "Whole-recording features + person-and-task normalisation + logistic regression came out top"],
    ["Same search, nested model selection", "68.4% (26/38)", "Selection over 96 configs is unstable with 5 people"],
    ["Single-recording variants (exo_single.py): 32 variants", f"median {variants.acc.median():.1%}, best {variants.acc.max():.1%}", "Person-and-task normalisation consistently best"],
    ["Single-recording, nested selection over the 32 variants (exo_single_nested.py)", f"{nk/nn:.1%} ({nk}/{nn})", "Inner loop chose person-and-task normalisation in all 5 folds"],
    ["Final model (reported)", f"{k/n:.1%} ({k}/{n})", "Logistic regression, C = 0.3, person-and-task normalisation"],
], columns=["Step", "Accuracy", "Note"])

readme = pd.DataFrame([
    ["Summary", "Headline numbers for the exoskeleton ON/OFF classifier"],
    ["Recordings", "One row per recording: duration, data quality (fraction of samples masked) and basic eye metrics"],
    ["Feature_definitions", "What each of the 32 features means"],
    ["Features_raw", "The 32 features per recording, before normalisation"],
    ["Features_normalised", "The 32 features after z-scoring within participant x task (model input)"],
    ["Predictions", "Model output per recording (probability of exo ON, prediction, correct or not)"],
    ["Accuracy_breakdown", "Accuracy by participant, task, temperature and condition"],
    ["Confusion_matrix", "True vs predicted exo state"],
    ["Feature_weights", "Mean logistic-regression weight per feature across the 5 folds (positive = pushes toward exo ON)"],
    ["Nested_CV", "Fully nested check: setup chosen per fold using only the 4 training participants"],
    ["All_variants_single", "All 32 single-recording variants tried (exo_single.py)"],
    ["All_configs_window_search", "All 96 configurations of the window-level search (exo_deep.py)"],
    ["Development_history", "What was tried, in order, and what it gave"],
    ["Group_mixed_models", "Mixed models: feature ~ exo*heat*task + order + (1|participant)"],
    ["Group_permutation", "Within-person permutation tests (5000 shuffles) for exo, heat and task effects"],
], columns=["Sheet", "Contents"])

xlsx = os.path.join(OUT, "Exo_classifier_results.xlsx")
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    for name, df in [("README", readme), ("Summary", summary), ("Recordings", recordings), ("Feature_definitions", fdef),
                     ("Features_raw", feat_table), ("Features_normalised", featz), ("Predictions", preds),
                     ("Confusion_matrix", cm.reset_index()), ("Feature_weights", wsum), ("Nested_CV", nested),
                     ("All_variants_single", variants), ("All_configs_window_search", deep), ("Development_history", dev),
                     ("Group_mixed_models", mixed), ("Group_permutation", perm)]:
        df.to_excel(xw, sheet_name=name, index=False)
    bd = []
    for title, d in [("By participant", by_person), ("By task", by_task), ("By temperature", by_temp), ("By condition", by_cond)]:
        d = d.copy(); d.insert(0, "breakdown", title); d.columns = ["breakdown", "group", "correct", "n", "accuracy"]; bd.append(d)
    pd.concat(bd).to_excel(xw, sheet_name="Accuracy_breakdown", index=False)
    from openpyxl.styles import Font, PatternFill
    for ws in xw.book.worksheets:
        ws.freeze_panes = "A2"
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2A78D6")
        for col in ws.columns:
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(10, w + 2), 70)
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value, float):
                    c.number_format = "0.000"
    order = ["README", "Summary", "Recordings", "Feature_definitions", "Features_raw", "Features_normalised", "Predictions",
             "Accuracy_breakdown", "Confusion_matrix", "Feature_weights", "Nested_CV", "All_variants_single",
             "All_configs_window_search", "Development_history", "Group_mixed_models", "Group_permutation"]
    xw.book._sheets = [xw.book[s] for s in order]

# ---------------------------------------------------------------- figures
figs = {}

def save(fig, name, caption):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    figs[name] = caption

# Fig 1 pipeline
fig, ax = plt.subplots(figsize=(11, 2.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 2.6)
steps = [("Record", "200 Hz pupil &\neyelid, both eyes"), ("Clean", "mask gaps, blinks,\nspikes, impossible\nvalues"),
         ("Summarise", "32 features\nper recording"), ("Normalise", "z-score within\nparticipant x task\n(no labels used)"),
         ("Classify", "logistic regression\nC = 0.3"), ("Validate", "leave one\nparticipant out")]
for i, (h, b) in enumerate(steps):
    x = 0.1 + i * 1.65
    ax.add_patch(FancyBboxPatch((x, 0.35), 1.4, 1.9, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#eef4fc", ec=OFF, lw=1.2))
    ax.text(x + 0.7, 1.95, h, ha="center", va="center", fontweight="bold", color=INK, fontsize=10)
    ax.text(x + 0.7, 1.1, b, ha="center", va="center", color=INK2, fontsize=8)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 1.63, 1.3), xytext=(x + 1.42, 1.3), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
save(fig, "Fig1_pipeline.png", "Analysis pipeline, from raw eye-tracking recording to exoskeleton ON/OFF prediction.")

# Fig 2 cleaning example
sheets = ra.load_sheets([f for f in ra.data_files() if "PP2" in os.path.basename(f)][0])
ea_ref = np.median(np.concatenate([((d["eyelid aperture left [mm]"] + d["eyelid aperture right [mm]"]) / 2).values for d in sheets.values()]))
d = sheets["WC1-MH"]
g, o, ea, missing = ra.clean_trial(d)
_, pdm, asym, _, blink, bad = ra.trial_signals(d, ea_ref)
# pick a 12 s stretch with blinks
best_a, best_nb = 0, -1
for a in range(0, len(g) - 2400, 200):
    nb = np.sum(np.diff(blink[a:a + 2400].astype(int)) == 1)
    if nb > best_nb:
        best_a, best_nb = a, nb
sl = slice(best_a, best_a + 2400)
t = g[sl] - g[sl][0]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
raw = (o["L"] + o["R"]) / 2
a1.plot(t, raw[sl], color="#b9b8b2", lw=1, label="Raw pupil (mean of both eyes)")
a1.plot(t, pdm[sl], color=OFF, lw=1.6, label="After cleaning (masked samples removed)")
a1.set_ylabel("Pupil diameter (mm)"); a1.set_title("Pupil signal before and after cleaning (PP2, no exo, 22 °C, carrying)")
a1.legend(frameon=False, loc="lower right", fontsize=8.5)
a2.plot(t, ea[sl], color=INK2, lw=1.2, label="Eyelid aperture (mean of both eyes)")
a2.axhline(0.5 * ea_ref, color=ON, lw=1.2, ls="--", label=f"Blink threshold = 50% of person's median ({0.5*ea_ref:.1f} mm)")
ymin, ymax = a2.get_ylim()
a2.fill_between(t, ymin, ymax, where=bad[sl], color=ON, alpha=0.12, lw=0, label="Masked (blink ±100 ms, spike or gap)")
a2.set_ylim(ymin, ymax); a2.set_ylabel("Eyelid aperture (mm)"); a2.set_xlabel("Time (s)")
a2.legend(frameon=False, loc="lower right", fontsize=8.5)
save(fig, "Fig2_signal_cleaning.png", "Example of signal cleaning on a 12-second stretch. Blinks are detected from eyelid aperture; samples around blinks, spikes and gaps are removed, not altered.")

# Fig 3 confusion matrix
fig, ax = plt.subplots(figsize=(4.4, 3.8))
M = cm.values
ax.imshow(np.array([[1, 0], [0, 1]]), cmap=matplotlib.colors.ListedColormap(["#f3f2ef", "#dbe8f8"]))
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=22, color=INK, fontweight="bold")
ax.set_xticks([0, 1]); ax.set_xticklabels(cm.columns); ax.set_yticks([0, 1]); ax.set_yticklabels(cm.index)
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"Confusion matrix: {k}/{n} correct ({k/n:.1%})")
save(fig, "Fig3_confusion_matrix.png", f"Confusion matrix of the final model under leave-one-participant-out validation ({k}/{n} recordings correct).")

# Fig 4 accuracy breakdown
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), gridspec_kw={"width_ratios": [5, 2, 2]}, sharey=True)
for ax, (title, dd) in zip(axes, [("By participant", by_person), ("By task", by_task), ("By temperature", by_temp)]):
    labels = dd.iloc[:, 0].astype(str).str.replace(" (", "\n(", regex=False)
    ax.bar(labels, dd.accuracy * 100, color=OFF, width=0.55)
    for i, r in enumerate(dd.itertuples()):
        ax.text(i, r.accuracy * 100 + 2, f"{r.correct}/{r.n}", ha="center", color=INK, fontsize=9)
    ax.axhline(50, color=INK2, lw=1, ls="--"); ax.axhline(k / n * 100, color=ON, lw=1.2)
    ax.set_title(title); ax.set_ylim(0, 110)
axes[0].set_ylabel("Accuracy (%)")
lab_box = dict(boxstyle="round,pad=0.15", fc=SURF, ec="none")
axes[0].text(-0.45, 51.5, "chance 50%", ha="left", va="bottom", color=INK2, fontsize=8, bbox=lab_box, zorder=5)
axes[0].text(4.45, k / n * 100 + 1.5, f"overall {k/n:.1%}", ha="right", va="bottom", color=ON, fontsize=8, bbox=lab_box, zorder=5)
save(fig, "Fig4_accuracy_breakdown.png", "Accuracy by participant, task and temperature. Dashed line: chance (50%). Orange line: overall accuracy.")

# Fig 5 per-recording probabilities
fig, ax = plt.subplots(figsize=(7.5, 3.6))
rng = np.random.default_rng(0)
for lab, col, xpos in [(0, OFF, 0), (1, ON, 1)]:
    sub = tr[tr.exo == lab]
    xs = xpos + rng.uniform(-0.18, 0.18, len(sub))
    ax.scatter(xs[sub.correct.values], sub.prob_on[sub.correct.values], s=46, color=col, edgecolor="white", lw=1, zorder=3, label=None)
    ax.scatter(xs[~sub.correct.values], sub.prob_on[~sub.correct.values], s=46, facecolor="white", edgecolor=col, lw=1.6, zorder=3)
ax.axhline(0.5, color=INK2, lw=1, ls="--")
ax.text(0.5, 0.51, "decision threshold 0.5", color=INK2, fontsize=8, ha="center", va="bottom")
ax.set_xticks([0, 1]); ax.set_xticklabels(["True: exo OFF", "True: exo ON"]); ax.set_xlim(-0.5, 1.5)
ax.set_ylabel("Model probability of exo ON"); ax.set_ylim(-0.02, 1.02)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, markersize=7, label="correct"),
                   Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, markersize=7, label="wrong")],
          frameon=False, loc="upper left", fontsize=8.5)
ax.set_title("Model output for each of the 40 recordings")
save(fig, "Fig5_per_recording_probabilities.png", "Model probability of exo ON for every recording (each predicted by a model that never saw that participant). Hollow markers are errors.")

# Fig 6 feature weights
top = wsum.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
cols = [ON if v > 0 else OFF for v in top.mean_weight]
ax.barh(top.feature, top.mean_weight, color=cols, height=0.6, xerr=top.sd_across_folds, error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
ax.axvline(0, color=INK2, lw=1)
ax.set_xlabel("Mean weight across 5 folds (± SD)")
ax.set_title("Top 12 features: orange pushes toward exo ON, blue toward OFF")
save(fig, "Fig6_feature_weights.png", "The 12 largest logistic-regression weights (mean ± SD across the 5 leave-one-participant-out folds). Features are z-scored, so weights are comparable.")

# Fig 7 per-person exo effects on key features (raw units, averaged over tasks & temperatures)
keyf = [("blink_rate", "Blink rate"), ("ibi_cv", "Blink-interval irregularity"), ("ea_mean", "Eyelid aperture"), ("pd_mean", "Pupil diameter")]
fig, axes = plt.subplots(2, 2, figsize=(9, 7))
axes = axes.ravel()
for ax, (f, lab) in zip(axes, keyf):
    zz = tr.copy(); zz["zf"] = Z[f]
    mz = zz.groupby(["pid", "exo"]).zf.mean().unstack()
    for p_, r in mz.iterrows():
        ax.plot([0, 1], [r[0], r[1]], color="#b9b8b2", lw=1.2, marker="o", markersize=4)
        ax.text(1.06, r[1], p_, fontsize=7, color=INK2, va="center")
    ax.plot([0, 1], [mz[0].mean(), mz[1].mean()], color=INK, lw=2.4, marker="o", markersize=7)
    up = int((mz[1] > mz[0]).sum())
    ax.set_xticks([0, 1]); ax.set_xticklabels(["OFF", "ON"]); ax.set_xlim(-0.2, 1.35)
    ax.set_title(f"{lab}\nhigher with exo in {up} of 5 people", fontsize=9.5)
for a_ in (axes[0], axes[2]):
    a_.set_ylabel("Within-person z-score")
fig.tight_layout(h_pad=2.5)
save(fig, "Fig7_per_person_effects.png", "Exoskeleton effect on four key features for each participant (grey) and on average (black), in within-person z-scores.")

# Fig 8 variants
fig, ax = plt.subplots(figsize=(8, 3.4))
v = variants.copy()
v["label"] = v.model + " / " + v.norm.str.replace("person_task", "person × task") + np.where(v.ref_excludes_self, " / ref excl. self", "")
grpv = v.groupby("label").acc.apply(list)
order_ = grpv.apply(np.max).sort_values().index
for i, lab in enumerate(order_):
    vals = np.array(grpv[lab]) * 100
    ax.scatter(vals, [i] * len(vals), color=OFF, s=26, zorder=3)
ax.set_yticks(range(len(order_))); ax.set_yticklabels(order_, fontsize=8)
ax.axvline(50, color=INK2, ls="--", lw=1); ax.axvline(k / n * 100, color=ON, lw=1.2); ax.axvline(nk / nn * 100, color=INK, lw=1.2, ls=":")
ax.text(k / n * 100 + 0.4, len(order_) - 0.5, "final 82.5%", color=ON, fontsize=8)
ax.text(nk / nn * 100 - 0.4, len(order_) - 0.5, "nested 80.0%", color=INK, fontsize=8, ha="right")
ax.set_xlabel("Accuracy (%) — each dot is one regularisation strength (C)"); ax.set_xlim(45, 90)
ax.set_title("All 32 single-recording variants tried")
save(fig, "Fig8_all_variants.png", "Accuracy of all 32 single-recording variants (4 regularisation strengths each). Orange: final model. Dotted: fully nested estimate.")

# ---------------------------------------------------------------- numbers for the document
numbers = dict(k=k, n=n, acc=k / n, ci_low=ci.low, ci_high=ci.high, nk=nk, nn=nn,
               by_person=by_person.to_dict("records"), by_task=by_task.to_dict("records"), by_temp=by_temp.to_dict("records"),
               by_cond=by_cond.to_dict("records"), cm=M.tolist(), weights=wsum.head(12)[["feature", "mean_weight", "description"]].to_dict("records"),
               nested=nested.to_dict("records"), figs=figs, features=fdef.to_dict("records"),
               loss_median=float(qc.loss.median()), loss_by_person=qc.groupby("pid").loss.mean().round(3).to_dict(),
               perm=perm[perm.effect.isin(["exo", "heat", "task"])][["feature", "effect", "mean_diff", "n_pos", "p_perm"]].to_dict("records"))
json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)

# code + data copies
code = os.path.join(OUT, "code"); os.makedirs(code, exist_ok=True)
for f in ["run_analysis.py", "exo_classifier.py", "exo_deep.py", "exo_single.py", "exo_single_nested.py", "make_package.py"]:
    shutil.copy(os.path.join(HERE, f), code)
print("ok", k, n, nk, nn, list(figs))
