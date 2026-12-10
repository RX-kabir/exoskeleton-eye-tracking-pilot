"""Fig9 computing time + 'Computing_time' sheet, from timing_benchmark.py outputs."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
HERE = os.path.dirname(os.path.abspath(__file__))
S = pd.read_csv(os.path.join(HERE, "timing_pipeline.csv"))
M = pd.read_csv(os.path.join(HERE, "timing_models.csv"))
info = pd.read_csv(os.path.join(HERE, "timing_info.csv"), index_col=0).iloc[:, 0]
info = pd.Series({k: (v if k == "environment" else float(v)) for k, v in info.items()})
out_dirs = [a for a in sys.argv[1:]]

INK, MUTED, RULE = "#0b0b0b", "#52514e", "#d9d8d4"
C_TRAIN, C_INF = "#1f6f66", "#c98a1b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.75))

# (a) per-recording pipeline, final model
lab = ["Load from Excel\n(offline only)", "Cleaning + 32 features", "Normalisation", "Prediction"]
v = S.ms_median.values
cols = ["#b9b8b3", C_TRAIN, C_TRAIN, C_TRAIN]
yy = np.arange(len(v))[::-1]
a1.barh(yy, v, color=cols, height=0.55)
for y_, x in zip(yy, v):
    a1.text(x * 1.15, y_, f"{x:.1f} ms" if x >= 1 else f"{x:.2f} ms", va="center", color=INK, fontsize=9.5)
a1.set_yticks(yy, lab); a1.set_xscale("log"); a1.set_xlim(0.3, 3000)
a1.set_xlabel("Time per recording (ms, log scale)")
a1.set_title(f"(a) Final model: one recording\nonline total {info.online_total_ms:.1f} ms for ~{info.median_recording_s:.0f} s of eye data",
             loc="left", fontsize=10.5, color=INK)

# (b) model comparison
names = ["Logistic regression\n(final)", "Logistic regression L1", "SVM (RBF)", "Extra Trees\n(150 trees)"]
yy = np.arange(len(M))[::-1]; h = 0.36
a2.barh(yy + h / 2 + 0.02, M.train_ms_median, height=h, color=C_TRAIN, label="Training (32 recordings)")
a2.barh(yy - h / 2 - 0.02, M.infer_ms_median, height=h, color=C_INF, label="Inference (1 recording)")
for y_, t, i in zip(yy, M.train_ms_median, M.infer_ms_median):
    a2.text(t * 1.15, y_ + h / 2, f"{t:.1f} ms", va="center", fontsize=9, color=INK)
    a2.text(i * 1.15, y_ - h / 2, f"{i:.2f} ms" if i < 1 else f"{i:.1f} ms", va="center", fontsize=9, color=INK)
a2.set_yticks(yy, names); a2.set_xscale("log"); a2.set_xlim(0.3, 1000)
a2.set_xlabel("Time (ms, log scale), median")
a2.set_title("(b) Models compared", loc="left", fontsize=10.5, color=INK, pad=34)
a2.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), borderaxespad=0.3, ncol=2, fontsize=9)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="x", color=RULE, lw=0.6); a.set_axisbelow(True)
fig.text(0.01, -0.04, f"Measured on {info.environment}. CPU only, no GPU. Medians of repeated runs.",
         fontsize=8.5, color=MUTED)
for d in out_dirs:
    fig.savefig(os.path.join(d, "figures", "Fig9_computing_time.png"), dpi=200, bbox_inches="tight", facecolor="white")
print("figure saved")

# ---- Excel sheet ----
for d in out_dirs:
    p = os.path.join(d, "results", "Exo_classifier_results.xlsx")
    wb = load_workbook(p)
    if "Computing_time" in wb.sheetnames: del wb["Computing_time"]
    ws = wb.create_sheet("Computing_time")
    bold = Font(bold=True); hdr = PatternFill("solid", fgColor="E3F0EE")
    r = 1
    ws.cell(r, 1, "Computing time of the pipeline and models").font = Font(bold=True, size=13); r += 1
    ws.cell(r, 1, f"Machine: {info.environment}"); r += 1
    ws.cell(r, 1, "Wall-clock time (time.perf_counter), medians of repeated runs; p95 = 95th percentile."); r += 2
    ws.cell(r, 1, "A. Final model, one recording").font = bold; r += 1
    for c, h_ in enumerate(["Stage", "Median (ms)", "p95 (ms)"], 1):
        ws.cell(r, c, h_).font = bold; ws.cell(r, c).fill = hdr
    r += 1
    for _, s in S.iterrows():
        ws.cell(r, 1, s.stage); ws.cell(r, 2, round(s.ms_median, 3)); ws.cell(r, 3, None if pd.isna(s.ms_p95) else round(s.ms_p95, 3)); r += 1
    ws.cell(r, 1, "Online total (cleaning + features + normalisation + prediction)").font = bold
    ws.cell(r, 2, round(float(info.online_total_ms), 2)).font = bold; r += 1
    ws.cell(r, 1, "Median recording length (s)"); ws.cell(r, 2, round(float(info.median_recording_s), 1)); r += 1
    ws.cell(r, 1, "Feature extraction cost per minute of eye data (ms)"); ws.cell(r, 2, round(float(info.feature_ms_per_minute_of_data), 1)); r += 1
    ws.cell(r, 1, "Speed relative to real time (recording length / processing time)"); ws.cell(r, 2, f"{float(info.realtime_factor):,.0f}x"); r += 2
    ws.cell(r, 1, "B. Models compared (training = one leave-one-person-out fold, 32 recordings; inference = one recording)").font = bold; r += 1
    for c, h_ in enumerate(["Model", "Training median (ms)", "Training p95 (ms)", "Inference median (ms)", "Inference p95 (ms)"], 1):
        ws.cell(r, c, h_).font = bold; ws.cell(r, c).fill = hdr
    r += 1
    for _, m in M.iterrows():
        for c, val in enumerate([m.model, m.train_ms_median, m.train_ms_p95, m.infer_ms_median, m.infer_ms_p95], 1):
            ws.cell(r, c, val if c == 1 else round(val, 3))
        r += 1
    r += 1
    ws.cell(r, 1, "Notes").font = bold; r += 1
    for n in ["Excel loading is only needed for this offline study; a live system reads the eye tracker stream directly.",
              "Training happens once, offline. Only cleaning, features, normalisation and prediction run at use time.",
              "The decision needs a whole recording (about 30 s here). Latency is set by that collection window, not by computing.",
              "Extra Trees is ~40x slower at inference than logistic regression but still far below 1 s."]:
        ws.cell(r, 1, "- " + n); r += 1
    ws.column_dimensions["A"].width = 70
    for col in "BCDE": ws.column_dimensions[col].width = 22
    if "README" in wb.sheetnames:
        rd = wb["README"]; nr = rd.max_row + 1
        rd.cell(nr, 1, "Computing_time"); rd.cell(nr, 2, "Processing and model training/inference times (timing_benchmark.py)")
    wb.save(p)
print("sheet added")
