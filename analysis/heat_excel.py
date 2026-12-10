"""Build results/Heat_analysis_results.xlsx from the CSVs in results/heat."""
import os
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE); D = os.path.join(ROOT, "results", "heat")
OUT = os.path.join(ROOT, "results", "Heat_analysis_results.xlsx")
r = lambda f: pd.read_csv(os.path.join(D, f))

E = r("paired_effects.csv")
key = pd.DataFrame([
    ("Can a model tell hot (31 °C) from normal (22 °C) from one recording?", "No: 13/40 correct (32.5%, chance 50%, permutation p = 0.95)"),
    ("Can it pick the hot one out of a matched pair?", "No: 6/20 pairs (30%, chance 50%, permutation p = 0.93)"),
    ("Any eye feature that changes with heat (paired, 20 pairs)?", "3 eyelid features at p < .05 uncorrected (eyelid 90th pct: wider in 15/20 pairs, p = 0.007); none survive FDR correction (smallest q = 0.24)"),
    ("Same, adjusting for session order (exact 1024-permutation)?", "Eyelid 90th pct p = 0.035 uncorrected; not significant after correction (q = 0.98, family-wise p = 0.39)"),
    ("Does heat change the trend within a recording?", "No: second-half minus first-half change did not differ for any of 6 features (all p > 0.3)"),
    ("Does session order (time in session) change the eye data?", "Yes: 8 of 34 features change with block position after FDR correction (pupil variability and L-R difference fall, eyelid opens more)"),
    ("Does heat change how the exoskeleton shows in the eyes?", "Exo effects on eyelid and blink rate are smaller at 31 °C; exo classifier accuracy 95% at 22 °C vs 70% at 31 °C"),
    ("Does heat change NASA-TLX workload?", "No: heat effects all near zero and non-significant (TLX mean −0.42, p = 0.41). Exo raises frustration (p = 0.022) and worsens perceived performance (p = 0.031)"),
    ("How much hot eye data per recording?", "MH recordings 41–67 s, TR 13–21 s; ~11 min of hot-condition data in total across all participants"),
], columns=["Question", "Answer"])

readme = pd.DataFrame([
    ("Key_findings", "One-line answers to the main questions"),
    ("Session_order", "Order and timing of each recording, from the eye-tracker timestamps"),
    ("Paired_effects", "Every feature: heat effect (hot − normal), exo effect (ON − OFF), and heat within exo OFF / ON. Wilcoxon signed-rank, Cohen's dz, FDR q"),
    ("Heat_pair_differences", "The raw hot − normal difference for each of the 20 pairs"),
    ("Heat_order_adjusted", "Heat effect after adjusting for exo and session position; exact permutation (1024 relabelings)"),
    ("Order_effects", "Correlation of each feature with block position; regression heat + exo + position"),
    ("Within_recording_change", "Second half minus first half of each recording"),
    ("Within_recording_tests", "Heat effect on that within-recording change"),
    ("Heat_detection", "Forced-choice heat classifier result"),
    ("Single_feature_pair_rule", "For each feature: in how many of 20 pairs is the hot recording higher"),
    ("Exo_by_temperature", "Exoskeleton effect size separately at 22 °C and 31 °C"),
    ("NASA_TLX_effects", "Heat and exo paired effects on NASA-TLX scales"),
    ("NASA_TLX_means", "NASA-TLX mean per condition"),
    ("NASA_TLX_data", "NASA-TLX data used (P04 WC3 'F1' row excluded)"),
    ("Recording_features", "All 32 eye features + data loss + order per recording"),
    ("Notes", "Columns: dz = mean difference / SD of differences; n_increase / n_decrease = pairs going up / down; q_fdr = Benjamini-Hochberg corrected p. 'Performance' in the updated NASA-TLX file: higher = worse."),
], columns=["Sheet", "Contents"])

sheets = [("README", readme), ("Key_findings", key), ("Session_order", r("session_order.csv")),
          ("Paired_effects", E), ("Heat_pair_differences", r("heat_pair_differences.csv")),
          ("Heat_order_adjusted", r("heat_order_adjusted_permutation.csv").merge(
              r("order_effects.csv")[["feature", "heat_coef_adj", "heat_p_adj", "q_heat_adj"]].rename(
                  columns={"heat_coef_adj": "ols_heat_coef", "heat_p_adj": "ols_heat_p", "q_heat_adj": "ols_heat_q"}), on="feature")),
          ("Order_effects", r("order_effects.csv")), ("Within_recording_change", r("within_recording_change.csv")),
          ("Within_recording_tests", r("within_recording_change_tests.csv")),
          ("Heat_detection", pd.DataFrame([("Single recording (same setup as exo model)", "13/40", "32.5%", "50%", "0.95"),
                                           ("Forced choice within matched pair", "6/20", "30%", "50%", "0.93")],
                                          columns=["Test", "Correct", "Accuracy", "Chance", "Permutation p"])),
          ("Single_feature_pair_rule", r("single_feature_pair_rule.csv")), ("Exo_by_temperature", r("exo_effect_by_temperature.csv")),
          ("NASA_TLX_effects", r("nasa_tlx_effects.csv")), ("NASA_TLX_means", r("nasa_tlx_condition_means.csv")),
          ("NASA_TLX_data", r("nasa_tlx_long.csv")), ("Recording_features", r("recording_features_with_order.csv"))]
with pd.ExcelWriter(OUT, engine="openpyxl") as w:
    for n, df in sheets:
        df.round(4).to_excel(w, sheet_name=n, index=False)
wb = load_workbook(OUT)
for ws in wb.worksheets:
    for c in ws[1]:
        c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="E3F0EE"); c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    for col in ws.columns:
        L = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
        ws.column_dimensions[col[0].column_letter].width = min(max(10, L + 2), 90)
for n in ("README", "Key_findings"):
    for row in wb[n].iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
wb.save(OUT); print("saved", OUT)
