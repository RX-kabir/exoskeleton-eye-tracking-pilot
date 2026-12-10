# Wearable eye tracking and an active back-support exoskeleton: analysis code and results

Anonymous repository accompanying a manuscript under review. It contains the analysis code, the derived
feature tables, every result table and every figure, so the numbers in the paper can be checked.

## Study in one paragraph

Five participants did two tasks (material handling, **MH**; trunk rotation, **TR**) under four working conditions
while wearing Pupil Labs Neon eye-tracking glasses (200 Hz pupil diameter and eyelid aperture):

| Code | Exoskeleton | Room temperature |
|---|---|---|
| WC1 | off | 22 °C |
| WC2 | on | 22 °C |
| WC3 | on | 31 °C |
| WC4 | off | 31 °C |

5 participants x 4 conditions x 2 tasks = **40 recordings**.

## Headline results and where to find them

| Result | Value | File |
|---|---|---|
| Exoskeleton on/off from one recording, leave-one-participant-out | 33/40 (82.5%), 95% CI 67-93%, permutation p = 0.001 | `results/Exo_classifier_results.xlsx` (Summary, Predictions) |
| Same, with model selection inside the cross-validation (nested) | 32/40 (80.0%) | `analysis/rerun_nested.log` |
| Reference excludes the test recording | 31/40 (77.5%) | `results/Exo_classifier_results.xlsx` |
| Accuracy at 22 °C / 31 °C | 19/20 / 14/20 | `results/Exo_classifier_results.xlsx` (Accuracy_breakdown) |
| Heat (31 vs 22 °C), single recording / forced choice in matched pair | 13/40 (p = 0.95) / 6/20 (p = 0.93) | `analysis/four_class.py`, `results/heat/heat_detection_pairs.csv` |
| Four conditions | 14/40 (35%), chance 25%, p = 0.17 | `analysis/four_class.py` |
| Paired effects of exoskeleton and heat on every feature | 11 exo effects, 0 heat effects after FDR | `results/heat/paired_effects.csv` |
| Session-order effects | 8 of 34 features, FDR q < 0.05 | `results/heat/order_effects.csv` |
| Computing time of the pipeline | about 5.4 ms per recording | `results/Computing_time.xlsx`, `analysis/timing_*.csv` |

`results/Heat_analysis_results.xlsx` has 16 sheets (README sheet inside) with all heat, order, NASA-TLX and
within-recording results.

## Layout

```
analysis/    Python scripts, plus the intermediate tables and logs they produce
data/        nasa_tlx.csv (subjective ratings); data/raw/ is empty (see data/raw/README.md)
results/     result workbooks (.xlsx) and results/heat/*.csv
figures/     Fig1-9 (exoskeleton classifier, computing time) and FigH1-H6 (heat analysis), PNG, 200 dpi
```

## Pipeline

| Step | Script | Needs raw data? | Output |
|---|---|---|---|
| 1. Clean signals, extract 32 features per recording | `exo_deep.py` | yes | `exo_deep_features.csv`, `exo_deep_all_configs.csv` |
| 2. Single-recording classifier, 32 variants | `exo_single.py` | no | `exo_single_results.csv`, `rerun_single.log` |
| 3. Nested selection (fair estimate) | `exo_single_nested.py` | no | `rerun_nested.log` (32/40) |
| 4. Group statistics: mixed models, permutation tests | `run_analysis.py` | yes | `mixed_models.csv`, `permutation_tests.csv`, `trial_features.csv`, `summary.txt` |
| 5. Heat, session order, NASA-TLX, within-recording change | `heat_analysis.py` | yes | `results/heat/*.csv` |
| 6. Heat and four-class classifiers | `four_class.py` | no | printed |
| 7. Heat figures and workbook | `heat_figures.py`, `heat_excel.py` | no | `figures/FigH*.png`, `results/Heat_analysis_results.xlsx` |
| 8. Exoskeleton workbook and figures Fig1-8 | `make_package.py` | yes | `results/rebuilt_package/` |
| 9. Computing-time benchmark | `timing_benchmark.py`, then `python analysis/timing_figure.py .` | yes | `timing_*.csv`, `figures/Fig9_computing_time.png` |

Other scripts are earlier stages kept for transparency: `exo_classifier.py` (five-second windows),
`exo_within_person.py`, `exo_v3.py` and `exo_v3_pairs_check.py` (paired model that was dropped because it needs a second recording at test time).

### Run it

```bash
pip install -r requirements.txt
cd analysis
python exo_single.py            # 33/40 and the other 31 variants (about 2 min)
python exo_single_nested.py     # nested selection, 32/40 (seconds)
python four_class.py            # heat and four-class tests
python heat_figures.py && python heat_excel.py
```

To start from the raw recordings, put the five workbooks in `data/raw/` (see there) and run the steps in order, starting with
`python exo_deep.py` after deleting `analysis/exo_deep_features.csv`. All commands are run from the `analysis/` folder.

## Method summary

- **Cleaning.** Resample to a regular 200 Hz grid; samples more than 30 ms from a real sample are treated as missing;
  blink = eyelid aperture below 50% of the participant's median, padded by 100 ms; pupil values outside 1.5-8 mm and speed
  outliers above 6 median absolute deviations are masked; left and right eyes are averaged. Values are masked or interpolated, never altered.
- **Features.** 32 per recording: 18 pupil, 12 eyelid and blink, 2 pupil-eyelid coupling.
- **Normalisation.** z-score of each feature within participant x task; labels are not used.
- **Classifier.** L2 logistic regression (C = 0.3, balanced class weights, median imputation).
- **Validation.** Leave-one-participant-out (train on 4, test on the 5th). The final setup was the best of 32 variants, so the
  nested result (32/40, 80.0%) is the fairer estimate; both are reported.
- **Group statistics.** Paired Wilcoxon tests over 20 matched pairs, Cohen's dz, Benjamini-Hochberg FDR, exact permutation tests.

## Reproducibility notes

- Re-running from the raw recordings reproduced the shipped feature table exactly (maximum absolute difference 0), the
  33/40 and nested 32/40 results, the group statistics, and the heat analysis.
- Computing times in `timing_*.csv` depend on the machine and vary slightly between runs.
- One NASA-TLX row (participant 4, WC3, subtask "F1") is not part of the design and is excluded in `heat_analysis.py`.
- The updated recording for participant 1 is used (the original file had a duplicated WC4-TR sheet).

## Data availability

Raw recordings are withheld in this anonymous version and can be provided to reviewers on request.
The derived per-recording feature table, all result tables and all code are included.

## License

MIT, see `LICENSE`.
