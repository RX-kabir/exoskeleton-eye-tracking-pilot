# Raw recordings (not included)

The raw Pupil Labs Neon recordings (one Excel workbook per participant, 8 sheets each) are not part of this
anonymous repository. To re-run the pipeline from the raw signals, place the five files here:

```
data/raw/PP1_MH-TR.xlsx   (an updated file named "PP1_MH-TR (Updated).xlsx" is preferred if both exist)
data/raw/PP2_MH-TR.xlsx
data/raw/PP3_MH-TR.xlsx
data/raw/PP4_MH-TR.xlsx
data/raw/PP5_MH-TR.xlsx
```

Each sheet is named `WCx_MH` / `WCx_TR` (`x` = 1-4) and has the columns `timestamp [ns]`,
`pupil diameter left [mm]`, `pupil diameter right [mm]`, `eyelid aperture left [mm]`,
`eyelid aperture right [mm]`. Alternatively set the environment variable `EXO_RAW_DATA` to another folder.

Without the raw files, everything downstream of the feature table (`analysis/exo_deep_features.csv`) still runs; see the main README.
