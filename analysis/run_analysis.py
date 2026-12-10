"""Independent cross-check: trial-level mixed models + within-person permutation tests.
Condition map (given by user): WC1 N/noExo, WC2 N/Exo, WC3 H/Exo, WC4 H/noExo.
Run:  python run_analysis.py   (writes CSVs + summary.txt next to this script)
"""
import glob, os, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("EXO_RAW_DATA", os.path.join(os.path.dirname(HERE), "data", "raw"))  # raw PP?_MH-TR*.xlsx (not shipped)
RNG = np.random.default_rng(7)
FS = 200.0
MAP = {"WC1": (0, 0), "WC2": (1, 0), "WC3": (1, 1), "WC4": (0, 1)}  # (exo, heat)
WIN, STEP = 5.0, 2.5


def data_files():
    """One workbook per participant; a '(Updated)' version replaces the original when present."""
    files = {}
    for f in sorted(glob.glob(os.path.join(DATA, "PP?_MH-TR*.xlsx"))):
        name = os.path.basename(f)
        if name.startswith("~$"):
            continue
        pid = name[:3]
        if pid not in files or "(Updated)" in name:
            files[pid] = f
    return [files[p] for p in sorted(files)]


def load_sheets(f):
    """Read all sheets; normalise names like 'WC1_MH' to 'WC1-MH'."""
    return {k.replace("_", "-"): v for k, v in pd.read_excel(f, sheet_name=None).items()}


def clean_trial(df):
    t = (df["timestamp [ns]"].astype(float).values - float(df["timestamp [ns]"].iloc[0])) / 1e9
    L = df["pupil diameter left [mm]"].astype(float).values
    R = df["pupil diameter right [mm]"].astype(float).values
    EL = df["eyelid aperture left [mm]"].astype(float).values
    ER = df["eyelid aperture right [mm]"].astype(float).values
    # regular 200 Hz grid; mark grid points far from a real sample as missing
    g = np.arange(0, t[-1], 1 / FS)
    idx = np.searchsorted(t, g).clip(1, len(t) - 1)
    near = np.minimum(abs(t[idx] - g), abs(t[idx - 1] - g))
    missing = near > 0.03
    out = {}
    for k, v in dict(L=L, R=R, EL=EL, ER=ER).items():
        out[k] = np.interp(g, t, v)
    ea = (out["EL"] + out["ER"]) / 2
    return g, out, ea, missing


def trial_signals(df, ea_ref):
    g, o, ea, missing = clean_trial(df)
    blink = ea < 0.5 * ea_ref
    pad = int(0.1 * FS)
    k = np.convolve(blink.astype(float), np.ones(2 * pad + 1), "same") > 0
    bad = k | missing
    # speed (MAD) outlier on each eye
    for e in ("L", "R"):
        v = o[e]
        sp = np.abs(np.gradient(v)) * FS
        thr = np.median(sp) + 6 * np.median(np.abs(sp - np.median(sp))) * 1.4826
        bad |= sp > thr
        bad |= (v < 1.5) | (v > 8)
    pdm = (o["L"] + o["R"]) / 2
    pdm = np.where(bad, np.nan, pdm)
    asym = np.where(bad, np.nan, np.abs(o["L"] - o["R"]))
    return g, pdm, asym, ea, blink, bad


def feats(pdm, asym, ea, blink, bad, ea_ref):
    n_bl = np.sum(np.diff(blink.astype(int)) == 1)
    dur = len(ea) / FS
    ok = ~np.isnan(pdm)
    return dict(
        pd_mean=np.nanmean(pdm) if ok.any() else np.nan,
        pd_sd=np.nanstd(pdm) if ok.any() else np.nan,
        pd_asym=np.nanmean(asym) if ok.any() else np.nan,
        ea_mean=np.mean(ea),
        ea_sd=np.std(ea),
        blink_rate=n_bl / dur * 60,
        perclos=np.mean(ea < 0.5 * ea_ref),
        loss=np.mean(bad),
        dur=dur,
    )


def main():
    rows, wrows = [], []
    for f in data_files():
        pid = os.path.basename(f)[:3]
        sheets = load_sheets(f)
        # participant reference eyelid opening = median over all its trials
        ea_ref = np.median(np.concatenate(
            [((d["eyelid aperture left [mm]"] + d["eyelid aperture right [mm]"]) / 2).values for d in sheets.values()]))
        order = sorted(sheets, key=lambda s: float(sheets[s]["timestamp [ns]"].iloc[0]))
        # session position by start time of the MH trial
        mh_sorted = [s for s in order if s.endswith("MH")]
        pos = {s.split("-")[0]: i + 1 for i, s in enumerate(mh_sorted)}
        dup = {}
        for s, d in sheets.items():
            key = (len(d), str(d["timestamp [ns]"].iloc[0]))
            dup.setdefault(key, []).append(s)
        dups = {s for v in dup.values() if len(v) > 1 for s in v[1:]} if any(len(v) > 1 for v in dup.values()) else set()
        # keep the first (chronologically earlier-named) copy, flag the rest
        for s, d in sheets.items():
            wc, task = s.split("-")
            exo, heat = MAP[wc]
            g, pdm, asym, ea, blink, bad = trial_signals(d, ea_ref)
            ft = feats(pdm, asym, ea, blink, bad, ea_ref)
            ft.update(pid=pid, wc=wc, task=task, exo=exo, heat=heat, tr=int(task == "TR"),
                      order=pos[wc], duplicate=int(s in dups))
            rows.append(ft)
            step, w = int(STEP * FS), int(WIN * FS)
            for a in range(0, len(ea) - w + 1, step):
                sl = slice(a, a + w)
                wf = feats(pdm[sl], asym[sl], ea[sl], blink[sl], bad[sl], ea_ref)
                wf.update(pid=pid, wc=wc, task=task, exo=exo, heat=heat, tr=int(task == "TR"),
                          order=pos[wc], duplicate=int(s in dups))
                wrows.append(wf)
    T = pd.DataFrame(rows)
    W = pd.DataFrame(wrows)
    T.to_csv(os.path.join(HERE, "trial_features.csv"), index=False)
    W.to_csv(os.path.join(HERE, "window_features.csv"), index=False)

    out = []
    P = out.append
    P("TRIALS: %d (duplicates flagged: %s)" % (len(T), T.loc[T.duplicate == 1, ["pid", "wc", "task"]].values.tolist()))
    P("Data loss (fraction of samples masked) per trial: median %.3f, max %.3f" % (T.loss.median(), T.loss.max()))
    P(T.groupby(["pid"])["loss"].agg(["mean", "max"]).round(3).to_string())
    P("")
    D = T[T.duplicate == 0].copy()
    P("Analysis set: %d trials (duplicate trial removed)" % len(D))
    D["inter_eh"] = D.exo * D.heat

    feats_list = ["pd_mean", "pd_sd", "ea_mean", "blink_rate", "perclos"]
    # --- mixed models (random intercept per person)
    P("\n=== MIXED MODELS: feature ~ exo*heat*tr + order + (1|pid) ===")
    mm = []
    for y in feats_list:
        try:
            m = smf.mixedlm(f"{y} ~ exo*heat*tr + order", D.dropna(subset=[y]), groups="pid").fit(reml=True)
            for term in m.params.index:
                if term in ("Intercept", "Group Var"):
                    continue
                mm.append(dict(feature=y, term=term, coef=m.params[term], se=m.bse[term], p=m.pvalues[term]))
        except Exception as e:
            P(f"{y}: failed {e}")
    mm = pd.DataFrame(mm)
    mm.to_csv(os.path.join(HERE, "mixed_models.csv"), index=False)
    P(mm.round(3).to_string(index=False))

    # --- within-person permutation tests on trial level
    CONDS = [(0, 0), (1, 0), (1, 1), (0, 1)]  # WC1..WC4 -> (exo, heat)

    def perm(df, y, name, n=5000, subset=None):
        if subset is not None:
            df = df[df.tr == subset]
        people = []
        for pid, g in df.dropna(subset=[y]).groupby("pid"):
            sess = g.wc.map(lambda w: int(w[2]) - 1).values
            people.append((g[y].values, sess, g.tr.values, g.exo.values, g.heat.values))
        per = np.array([yv[{"task": tr, "exo": exo, "heat": heat}[name] == 1].mean()
                        - yv[{"task": tr, "exo": exo, "heat": heat}[name] == 0].mean()
                        for yv, sess, tr, exo, heat in people])
        obs = per.mean()
        cnt = 0
        for _ in range(n):
            d = []
            for yv, sess, tr, exo, heat in people:
                if name == "task":
                    flip = RNG.random(4) < 0.5
                    lab = np.where(flip[sess], 1 - tr, tr)
                else:
                    sh = RNG.permutation(4)
                    lab = np.array([CONDS[sh[k]][0 if name == "exo" else 1] for k in range(4)])[sess]
                d.append(yv[lab == 1].mean() - yv[lab == 0].mean())
            cnt += abs(np.mean(d)) >= abs(obs) - 1e-12
        return obs, per, (cnt + 1) / (n + 1)

    P("\n=== WITHIN-PERSON PERMUTATION (trial level, 5000 shuffles; permuting whole sessions) ===")
    res = []
    for y in feats_list:
        for name, sub in [("exo", None), ("heat", None), ("task", None), ("exo", 0), ("exo", 1), ("heat", 0), ("heat", 1)]:
            lab = name + ("" if sub is None else (" [MH only]" if sub == 0 else " [TR only]"))
            obs, per, p = perm(D, y, name, subset=sub)
            res.append(dict(feature=y, effect=lab, mean_diff=obs, n_pos=int((per > 0).sum()), n_people=int(np.isfinite(per).sum()),
                            p_perm=p, per_person=np.round(per, 3).tolist()))
    R = pd.DataFrame(res)
    R.to_csv(os.path.join(HERE, "permutation_tests.csv"), index=False)
    P(R.drop(columns="per_person").round(3).to_string(index=False))
    # multiple testing across the 5 features x 3 primary effects
    prim = R[R.effect.isin(["exo", "heat", "task"])].copy()
    prim["p_holm"] = np.minimum(1, prim.p_perm.rank(method="first").pipe(lambda r: 0) + 0)  # placeholder
    ps = prim.p_perm.values
    o = np.argsort(ps)
    m = len(ps)
    holm = np.empty(m)
    run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * ps[i])
        holm[i] = min(1, run)
    prim["p_holm"] = holm
    P("\nPrimary effects with Holm correction (15 tests):")
    P(prim[["feature", "effect", "mean_diff", "n_pos", "p_perm", "p_holm"]].round(3).to_string(index=False))

    # --- sensitivity: eye-asymmetry / data-loss filter
    P("\n=== SENSITIVITY: drop trials with >20% masked samples ===")
    D2 = D[D.loss <= 0.2]
    P("trials kept %d of %d" % (len(D2), len(D)))
    for y in ["pd_mean"]:
        m2 = smf.mixedlm(f"{y} ~ exo*heat*tr + order", D2, groups="pid").fit(reml=True)
        P(pd.DataFrame({"coef": m2.params, "p": m2.pvalues}).round(3).to_string())
    P("\n=== Variance share of pd_mean (person ICC from null model) ===")
    m0 = smf.mixedlm("pd_mean ~ 1", D, groups="pid").fit()
    icc = float(m0.cov_re.iloc[0, 0] / (m0.cov_re.iloc[0, 0] + m0.scale))
    P("ICC(person) = %.2f" % icc)
    open(os.path.join(HERE, "summary.txt"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
