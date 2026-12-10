"""Figures H1-H6 for the heat analysis (reads ../results/heat, writes ../figures)."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D, FIG = os.path.join(ROOT, "results", "heat"), os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
OFF, ON, INK, MUTED, RULE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#d9d8d4"
HEAT_C, EXO_C = "#b23a48", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.labelcolor": INK, "axes.titlesize": 11})
def clean(a, grid="y"):
    a.spines[["top", "right"]].set_visible(False); a.grid(axis=grid, color=RULE, lw=0.6); a.set_axisbelow(True)
def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig); print(name)

R = pd.read_csv(os.path.join(D, "recording_features_with_order.csv"))
S = pd.read_csv(os.path.join(D, "session_order.csv"))
E = pd.read_csv(os.path.join(D, "paired_effects.csv"))
DH = pd.read_csv(os.path.join(D, "heat_pair_differences.csv"))
O = pd.read_csv(os.path.join(D, "order_effects.csv"))
EB = pd.read_csv(os.path.join(D, "exo_effect_by_temperature.csv"))
T = pd.read_csv(os.path.join(D, "nasa_tlx_effects.csv"))
TM = pd.read_csv(os.path.join(D, "nasa_tlx_condition_means.csv"), index_col=0)

# ---------- H1 session order ----------
fig, a = plt.subplots(figsize=(10, 3.6))
blocks = S.groupby(["pid", "wc"]).agg(pos=("position", "first")).reset_index()
people = sorted(S.pid.unique())
for i, p in enumerate(people):
    y = len(people) - 1 - i
    for _, b in blocks[blocks.pid == p].iterrows():
        exo = b.wc in ("WC2", "WC3"); hot = b.wc in ("WC3", "WC4")
        a.barh(y, 0.92, left=b.pos - 0.46, height=0.62, color=ON if exo else OFF, alpha=0.9,
               hatch="////" if hot else None, edgecolor="white", lw=0)
        a.text(b.pos, y, f"{b.wc}\n{'31' if hot else '22'} °C", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.25", fc=ON if exo else OFF, ec="none"))
a.set_yticks(range(len(people)), people[::-1]); a.set_xticks([1, 2, 3, 4], ["1st", "2nd", "3rd", "4th"])
a.set_xlabel("Order of condition blocks in the session (from recording timestamps)")
a.set_xlim(0.4, 4.6); clean(a, "x"); a.grid(False)
a.legend(handles=[Patch(color=OFF, label="Exo OFF"), Patch(color=ON, label="Exo ON"),
                  Patch(facecolor="#888", hatch="////", edgecolor="white", label="Hot (31 °C)")],
         frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
a.set_title("Condition order per participant", loc="left", pad=30)
save(fig, "FigH1_session_order.png")

# ---------- H2 heat vs exo effect sizes ----------
h = E[E.effect == "heat (31 minus 22 C)"].set_index("feature"); x = E[E.effect == "exo (ON minus OFF)"].set_index("feature")
feats = [f for f in x.index if f in h.index and f != "dur_s"]
order = sorted(feats, key=lambda f: abs(x.loc[f, "dz"]))
fig, a = plt.subplots(figsize=(8.2, 10))
yy = np.arange(len(order))
for f, y in zip(order, yy):
    a.plot([x.loc[f, "dz"], h.loc[f, "dz"]], [y, y], color=RULE, lw=1, zorder=1)
a.scatter(x.loc[order, "dz"], yy, s=[70 if p < .05 else 30 for p in x.loc[order, "p_wilcoxon"]], color=EXO_C,
          label="Exoskeleton (ON − OFF)", zorder=3, edgecolor="white", lw=1)
a.scatter(h.loc[order, "dz"], yy, s=[70 if p < .05 else 30 for p in h.loc[order, "p_wilcoxon"]], color=HEAT_C, marker="D",
          label="Heat (31 − 22 °C)", zorder=3, edgecolor="white", lw=1)
a.axvline(0, color=MUTED, lw=0.8)
a.set_yticks(yy, x.loc[order, "name"]); a.set_xlabel("Paired effect size (Cohen's dz), 20 pairs each")
a.set_xlim(-1.6, 1.6); clean(a, "x")
a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
a.set_title("Effect of heat vs exoskeleton on every eye feature", loc="left", pad=30)
fig.text(0.98, 0.01, "Large markers: p < .05 (uncorrected). After FDR correction: 11 exo effects remain, 0 heat effects.",
         ha="right", fontsize=8.5, color=MUTED)
save(fig, "FigH2_heat_vs_exo_effect_sizes.png")

# ---------- H3 paired plots ----------
show = [("ea_p90", "Eyelid 90th percentile (mm)"), ("ea_mean", "Eyelid mean (mm)"), ("blink_rate", "Blink rate (per min)"),
        ("pd_mean", "Pupil mean (mm)"), ("loss", "Data loss (fraction masked)")]
fig, axes = plt.subplots(1, 5, figsize=(14, 4.2))
for a, (f, lab) in zip(axes, show):
    for (p, t, ex), g in R.groupby(["pid", "task", "exo_state"]):
        v0, v1 = g[g.heat == 0][f].values[0], g[g.heat == 1][f].values[0]
        a.plot([0, 1], [v0, v1], color=ON if ex == "ON" else OFF, alpha=0.75, lw=1.3, marker="o", ms=3.5)
    d = DH[f].dropna(); st = h.loc[f]
    a.set_xticks([0, 1], ["22 °C", "31 °C"]); a.set_xlim(-0.25, 1.25); clean(a)
    a.set_title(f"{lab}\nhigher when hot: {int(st.n_increase)}/{int(st.n_increase + st.n_decrease)}, p = {st.p_wilcoxon:.3f}", fontsize=9.5, loc="left")
fig.legend(handles=[plt.Line2D([], [], color=OFF, marker="o", label="Exo OFF pair"), plt.Line2D([], [], color=ON, marker="o", label="Exo ON pair")],
           frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.01, 0.99))
fig.tight_layout(); save(fig, "FigH3_paired_heat_changes.png")

# ---------- H4 order effects ----------
Z = R.copy()
for f in ["pd_sd", "pd_over_ea", "pd_LminusR", "ea_mean"]:
    Z[f] = Z[f] - Z.groupby(["pid", "task"])[f].transform("mean")
fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
for a, (f, lab) in zip(axes, [("pd_sd", "Pupil SD"), ("pd_LminusR", "Pupil left minus right"), ("pd_over_ea", "Pupil / eyelid ratio"), ("ea_mean", "Eyelid mean")]):
    rng = np.random.default_rng(0)
    jit = Z.position + rng.uniform(-0.12, 0.12, len(Z))
    a.scatter(jit, Z[f], c=[HEAT_C if hh else "#8c8b86" for hh in Z.heat], s=22, alpha=0.85, edgecolor="white", lw=0.5)
    mm = Z.groupby("position")[f].mean(); a.plot(mm.index, mm.values, color=INK, lw=2)
    o = O.set_index("feature").loc[f]
    a.set_title(f"{lab}\nrho = {o.rho_position:.2f}, q = {o.q_position:.3f}", fontsize=9.5, loc="left")
    a.set_xticks([1, 2, 3, 4], ["1st", "2nd", "3rd", "4th"]); a.axhline(0, color=MUTED, lw=0.6); clean(a)
axes[0].set_ylabel("Value relative to the person's\naverage for that task")
fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", color="#8c8b86", label="22 °C recording"),
                    plt.Line2D([], [], ls="", marker="o", color=HEAT_C, label="31 °C recording"),
                    plt.Line2D([], [], color=INK, lw=2, label="Mean per block position")],
           frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.01, 0.99))
fig.supxlabel("Block position in the session", fontsize=10, color=INK)
fig.tight_layout(); save(fig, "FigH4_time_on_session_effects.png")

# ---------- H5 exo effect by temperature ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.35))
f5 = ["ea_mean", "ea_p90", "blink_rate", "ibi_cv", "pd_kurt", "pd_mean"]
w = 0.36; yy = np.arange(len(f5))[::-1]
for k, (tmp, col) in enumerate([("22 C", "#7a7974"), ("31 C", HEAT_C)]):
    v = EB[EB.temperature == tmp].set_index("feature").loc[f5, "exo_dz"]
    a1.barh(yy + (w / 2 + 0.02) * (1 if k == 0 else -1), v, height=w, color=col, label=tmp.replace(" C", " °C"))
a1.set_yticks(yy, EB.set_index("feature").loc[f5, "name"].drop_duplicates()); a1.axvline(0, color=MUTED, lw=0.8)
a1.set_xlabel("Exoskeleton effect size (dz, ON − OFF), 10 pairs per temperature"); clean(a1, "x")
a1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
a1.set_title("(a) Exoskeleton effect is weaker in the heat (eyelid, blink rate)", loc="left", pad=28)
a2.bar([0, 1], [19 / 20 * 100, 14 / 20 * 100], color=["#7a7974", HEAT_C], width=0.55)
for i_, (v, t) in enumerate([(95, "19/20"), (70, "14/20")]): a2.text(i_, v + 2, f"{v}%\n({t})", ha="center", fontsize=10)
a2.axhline(50, color=MUTED, ls="--", lw=0.8); a2.text(-0.25, 52, "chance", fontsize=8.5, color=MUTED, ha="left")
a2.set_xticks([0, 1], ["22 °C", "31 °C"]); a2.set_ylim(0, 112); a2.set_ylabel("Exo ON/OFF accuracy (%)"); clean(a2)
a2.set_title("(b) Exo classifier accuracy", loc="left", pad=28)
save(fig, "FigH5_exo_effect_by_temperature.png")

# ---------- H6 NASA-TLX ----------
sc = ["Mental Demand", "Physical Demand", "Temporal Demand", "Performance", "Effort", "Frustration", "TLX mean"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.45))
cols = {"WC1": "#8fb4e6", "WC2": "#f3a77e", "WC3": ON, "WC4": OFF}
bw = 0.2; xx = np.arange(len(sc))
for k, wc in enumerate(["WC1", "WC4", "WC2", "WC3"]):
    lab = {"WC1": "WC1 OFF 22 °C", "WC4": "WC4 OFF 31 °C", "WC2": "WC2 ON 22 °C", "WC3": "WC3 ON 31 °C"}[wc]
    a1.bar(xx + (k - 1.5) * bw, TM.loc[wc, sc], width=bw - 0.02, color=cols[wc], label=lab, hatch="///" if wc in ("WC3", "WC4") else None, edgecolor="white", lw=0)
a1.set_xticks(xx, ["Mental\ndemand", "Physical\ndemand", "Temporal\ndemand", "Perfor-\nmance", "Effort", "Frus-\ntration", "TLX\nmean"], fontsize=9); a1.set_ylabel("Mean rating (0–10)"); clean(a1)
a1.legend(frameon=False, ncol=4, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0))
a1.set_title("(a) NASA-TLX by condition (5 participants × 2 tasks)", loc="left", pad=28)
ht = T[T.effect.str.startswith("heat")].set_index("name").loc[sc]; ex = T[T.effect.str.startswith("exo")].set_index("name").loc[sc]
yy = np.arange(len(sc))[::-1]
a2.scatter(ex.mean_diff, yy, color=EXO_C, s=[70 if p < .05 else 30 for p in ex.p_wilcoxon], label="Exo (ON − OFF)", zorder=3)
a2.scatter(ht.mean_diff, yy, color=HEAT_C, marker="D", s=[70 if p < .05 else 30 for p in ht.p_wilcoxon], label="Heat (31 − 22 °C)", zorder=3)
a2.axvline(0, color=MUTED, lw=0.8); a2.set_yticks(yy, sc); a2.set_xlabel("Mean paired difference (rating points)"); clean(a2, "x")
a2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
a2.set_title("(b) Paired effects", loc="left", pad=28)
fig.text(0.99, -0.03, "Large markers: p < .05. 'Performance' in the updated file: higher = worse perceived performance.", ha="right", fontsize=8.5, color=MUTED)
save(fig, "FigH6_nasa_tlx.png")
