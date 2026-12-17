"""Supplement figures (static PDF, light surface). Palette: default categorical slots in fixed order.

Every figure uses the same canvas (W x H inches) and the same font sizes, and is saved without
tight cropping, so all figures scale identically when included at \\linewidth.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT

FIG = OUT.parents[1] / "figures"
W, H = 7.0, 2.6
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # categorical slots 1-4
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 5,
    "legend.frameon": False, "axes.titlecolor": INK, "axes.titlelocation": "left", "pdf.fonttype": 42,
    "figure.constrained_layout.use": True, "figure.constrained_layout.w_pad": 0.06,
    "figure.constrained_layout.wspace": 0.06,
})


def new(ncols):
    return plt.subplots(1, ncols, figsize=(W, H))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")           # no bbox cropping: identical canvas for every figure
    plt.close(fig)


def ref(ax, y=None, x=None):
    if y is not None:
        ax.axhline(y, color=INK2, lw=1.0, ls=(0, (5, 3)), zorder=1)
    if x is not None:
        ax.axvline(x, color=INK2, lw=1.0, ls=(0, (5, 3)), zorder=1)


def mark(ax, x, y, c, **kw):
    ax.plot(x, y, color=c, marker="o", markeredgecolor="white", markeredgewidth=1.0, **kw)


def end_label(ax, x, y, text, dx=4, dy=0):
    ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points", va="center", fontsize=7.5, color=INK)


def fig_selection():
    th = pd.read_csv(OUT / "theory_selection.csv")
    sd = pd.read_csv(OUT / "selection_depth.csv")
    fig, axes = new(3)
    ax = axes[0]
    fams = [("location, delta=1", "Location shift, δ=1"), ("location, delta=2", "Location shift, δ=2"),
            ("scale, s=1.5", "Scale difference"), ("exp-rate, b=2", "Tail-rate difference")]
    for (f, lab), c in zip(fams, S):
        g = th[th.family == f]
        ax.plot(g.frac, g.LR, color=c, label=lab)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20]); ax.set_yticklabels(["1", "2", "5", "10", "20"]); ax.set_ylim(0.85, 40)
    ax.set_xticks([1, 1e-3, 1e-6, 1e-9]); ax.set_xticklabels(["1", "$10^{-3}$", "$10^{-6}$", "$10^{-9}$"])
    ref(ax, y=1)
    ax.set_xlabel("Fraction of corpus kept in pool"); ax.set_ylabel("Within-pool LR$_U$, τ = 0.8")
    ax.set_title("(a) Theorem C.1, exact curves")
    ax.legend(loc="upper left", ncol=1, handlelength=1.3, labelspacing=0.25, borderaxespad=0.2)
    for ax, year, tag in zip(axes[1:], [2021, 2022], ["b", "c"]):
        for (U, conv, lab), c in zip([("py", "unj0", "Global BM25, unjudged = non-rel."),
                                      ("rb", "unj0", "Pool-local BM25, unjudged = non-rel."),
                                      ("rb", "judged", "Pool-local BM25, judged only")], S):
            g = sd[(sd.year == year) & (sd.U == U) & (sd.conv == conv)].sort_values("k")
            ax.fill_between(g.k, g.LR_U_lo, g.LR_U_hi, color=c, alpha=0.12, lw=0)
            mark(ax, g.k, g.LR_U, c, label=lab)
        ref(ax, y=1)
        ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 500, 1000]); ax.set_xticklabels(["50", "100", "200", "500", "1000"])
        ax.minorticks_off()
        ax.set_ylim(0.6, 4.2); ax.set_xlabel("BM25 pool depth k")
        ax.set_title(f"({tag}) TREC DL'{str(year)[2:]}")
    axes[1].set_ylabel("Estimated LR$_U$, τ = 0.8")
    axes[2].legend(loc="upper left", handlelength=1.3, labelspacing=0.25, borderaxespad=0.2)
    save(fig, "supp_selection")


def fig_simulation():
    sim = pd.read_csv(OUT / "simulation.csv")
    order = ["full", "sparse-top-0.2", "sparse-top-0.05", "sparse-top-0.01"]
    labels = ["All", "Top 20%", "Top 5%", "Top 1%"]
    fig, axes = new(2)
    ax = axes[0]
    for d, c in zip([1.0, 2.0, 3.0], S):
        g = sim[(sim.delta == d) & (sim.lam == 0.0)].set_index("pool").loc[order]
        mark(ax, range(4), g.gain_over_dense_rule, c)
        end_label(ax, 3, g.gain_over_dense_rule.iloc[-1], f"δ = {d:g}", dx=7)
    ref(ax, y=1)
    ax.set_xlim(-0.25, 3.6); ax.set_ylim(0.5, 5.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels); ax.set_xlabel("Pool: documents kept by sparse score")
    ax.set_ylabel("Odds multiplier LR$_U\\,ρ_1/ρ_0$"); ax.set_title("(a) Selection attenuates consensus (λ = 0)")
    ax = axes[1]
    for lam, c in zip([0.0, 0.5, 1.0], S):
        g = sim[(sim.lam == lam) & (sim.pool != "union")]
        ax.errorbar(g.gain_over_dense_rule, g.d_ap, yerr=1.96 * g.d_ap_se, fmt="o", color=c, ms=5,
                    mec="white", mew=1.0, elinewidth=0.8, capsize=0, label=f"λ = {lam:g}")
    ref(ax, y=0); ref(ax, x=1)
    ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 5]); ax.set_xticklabels(["0.5", "1", "2", "5"]); ax.minorticks_off()
    ax.set_ylim(-0.045, 0.075)
    ax.set_xlabel("Odds multiplier LR$_U\\,ρ_1/ρ_0$")
    ax.set_ylabel("ΔAP, consensus − dense seeds")
    ax.set_title("(b) The multiplier predicts the expansion gain")
    ax.legend(title="Shared topicality", title_fontsize=7.5, loc="lower right", labelspacing=0.25)
    save(fig, "supp_simulation")


def fig_partial_id():
    pid = json.load(open(OUT / "partial_id.json"))
    years = [("2021", S[0], "DL'21"), ("2022", S[1], "DL'22")]
    fig, axes = new(3)
    # (a) common-discount curves
    ax = axes[0]
    for year, c, lab in years:
        kc = pid[year]["kappa_curve"]; ks = sorted(kc, key=float)
        ax.plot([float(k) for k in ks], [kc[k]["theta_V"] for k in ks], color=c, label=lab)
    ref(ax, y=1)
    ax.set_xlim(0, 1.02); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_ylim(0.4, 2.6)
    ax.legend(loc="upper right", handlelength=1.3, labelspacing=0.25)
    ax.set_xlabel("Common discount κ on unjudged passages"); ax.set_ylabel("θ$_V$, consensus / dense-rule precision")
    ax.set_title("(a) Under a common discount")
    # (b) forest plot of identified sets
    ax = axes[1]
    rows = []
    for i, (year, c, lab) in enumerate(years):
        base = 1.6 - 1.3 * i
        mj = pid[year]["MJ"]["theta_V"]; im = pid[year]["ci95"]["MJ_theta_V"]
        kap = (pid[year]["MAR"]["theta_V"], pid[year]["unj0"]["theta_V"])
        ax.plot(im, [base] * 2, color=c, lw=1.0)
        ax.plot(mj, [base] * 2, color=c, lw=5, solid_capstyle="butt")
        ax.plot(sorted(kap), [base - 0.45] * 2, color=c, lw=5, solid_capstyle="butt", alpha=0.45)
        rows += [(base, f"{lab}, monotone judging"), (base - 0.45, f"{lab}, common κ")]
    ref(ax, x=1)
    ax.set_yticks([r[0] for r in rows]); ax.set_yticklabels([r[1] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.75, 2.0); ax.set_xlim(0.4, 2.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("θ$_V$")
    ax.set_title("(b) Identified sets")
    ax.annotate("thick: identified set\nthin: Imbens–Manski 95% CI", xy=(0.98, 0.02), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=6.8, color=INK2)
    # (c) breakdown frontier
    ax = axes[2]
    for year, c, lab in years:
        fr = {float(k): v for k, v in pid[year]["breakdown_kappaA_given_kappaD"].items() if v is not None}
        x = sorted(fr); ax.plot(x, [fr[k] for k in x], color=c)
        end_label(ax, 1.0, fr[1.0], lab, dx=4)
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1.0)
    ax.text(0.05, 0.9, "enriched (θ$_V$ > 1)", fontsize=7.5, color=INK, va="top")
    ax.text(1.2, 0.03, "not enriched", fontsize=7.5, color=INK, ha="right")
    ax.set_xlim(0, 1.22); ax.set_ylim(0, 1.0); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("κ$_D$ (dense-only unjudged)"); ax.set_ylabel("κ$_A$ (consensus unjudged)")
    ax.set_title("(c) Breakdown frontier")
    fig.canvas.draw()
    p0, p1 = ax.transData.transform([(0, 0), (1, 1)])
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.annotate("equal discount", xy=(0.55, 0.55), xytext=(-2, 3), textcoords="offset points",
                rotation=ang, rotation_mode="anchor", ha="center", va="bottom", fontsize=6.8, color=INK2)
    save(fig, "supp_partial_id")


def fig_power_blend():
    pc = pd.read_csv(OUT / "power_curves.csv")
    bl = pd.read_csv(OUT / "blend_gamma.csv")
    bg = json.load(open(OUT / "blend_gamma.json"))["bates_granger"]
    fig, axes = new(3)
    ax = axes[0]
    for d, c in zip([0.01, 0.02, 0.03], S):
        g = pc[(pc.year == 2022) & (pc.baseline == "DenseCE") & (pc.delta == d)]
        mark(ax, g.n, g.power, c, label=f"true gain {d:.2f}")
    ref(ax, y=0.8); ref(ax, x=53); ref(ax, x=76)
    for n, lab in [(53, "DL'21"), (76, "DL'22")]:
        ax.annotate(lab, xy=(n, 0.27), xytext=(-3, 0), textcoords="offset points", rotation=90,
                    ha="right", va="center", fontsize=7, color=INK2)
    ax.set_xlim(15, 210); ax.set_xticks([25, 50, 100, 150, 200]); ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", handlelength=1.3, labelspacing=0.25, borderaxespad=0.2)
    ax.set_xlabel("Number of queries"); ax.set_ylabel("Power of randomization test")
    ax.set_title("(a) Power vs. topic-set size")
    for ax, year, tag in zip(axes[1:], [2021, 2022], ["b", "c"]):
        c = bl[bl.year == year].groupby(["first_stage", "gamma"]).ndcg10.mean()
        for (fs, lab), col in zip([("AgreRank", "AgreRank stage 3"), ("Dense", "Dense percentile")], S):
            ax.plot(c.loc[fs].index, c.loc[fs].values, color=col, label=lab)
        gs = bg[f"{year}_AgreRank"]["gamma_star"]
        ref(ax, x=gs)
        lo, hi = c.min(), c.max(); pad = (hi - lo)
        ax.set_ylim(lo - 0.45 * pad, hi + 0.12 * pad)
        ax.annotate(f"γ* = {gs:.2f}", xy=(gs, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", va="top", fontsize=7, color=INK2)
        ax.set_xlabel("Cross-encoder weight γ"); ax.set_title(f"({tag}) Fusion weight, DL'{str(year)[2:]}")
    axes[1].set_ylabel("nDCG@10")
    axes[2].legend(loc="lower center", handlelength=1.3, labelspacing=0.25)
    save(fig, "supp_power_blend")


if __name__ == "__main__":
    fig_selection(); fig_simulation(); fig_partial_id(); fig_power_blend()
    print("ok")
