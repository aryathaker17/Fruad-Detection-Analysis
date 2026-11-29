"""
09_figures.py - FIN 611 fraud detection research project

Builds the five figures for the paper from the saved JSON tables and the
processed sample. Nothing is recomputed from the models: every number
plotted here was produced by 05_cost.py, 07_h2_test.py or 08_rq3_spread.py
and is read back off disk, so the figures cannot drift from the tables.

Output: results/figures/*.png at 300 dpi.

DESIGN DECISIONS, SO THEY ARE DELIBERATE RATHER THAN DEFAULT

  Colour is assigned by the JOB it does, not picked for variety.

    * Figures 1 and 4 distinguish things with no natural order - F1 versus
      AUPRC, the F1-best versus the cost-best condition - so they use
      CATEGORICAL hues: blue #0072B2 and vermillion #D55E00, from the
      Okabe-Ito set designed for colour-vision deficiency.
    * Figures 3 and 5 distinguish ORDERED magnitudes - rising review fee,
      rising inequality - so they use a SEQUENTIAL single-hue ramp running
      light to dark. Rainbow colours would throw away the ordering, which
      is the whole message of those two figures.
    * Figure 4's ten unremarkable conditions are mid-grey #999999 so the
      two highlighted ones carry the eye.

  Those choices were checked rather than eyeballed. Simulating protanopia,
  deuteranopia and tritanopia (Machado 2009) and measuring OKLab distance
  between every pair gives a worst-case separation of 21.9 for the
  categorical pair and 18.1 for grey against vermillion, all far above the
  threshold of 8 where a pair becomes hard to tell apart. The sequential
  ramps darken monotonically and keep at least 2.57:1 contrast against
  white, so even the lightest line is legible in print.

  Every multi-series figure also varies MARKER or LINE STYLE, not colour
  alone. A reader with colour-vision deficiency, a greyscale printout or a
  photocopy still gets the full figure. This is also why the sequential
  ramps are ordered by lightness: in greyscale they remain correctly ranked.

  No seaborn, no styling packages - rcParams are set explicitly below so the
  figures look the same on any machine.

Run from anywhere:  python src/09_figures.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no display needed; write straight to file
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "sample.parquet"

DPI = 300

# ---- the validated palette -------------------------------------------
CAT_A = "#0072B2"      # blue        - F1, and the cost-best condition
CAT_B = "#D55E00"      # vermillion  - AUPRC, and the F1-best condition
NEUTRAL = "#999999"    # mid-grey    - unhighlighted conditions
INK = "#222222"        # text and axes
GRID = "#D9D9D9"       # recessive gridlines
ZERO_LINE = "#444444"

# Sequential ramps, light to dark, sampled from Blues over a range whose
# light end still reaches 2.57:1 contrast on white.
SEQ_5 = ["#64a9d3", "#4090c5", "#2272b6", "#0b559f", "#083776"]
SEQ_4 = ["#64a9d3", "#3888c1", "#1562a9", "#083c7d"]

MARKERS_5 = ["o", "s", "^", "D", "v"]
LINESTYLES_4 = ["-", "--", "-.", ":"]

# Figure 5 cannot show the full range: at gamma = 4 the smallest fraud is
# worth about 7e-9 dollars, so an honest full-range log axis would span
# thirteen decades and crush every distribution into a spike. The axis is
# clipped here and the share of mass falling off the left edge is printed
# into the legend, so nothing is hidden.
FIG5_XMIN = 1e-6
FIG5_XMAX = 1e4


def setup_rcparams() -> None:
    """Explicit plotting defaults. No seaborn, no external style sheets."""
    plt.style.use("default")
    plt.rcParams.update({
        "figure.figsize": (7.5, 5.0),
        "figure.dpi": 110,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,       # recessive axes: only the two we need
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,         # gridlines behind the data, never over
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.edgecolor": GRID,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,         # thin marks, but visible at 300 dpi
        "lines.markersize": 6,
    })


def load_json(name: str) -> dict:
    path = TABLE_DIR / name
    if not path.exists():
        raise SystemExit(
            f"missing {path.relative_to(PROJECT_ROOT)} - run the earlier "
            f"scripts first")
    return json.loads(path.read_text())


def save(fig, filename: str) -> Path:
    """Write one figure and report where it went."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  wrote {path}")
    return path


def dollar_axis(ax, axis: str = "y") -> None:
    """Format an axis as whole dollars with thousands separators."""
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def fee_axis(ax, fees) -> None:
    """Log fee axis labelled with the actual fees rather than powers of ten."""
    ax.set_xscale("log")
    ax.set_xticks(list(fees))
    ax.set_xticklabels([f"${f:g}" for f in fees])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


# ----------------------------------------------------------------------
# Figure 1 - rank agreement against review fee
# ----------------------------------------------------------------------
def figure_1() -> Path:
    """
    Spearman rho against the review fee, with the fitted linear trends.

    The point of the figure is the SHAPE: both series climb across the whole
    fee range instead of arching over a mid-range peak, which is what H2
    predicted. Overlaying the straight-line fits from 07_h2_test.py makes
    that visible - a quadratic would have been drawn as a curve, and the
    fitted curvature was indistinguishable from zero, so straight lines are
    what the data support.
    """
    sweep = load_json("fee_sweep_dense.json")
    h2 = load_json("h2_test.json")

    fees = np.array([r["fee"] for r in sweep["rows"]], dtype=float)
    series = [
        ("F1 vs cost", np.array([r["rho_f1_cost"] for r in sweep["rows"]]),
         CAT_A, "o"),
        ("AUPRC vs cost",
         np.array([r["rho_auprc_cost"] for r in sweep["rows"]]), CAT_B, "s"),
    ]

    fig, ax = plt.subplots()
    grid = np.geomspace(fees.min(), fees.max(), 200)

    for label, values, colour, marker in series:
        ax.plot(fees, values, marker=marker, color=colour, label=label,
                markerfacecolor="white", markeredgewidth=1.6, zorder=3)

        # The matching fit from h2_test.json, keyed by whichever result name
        # mentions this metric.
        key = next(k for k in h2["results"]
                   if ("F1" in k) == label.startswith("F1"))
        terms = h2["results"][key]["linear"]["terms"]
        b0, b1 = terms["const"]["coef"], terms["log_fee"]["coef"]
        r2 = h2["results"][key]["linear"]["r_squared"]
        ax.plot(grid, b0 + b1 * np.log(grid), linestyle="--", linewidth=1.4,
                color=colour, alpha=0.75, zorder=2,
                label=f"   fitted trend (slope {b1:+.3f}, "
                      f"$R^2$ = {r2:.2f})")

    fee_axis(ax, [0.25, 0.5, 1, 2, 5, 10, 25, 50])
    ax.set_xlabel("Review fee per flagged transaction (log scale)")
    ax.set_ylabel("Spearman's $\\rho$ between metric rank and cost rank")
    ax.set_title("Rank agreement rises with the review fee\n"
                 "it does not peak at intermediate fees")
    ax.legend(loc="lower right")
    ax.annotate("higher = the metric ranks conditions\nmore like cost does",
                xy=(0.02, 0.96), xycoords="axes fraction", fontsize=8.5,
                color=INK, va="top", ha="left")
    return save(fig, "fig1_rank_agreement_vs_fee.png")


# ----------------------------------------------------------------------
# Figure 2 - regret against review fee
# ----------------------------------------------------------------------
def figure_2() -> Path:
    """
    Mean nested regret against the review fee, with fold-to-fold spread.

    Error bars are one standard deviation across the 15 held-out folds, not
    a standard error: the figure is showing how much the penalty VARIES from
    fold to fold, which is the honest picture of how reliable it is. They
    cross zero at the cheap end, which is why the zero line is drawn - some
    folds genuinely come out negative, meaning choosing on F1 happened to be
    cheaper there.
    """
    cost = load_json("cost_comparison_all_conditions.json")
    fees = [float(f) for f in cost["fees"]]
    means = np.array([cost["results"][str(f)]["nested_regret_mean"]
                      for f in fees])
    sds = np.array([cost["results"][str(f)]["nested_regret_sd"] for f in fees])

    fig, ax = plt.subplots()
    ax.axhline(0.0, color=ZERO_LINE, linewidth=1.0, linestyle="-", zorder=2)
    # Anchored bottom-right: the series runs along the top-left of the zero
    # line and the $25 error bar stops above it, so this corner is clear.
    ax.annotate("zero: choosing on F1 costs nothing extra",
                xy=(fees[-1], 0), xytext=(-6, -16),
                textcoords="offset points", fontsize=8.5, color=ZERO_LINE,
                ha="right", va="top")

    ax.errorbar(fees, means, yerr=sds, color=CAT_A, marker="o",
                markerfacecolor="white", markeredgewidth=1.6,
                capsize=4, capthick=1.2, elinewidth=1.2, zorder=3)

    fee_axis(ax, fees)
    dollar_axis(ax, "y")
    ax.set_xlabel("Review fee per flagged transaction (log scale)")
    ax.set_ylabel("Mean nested regret per 100,000 transactions")
    ax.set_title("The cost of selecting a model by F1 grows with the "
                 "review fee\nbars show one SD across the 15 held-out folds")
    return save(fig, "fig2_regret_vs_fee.png")


# ----------------------------------------------------------------------
# Figure 3 - regret against inequality in fraud amounts
# ----------------------------------------------------------------------
def figure_3() -> Path:
    """
    Mean regret against the Gini coefficient of fraud amounts, by fee.

    The H3 figure. Each line is one review fee; moving right along a line
    means the same models and predictions priced against a more unequal
    distribution of fraud losses. Lines are coloured on a light-to-dark ramp
    because the fee is an ordered quantity, and each carries its own marker
    so the figure survives greyscale printing.
    """
    rq3 = load_json("rq3_spread.json")
    fees = [float(f) for f in rq3["fees"]]
    versions = sorted(rq3["versions"], key=lambda v: rq3["versions"][v]["gini"])
    ginis = [rq3["versions"][v]["gini"] for v in versions]

    fig, ax = plt.subplots()
    for i, fee in enumerate(fees):
        values = [next(r["mean_regret"] for r in rq3["rows"]
                       if r["version"] == v and r["fee"] == fee)
                  for v in versions]
        ax.plot(ginis, values, marker=MARKERS_5[i], color=SEQ_5[i],
                label=f"${fee:,.2f}", markerfacecolor="white",
                markeredgewidth=1.5, zorder=3)

    ax.set_xticks(ginis)
    ax.set_xticklabels([
        f"{g:.3f}\n{v.replace('_', ' ')}\n$\\gamma$ = {rq3['versions'][v]['gamma']:g}"
        for g, v in zip(ginis, versions)])
    dollar_axis(ax, "y")
    ax.set_xlabel("Gini coefficient of fraud amounts "
                  "(total fraud exposure held constant)")
    ax.set_ylabel("Mean nested regret per 100,000 transactions")
    ax.set_title("The more unequal the fraud amounts, the more it costs "
                 "to select by F1")
    ax.legend(loc="upper left", title="Review fee", title_fontsize=9)

    # The real data sits inside the sampled range, not at an endpoint -
    # worth marking so the reader sees the experiment brackets reality.
    real_g = rq3["versions"]["real"]["gini"]
    ax.axvline(real_g, color=NEUTRAL, linewidth=1.0, linestyle=":", zorder=1)
    ax.annotate("actual data", xy=(real_g, 0.97), xycoords=("data",
                "axes fraction"), fontsize=8.5, color=INK, ha="center",
                va="top", rotation=0,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor=GRID, linewidth=0.6))
    return save(fig, "fig3_regret_vs_gini.png")


# ----------------------------------------------------------------------
# Figure 4 - metric rank against cost rank
# ----------------------------------------------------------------------
def figure_4() -> Path:
    """
    Every condition's AUPRC rank against its cost rank, at the $3 fee.

    The diagonal is where a condition would fall if the two criteria agreed
    perfectly. Distance from it is disagreement, and the direction matters:
    below the line a condition is cheaper than its AUPRC rank implies, above
    it the metric flatters it.

    Condition names are shortened to fit twelve labels on one axis. The key
    is printed under the figure rather than left to the reader to guess.
    """
    cost = load_json("cost_comparison_all_conditions.json")
    fee = 3.0
    block = cost["results"][str(fee)]
    names = cost["conditions"]
    auprc_rank = block["auprc_rank"]
    cost_rank = block["cost_rank"]
    f1_best, cost_best = block["f1_best"], block["cost_best"]

    def short(name: str) -> str:
        model, strategy = name.split("__")
        models = {"logreg": "LR", "xgb": "XGB", "rf": "RF"}
        strategies = {"none": "none", "class_weight": "cw",
                      "smote": "smote", "undersample": "under"}
        return f"{models.get(model, model)}/{strategies.get(strategy, strategy)}"

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    n = len(names)

    ax.plot([0.5, n + 0.5], [0.5, n + 0.5], color=ZERO_LINE, linewidth=1.0,
            linestyle="--", zorder=2, label="perfect agreement")

    for name, xr, yr in zip(names, auprc_rank, cost_rank):
        if name == cost_best:
            colour, marker, size, edge, z = CAT_A, "D", 130, INK, 5
        elif name == f1_best:
            colour, marker, size, edge, z = CAT_B, "s", 130, INK, 5
        else:
            colour, marker, size, edge, z = NEUTRAL, "o", 70, "white", 3
        ax.scatter(xr, yr, s=size, color=colour, marker=marker,
                   edgecolors=edge, linewidths=1.2, zorder=z)

        # Nudge labels off the diagonal, but keep them inside the axes:
        # a point on the bottom row has no room beneath it for its label,
        # and one on the top row has none above.
        if yr <= 1.5:
            offset = 12
        elif yr >= n - 1.5:
            # Both of the top two rows go below. Sending only the very top
            # row down leaves it pointing at the row beneath, whose label is
            # pointing up - the two then overlap.
            offset = -18
        else:
            offset = 12 if yr >= xr else -18
        ax.annotate(short(name), xy=(xr, yr), xytext=(0, offset),
                    textcoords="offset points", fontsize=8, ha="center",
                    color=INK,
                    fontweight="bold" if name in (f1_best, cost_best)
                    else "normal")

    # Legend entries for the two highlighted roles.
    ax.scatter([], [], s=130, color=CAT_A, marker="D", edgecolors=INK,
               linewidths=1.2, label=f"cost-best  ({short(cost_best)})")
    ax.scatter([], [], s=130, color=CAT_B, marker="s", edgecolors=INK,
               linewidths=1.2, label=f"F1-best  ({short(f1_best)})")
    ax.scatter([], [], s=70, color=NEUTRAL, marker="o", edgecolors="white",
               linewidths=1.2, label="other conditions")

    ax.set_xlim(0.3, n + 0.7)
    ax.set_ylim(0.3, n + 0.7)
    ax.set_xticks(range(1, n + 1))
    ax.set_yticks(range(1, n + 1))
    ax.set_xlabel("AUPRC rank  (1 = best ranking quality)")
    ax.set_ylabel("Cost rank  (1 = cheapest to operate)")
    ax.set_title(f"Ranking quality and operating cost disagree\n"
                 f"all 12 conditions at a ${fee:,.2f} review fee")
    # Upper left is the one empty corner: the diagonal runs through the
    # middle and the cost-best marker sits at the bottom right.
    ax.legend(loc="upper left")
    ax.set_aspect("equal", adjustable="box")

    fig.text(0.5, -0.02,
             "LR = logistic regression,  XGB = XGBoost,  RF = random forest   |   "
             "cw = class weighting,  under = undersampling,  none = no resampling",
             ha="center", fontsize=8, color=INK)
    return save(fig, "fig4_metric_rank_vs_cost_rank.png")


# ----------------------------------------------------------------------
# Figure 5 - the amount distributions used for RQ3
# ----------------------------------------------------------------------
def figure_5() -> Path:
    """
    The four fraud-amount distributions, on a log axis.

    Rebuilds them from the processed sample using the same transform
    08_rq3_spread.py applies - amount' = c * amount**gamma with c solved so
    the mean is preserved - and reads the gammas out of rq3_spread.json so
    the two scripts cannot disagree about what was run.

    All four distributions have the same mean and therefore the same total
    fraud exposure; the vertical line marks it. Only the spread differs,
    which is exactly the variable RQ3 manipulates.
    """
    rq3 = load_json("rq3_spread.json")
    gammas = rq3["gammas"]
    target_mean = rq3["mean_preserved"]

    if not SAMPLE_PATH.exists():
        raise SystemExit(
            f"missing {SAMPLE_PATH.relative_to(PROJECT_ROOT)}")
    frame = pd.read_parquet(SAMPLE_PATH, columns=["amt", "is_fraud"])
    fraud = frame.loc[frame["is_fraud"] == 1, "amt"].to_numpy(dtype=float)

    versions = sorted(gammas, key=lambda v: rq3["versions"][v]["gini"])

    # A kernel density estimate on log10(amount) rather than a raw histogram.
    # With 2,084 frauds spread over as many as ten decades, fixed bins are
    # mostly noise - neighbouring bins hold a handful of observations each
    # and the curve spikes. Smoothing in log space is also the right move
    # because the x-axis is logarithmic: equal visual width then means equal
    # smoothing, which a linear-space kernel would not give.
    grid_log = np.linspace(np.log10(FIG5_XMIN), np.log10(FIG5_XMAX), 400)
    grid = 10.0 ** grid_log

    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    for i, version in enumerate(versions):
        gamma = gammas[version]
        powered = fraud ** gamma
        values = (target_mean / powered.mean()) * powered

        density = gaussian_kde(np.log10(values))(grid_log)

        # Honest accounting for anything left of the axis.
        clipped = float((values < FIG5_XMIN).mean())
        label = (f"{version.replace('_', ' ')}  "
                 f"($\\gamma$ = {gamma:g}, Gini "
                 f"{rq3['versions'][version]['gini']:.3f})")
        if clipped > 0.0005:
            label += f"\n     {clipped:.1%} falls below the axis"

        ax.plot(grid, density, color=SEQ_4[i], linestyle=LINESTYLES_4[i],
                label=label, zorder=3)
        ax.fill_between(grid, density, color=SEQ_4[i], alpha=0.10, zorder=2)

    ax.axvline(target_mean, color=ZERO_LINE, linewidth=1.2, linestyle="-",
               zorder=4)
    ax.annotate(f"common mean  ${target_mean:,.2f}",
                xy=(target_mean, 0.97), xycoords=("data", "axes fraction"),
                fontsize=8.5, color=INK, ha="right", va="top",
                rotation=90,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor=GRID, linewidth=0.6))

    ax.set_xscale("log")
    ax.set_xlim(FIG5_XMIN, FIG5_XMAX)
    def money_log_tick(value, _):
        """
        Dollars, with powers of ten below $1 so "$0.000001" does not have to
        be counted out. The dollar sign has to be escaped: matplotlib reads
        $...$ as a mathtext region, so an unescaped one opens maths instead
        of printing a currency symbol.
        """
        if value >= 1:
            return f"${value:,.0f}"
        exponent = int(round(np.log10(value)))
        return f"$\\$10^{{{exponent}}}$"

    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(money_log_tick))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Fraud amount (log scale)")
    ax.set_ylabel("Density of frauds (per decade of amount)")
    ax.set_title("The four fraud-amount distributions compared in RQ3\n"
                 "same mean and same total exposure, different spread")
    ax.legend(loc="upper left", fontsize=8.5)
    return save(fig, "fig5_amount_distributions.png")


def main() -> None:
    setup_rcparams()
    print("=" * 78)
    print("09_figures.py - building the paper figures at "
          f"{DPI} dpi")
    print("=" * 78)
    print(f"  output directory: {FIGURE_DIR}")
    print()

    paths = [figure_1(), figure_2(), figure_3(), figure_4(), figure_5()]

    print()
    print(f"  {len(paths)} figures written")
    print("=" * 78)


if __name__ == "__main__":
    main()
