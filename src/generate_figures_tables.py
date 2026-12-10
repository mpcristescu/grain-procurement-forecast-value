"""Export figures and editable-table data from frozen result artifacts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from evaluate import block_indices

ROOT = Path(__file__).resolve().parents[1]
LABEL = dict(maize="US maize", srw="US SRW wheat", thai5="Thai 5% rice")
COLOR = dict(maize="#0072B2", srw="#D55E00", thai5="#007D64")
MODEL = dict(rw="Persistence", seasonal="Seasonal naïve", mean12="Trailing mean",
             ets="Damped Holt", ridge="Ridge", lgbm="LightGBM", blend="Equal blend",
             jit="Just-in-time", oracle="Perfect foresight", spread_mean="Mean-spread rule",
             spread_q25="Lower-quartile rule", cal1="Calendar, 1 month ahead",
             cal2="Calendar, 2 months ahead", cal3="Calendar, 3 months ahead",
             hist90_1="Historical 0.90, 1 month", hist90_2="Historical 0.90, 2 months",
             hist100_1="Historical 1.00, 1 month", hist100_2="Historical 1.00, 2 months")
ORDER = ["rw", "seasonal", "mean12", "ets", "ridge", "lgbm", "blend"]
SEQUENTIAL = "YlGnBu"
DIVERGING = LinearSegmentedColormap.from_list("loss_gain", ["#A74417", "#FAFAF9", "#00739A"])


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=.075)
    fig.savefig(folder / f"{name}.pdf", facecolor="white", bbox_inches="tight", pad_inches=.075,
                metadata={"Author": "", "Creator": "", "Producer": ""})
    plt.close(fig)


def timeline(output):
    fig, ax = plt.subplots(figsize=(7.1, 2.0), layout="constrained")
    ax.set(xlim=(-2.95, 1.85), ylim=(0, 1), yticks=[])
    ax.axis("off")
    ax.axhline(.47, xmin=.077, xmax=.943, color="#526269", linewidth=1.2)
    x = [-2.46, -1.40, -.25, .75, 1.55]
    labels = [r"$P_{t-2}$ available" + "\nLast usable month", r"$P_{t-1}$ unavailable" + "\nPublication gap",
              "Quantity commitment\nImmediately before " + r"$t$", "Benchmark settlement\nRealized monthly mean",
              r"$P_t$ released" + "\nAfter month " + r"$t$"]
    colors = ["#0072B2", "#858585", "#007D64", "#D55E00", "#858585"]
    for i, (pos, label, color) in enumerate(zip(x, labels, colors, strict=True)):
        upper = i in (0, 2, 4)
        endpoint = .60 if upper else .33
        ax.vlines(pos, min(.47,endpoint), max(.47,endpoint), color=color)
        ax.plot(pos,.47,"o",color=color,markersize=5)
        ax.text(pos, .68 if upper else .24, label, ha="center",
                va="bottom" if upper else "top", fontsize=9, linespacing=1.35)
    save(fig, output, "F01_timing")


def prices_figure(prices, out):
    fig, ax = plt.subplots(figsize=(7.1, 3.2), layout="constrained")
    x = pd.to_datetime(prices["month"])
    split = [pd.Timestamp("2016-01-01"), pd.Timestamp("2020-01-01")]
    ax.axvspan(split[0], split[1], color="#EBEFF3", zorder=0)
    ax.axvspan(split[1], x.iloc[-1], color="#DCE9EE", zorder=0)
    for key in LABEL:
        ax.plot(x, prices[key], lw=1.2, color=COLOR[key], label=LABEL[key])
    for date in split:
        ax.axvline(date, color="#778C97", lw=.65, ls="--")
    ax.set(ylabel="Nominal price (USD/tonne)", xlim=(x.iloc[0], x.iloc[-1]))
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", frameon=False, ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=.22)
    save(fig, out, "F02_observed_prices")


def forecast_figure(fs, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True, layout="constrained")
    series = fs.loc[fs["panel"].eq("wb") & fs["lag"].eq(2)]
    colors = ("#1F2428","#7C858D","#A0A2A4","#D55E00","#009E73","#0072B2","#7B3B76")
    symbols = ("o","x","+","^","P","s","D")
    for ax, item in zip(axes, LABEL, strict=True):
        ax.set_title(LABEL[item], fontsize=10)
        for policy, color, marker in zip(ORDER, colors, symbols, strict=True):
            g = series.loc[series["series"].eq(item) & series["model"].eq(policy)].sort_values("effective_horizon")
            ax.plot(g["effective_horizon"], g["mase"], color=color, marker=marker, markersize=3,
                    lw=1, label=MODEL[policy], ls=":" if policy in ("seasonal","mean12") else "-")
        ax.set_xticks(range(2,8))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("MASE")
    fig.supxlabel("Months from the last available price", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="outside upper center", fontsize=8)
    save(fig, out, "F03_out_of_sample_error")


def rank_figure(ranks, out):
    fig, ax = plt.subplots(figsize=(7.1, 3.35), layout="constrained")
    g = ranks.loc[ranks["panel"].eq("wb") & ranks["rate"].eq(.01) & ranks["capacity"].eq(2)]
    shapes = dict(zip(ORDER, ("o","v","x","^","D","s","P"), strict=True))
    for row in g.itertuples():
        ax.scatter(row.gain_vs_rw_pct, row.gain_vs_selected_naive_pp,
                   color=COLOR[row.series], marker=shapes[row.model], s=34, zorder=3)
    ax.axhline(0, color="#666", ls="--", lw=.85)
    ax.axvline(0, color="#666", ls="--", lw=.85)
    ax.set(xlabel="MASE improvement over persistence (%)",
           ylabel="Cost gain over selected naïve LP (% of JIT)")
    legend = [Line2D([], [], color=COLOR[key], label=label, marker="o", linestyle="None") for key,label in LABEL.items()]
    commodity = ax.legend(handles=legend, frameon=False, loc="best", fontsize=8)
    ax.add_artist(commodity)
    handles = [Line2D([], [], color="#444", marker=shapes[name], linestyle="None", label=MODEL[name]) for name in ORDER]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, fontsize=8)
    save(fig, out, "F04_accuracy_and_cost")


def heatmaps(grid, out):
    fig, axs = plt.subplots(3, 3, figsize=(7.1, 5.9), layout="constrained")
    group = grid.loc[grid["panel"].eq("wb")]
    maximum = max(float(group["gain_naive_pp"].abs().max()), float(group["gain_simple_pp"].abs().max()), .5)
    norm = TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
    largest_oracle = float(group["oracle_headroom_pct"].max())
    keys = ["gain_naive_pp", "gain_simple_pp", "oracle_headroom_pct"]
    heads = ["Tree vs naïve LP", "Tree vs simple policy", "Oracle vs JIT"]
    for i, series in enumerate(LABEL):
        g = group.loc[group["series"].eq(series)]
        for j, (metric, head) in enumerate(zip(keys, heads, strict=True)):
            ax = axs[i,j]
            mat = g.pivot(index="rate", columns="capacity", values=metric).sort_index(ascending=False)
            plot = ax.imshow(mat, aspect="auto", cmap=DIVERGING, norm=norm) if j<2 else ax.imshow(
                mat, aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=largest_oracle)
            if j<2:
                signed = plot
            else:
                oracle = plot
            for a,b in np.ndindex(mat.shape):
                val = mat.iloc[a,b]
                shade = abs(val)/maximum if j<2 else val/largest_oracle
                label = f"{val:.1f}".replace("-", "−") if abs(val)>=.05 else "0.0"
                ax.text(b, a, label, va="center", ha="center", fontsize=7, color="white" if shade>.61 else "#20252A")
            ax.set(yticks=np.arange(5), yticklabels=[f"{100*r:g}" for r in mat.index] if j==0 else [],
                   xticks=np.arange(5), xticklabels=mat.columns.astype(str) if i==2 else [])
            if i==0:
                ax.set_title(head, fontsize=9)
            if j==0:
                ax.set_ylabel(LABEL[series]+"\nHolding rate (%)", fontsize=8)
    fig.colorbar(signed, ax=axs[:,:2], orientation="horizontal", shrink=.85, label="Matched cost gain (% of JIT)")
    fig.colorbar(oracle, ax=axs[:,2], orientation="horizontal", shrink=.85, label="Oracle gain (% of JIT)")
    fig.supxlabel("Closing capacity (months of demand)", fontsize=9)
    save(fig, out, "F05_decision_value")


def inventory_figure(decisions, selection, out):
    subset = decisions.loc[decisions["panel"].eq("wb") & decisions["series"].eq("maize") &
                            decisions["scenario"].eq("grid") & decisions["rate"].eq(.01) & decisions["capacity"].eq(2)]
    comparator = selection["wb"]["simple"]
    labels = dict(jit="#3C4145", lgbm="#0072B2", oracle="#D55E00")
    if comparator != "jit":
        labels[comparator] = "#007D64"
    fig, axes = plt.subplots(2,1, figsize=(7.1,3.8), sharex=True, layout="constrained")
    for name,color in labels.items():
        block = subset.loc[subset["policy"].eq(name)]
        x = pd.to_datetime(block["month"])
        ls = "--" if name=="oracle" else ":" if name=="jit" else "-"
        axes[0].step(x, block["q"], where="mid", color=color, lw=1, ls=ls, label=MODEL[name])
        axes[1].step(x, block["inventory"], where="mid", color=color, lw=1, ls=ls)
    axes[0].set_ylabel("Purchases (tonnes)")
    axes[1].set_ylabel("Closing stock (tonnes)")
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].set_xlim(pd.Timestamp("2019-12-20"), pd.Timestamp("2025-12-16"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    save(fig, out, "F06_maize_inventory")


def table_data(root, output, tables, meta):
    audit = pd.read_csv(root / "data" / "series_coverage.csv")
    audit.loc[audit["eligibility"].isin(["included","eligible"])].to_csv(tables/"T01_series.csv", index=False)
    f = pd.read_csv(output/"forecast_metrics.csv")
    f = f.loc[f["panel"].eq("wb") & f["lag"].eq(2) & f["lead"].le(3)]
    f.to_csv(tables/"T04_forecasts.csv", index=False)
    p = pd.read_csv(output/"primary_policy_results.csv")
    p.to_csv(tables/"T05_primary_policy_results.csv", index=False)
    grid = pd.read_csv(output / "decision_value_grid.csv")
    grid.to_csv(tables/"T06_grid.csv", index=False)
    outcome = pd.read_csv(output/"rank_diagnostics.csv")
    outcome.loc[outcome["rate"].eq(.01) & outcome["capacity"].eq(2)].to_csv(tables/"T06_rank_at_reference.csv", index=False)
    spread = pd.read_csv(output/"spread_diagnostics.csv")
    spread.to_csv(tables/"S01_spread_diagnostics.csv", index=False)


def cell_intervals(log, choices, seed=20261204, replicates=3000):
    records = []
    for (panel, capacity, rate), data in log.loc[log["scenario"].eq("grid")].groupby(
        ["panel", "capacity", "rate"]
    ):
        a = data.pivot(index="month", columns=["series","policy"], values="cost")
        names = a.columns.get_level_values("series").unique()
        jit = a.xs("jit", axis=1, level="policy").reindex(columns=names).to_numpy()
        tree = a.xs("lgbm", axis=1, level="policy").reindex(columns=names).to_numpy()
        n = len(a)
        index = block_indices(n, 6, replicates, seed)
        for label in ("naive", "simple"):
            comparator = choices[panel][label]
            ref = a.xs(comparator, axis=1, level="policy").reindex(columns=names).to_numpy()
            delta = ref-tree
            points = 100*delta.sum(axis=0)/jit.sum(axis=0)
            draws = 100*delta[index].sum(axis=1)/jit[index].sum(axis=1)
            for j,name in enumerate([*names, "equal_series"]):
                d = draws[:,j] if j<len(names) else draws.mean(axis=1)
                l,u = np.quantile(d,[.025,.975])
                records.append(dict(panel=panel, series=name, capacity=capacity, rate=rate,
                                    against=label, reference=comparator, estimate=points[j] if j<len(names) else points.mean(),
                                    low=l, high=u, months=n, block_months=6, replicates=replicates))
    return pd.DataFrame(records)


def generate(root=ROOT, output=None, submission=None):
    output = output or root/"results"
    submission = submission or root.parent/"submission_agriculture"
    out, tables = submission/"figures", submission/"tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    meta = json.loads((output/"results_summary.json").read_text(encoding="utf-8"))
    data = pd.read_csv(root/"data"/"processed"/"wb_prices.csv")
    data = data.loc[data["month"].between("1990-01","2025-12")]
    fs = pd.read_csv(output/"forecast_metrics.csv")
    ranks = pd.read_csv(output/"rank_diagnostics.csv")
    grid = pd.read_csv(output/"decision_value_grid.csv")
    decisions = pd.read_parquet(output/"policy_decisions.parquet")
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.right":False,
                         "axes.spines.top":False, "axes.unicode_minus":True, "pdf.fonttype":42})
    timeline(out)
    prices_figure(data, out)
    forecast_figure(fs, out)
    rank_figure(ranks, out)
    heatmaps(grid, out)
    inventory_figure(decisions, meta["selection"], out)
    table_data(root, output, tables, meta)
    cell_intervals(decisions,meta["selection"]).to_csv(output/"grid_intervals.csv",index=False)


if __name__ == "__main__":
    generate()
