"""Matched descriptive and block-bootstrap analyses."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from forecast import FORECAST_MODELS

GROUP = ["panel", "series", "scenario", "horizon", "rate", "capacity", "lag", "carry"]


def forecast_scores(predictions, scales):
    p = predictions.loc[predictions["actual"].notna()].copy()
    p["error"] = p["prediction"]-p["actual"]
    p["ae"] = p["error"].abs()
    p["se"] = p["error"]**2
    scale = np.array([scales[(r.panel, r.series)] for r in p.itertuples()])
    p["scaled"] = p["ae"]/scale
    p["direction"] = ((p["prediction"]-p["last_observed_price"] > 0) ==
                      (p["actual"]-p["last_observed_price"] > 0)).astype(float)
    eligible = p["q10"].notna() & p["q90"].notna()
    p["covered"] = np.where(eligible, p["actual"].between(p["q10"], p["q90"]), np.nan)
    p["interval_width"] = p["q90"]-p["q10"]
    p["interval_score"] = p["interval_width"] + 10*(p["q10"]-p["actual"]).clip(lower=0) + 10*(p["actual"]-p["q90"]).clip(lower=0)
    for q, column in ((.1, "q10"), (.5, "q50"), (.9, "q90")):
        e = p["actual"]-p[column]
        p[f"pin{column[1:]}"] = np.maximum(q*e, (q-1)*e)
    by = ["panel", "series", "model", "lag", "lead", "effective_horizon"]
    result = p.groupby(by, sort=False).agg(n=("error", "size"), mae=("ae", "mean"), mse=("se", "mean"),
             bias=("error", "mean"), mase=("scaled", "mean"), direction_accuracy=("direction", "mean"),
             coverage80=("covered", "mean"), n_interval=("covered", "count"), mean_width=("interval_width", "mean"),
             interval_score=("interval_score", "mean"), pin10=("pin10", "mean"),
             pin50=("pin50", "mean"), pin90=("pin90", "mean"))
    result["rmse"] = np.sqrt(result.pop("mse"))
    return result.reset_index(), p


def policy_scores(log, selected):
    stats = log.groupby([*GROUP, "policy"], sort=False).agg(
        months=("cost", "size"), purchase_cost=("purchase_cost", "sum"), holding_cost=("holding_cost", "sum"),
        total_cost=("cost", "sum"), average_inventory=("inventory", "mean"), max_inventory=("inventory", "max"),
        tonnes=("demand_tonnes", "sum"), purchased=("q", "sum"),
        purchase_months=("q", lambda s: int(s.gt(1e-8).sum())),
        fallbacks=("solver_status", lambda s: int(s.eq("fallback").sum())),
        starting_stock=("opening", "first"), ending_stock=("inventory", "last")).reset_index()
    stats["cost_per_tonne"] = stats["total_cost"]/stats["tonnes"]
    for label in ("jit", "oracle"):
        ref = stats.loc[stats["policy"].eq(label), [*GROUP, "total_cost"]]
        stats = stats.merge(ref.rename(columns={"total_cost":label+"_cost"}), on=GROUP, validate="many_to_one")
    for label in ("simple", "naive"):
        mask = stats.apply(lambda r: selected[r["panel"]][label] == r["policy"], axis=1)
        ref = stats.loc[mask, [*GROUP, "total_cost"]]
        stats = stats.merge(ref.rename(columns={"total_cost":label+"_cost"}), on=GROUP, validate="many_to_one")
    stats["saving_jit_pct"] = 100*(stats["jit_cost"]-stats["total_cost"])/stats["jit_cost"]
    stats["gain_naive_pp"] = 100*(stats["naive_cost"]-stats["total_cost"])/stats["jit_cost"]
    stats["gain_simple_pp"] = 100*(stats["simple_cost"]-stats["total_cost"])/stats["jit_cost"]
    stats["oracle_headroom_pct"] = 100*(stats["jit_cost"]-stats["oracle_cost"])/stats["jit_cost"]
    stats["regret_per_tonne"] = (stats["total_cost"]-stats["oracle_cost"])/stats["tonnes"]
    denom = stats["jit_cost"]-stats["oracle_cost"]
    stats["oracle_fraction"] = (stats["jit_cost"]-stats["total_cost"])/denom.where(denom.gt(stats["jit_cost"]*1e-8))
    if stats["regret_per_tonne"].min() < -1e-7:
        raise ValueError("An implementable policy beats the oracle")
    zero = stats.loc[stats["capacity"].eq(0)]
    if zero["saving_jit_pct"].abs().gt(1e-8).any():
        raise ValueError("At zero capacity every policy must match JIT")
    return stats


def rank_diagnostics(prediction_pairs, scores, selected):
    rows = []
    compared = scores.loc[scores["policy"].isin(FORECAST_MODELS) & scores["scenario"].eq("grid") &
                            scores["horizon"].eq(3)].copy()
    for (panel, series), sub in prediction_pairs.groupby(["panel", "series"]):
        primary = sub.loc[sub["lag"].eq(2) & sub["lead"].le(3)]
        counts = primary.groupby(["origin", "model"])["lead"].size()
        complete = set(counts.loc[counts.eq(3)].index.get_level_values("origin"))
        matched = primary.loc[primary["origin"].isin(complete)]
        error = matched.groupby("model")["scaled"].mean()
        for (rate, capacity), group in compared.loc[compared["panel"].eq(panel) &
                                                       compared["series"].eq(series)].groupby(["rate", "capacity"]):
            g = group.set_index("policy")
            model_order = list(g.index)
            level = error.loc[model_order].to_numpy()
            cost = g["total_cost"].to_numpy()
            naive = selected[panel]["naive"]
            rw = float(error["rw"])
            gap = 1e-9*float(g["jit_cost"].iloc[0])
            tau = float(spearmanr(level, cost.round(6)).statistic) if np.ptp(cost)>gap else np.nan
            reversals = sum((level[i]-level[j])*(cost[i]-cost[j]) < 0 and
                            abs(level[i]-level[j])>1e-10 and abs(cost[i]-cost[j])>gap
                            for i in range(len(cost)) for j in range(i))
            for model, rank_error in error.items():
                item = g.loc[model]
                rows.append(dict(panel=panel, series=series, rate=rate, capacity=capacity, model=model,
                                 common_origins=len(complete), mean_mase=rank_error, gain_vs_rw_pct=100*(rw-rank_error)/rw,
                                 gain_vs_selected_naive_pp=item["gain_naive_pp"], saving_jit_pct=item["saving_jit_pct"],
                                 total_cost=item["total_cost"], paired_reversals=reversals, rank_rho=tau,
                                 naive_policy=naive))
    return pd.DataFrame(rows)


def spread_diagnostics(prediction_pairs, refs, rate=.01):
    source = prediction_pairs.loc[prediction_pairs["lag"].eq(2) & prediction_pairs["lead"].le(2)]
    paths = source.pivot(index=["panel", "series", "model", "origin"], columns="lead",
                         values=["actual", "prediction"]).dropna()
    paths.columns = [f"{kind}_{lead}" for kind, lead in paths.columns]
    paths = paths.reset_index()
    rows = []
    for (panel, series, model), group in paths.groupby(["panel", "series", "model"], sort=False):
        h = refs[(panel, series)]*rate
        actual = (group["actual_2"]-group["actual_1"]).to_numpy()
        predicted = (group["prediction_2"]-group["prediction_1"]).to_numpy()
        event, signal = actual > h, predicted > h
        fn, fp = event & ~signal, ~event & signal
        positive, negative = event.sum(), (~event).sum()
        fnr = fn.sum()/positive if positive else np.nan
        fpr = fp.sum()/negative if negative else np.nan
        rows.append(dict(panel=panel, series=series, model=model, opportunities=len(group),
                         positive_opportunities=int(positive), predicted_positive=int(signal.sum()),
                         spread_mae=float(np.mean(abs(actual-predicted))), fnr=fnr, fpr=fpr,
                         balanced_accuracy=1-(fnr+fpr)/2, false_positive=int(fp.sum()), false_negative=int(fn.sum()),
                         classification_regret_per_tonne=float(np.mean(np.where(event != signal, abs(actual-h), 0))),
                         holding_currency_per_tonne=h))
    return pd.DataFrame(rows)


def block_indices(n, length, replicates, seed):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n-length+1, size=(replicates, int(np.ceil(n/length))))
    return (starts[:, :, None]+np.arange(length)).reshape(replicates, -1)[:, :n]


def intervals(log, pairs, selected, lengths, replicates, seed):
    primary = log.loc[log["scenario"].eq("grid") & log["rate"].eq(.01) & log["capacity"].eq(2) &
                      log["horizon"].eq(3)]
    records = []
    for panel, group in primary.groupby("panel"):
        wide = group.pivot(index="month", columns=["series", "policy"], values="cost")
        if wide.isna().any().any():
            raise ValueError("Incomplete paired cost matrix")
        series_list = list(wide.columns.get_level_values(0).unique())
        jit = wide.xs("jit", axis=1, level="policy").reindex(columns=series_list).to_numpy()
        for comparator in dict.fromkeys(["jit", selected[panel]["simple"], selected[panel]["naive"]]):
            ref = wide.xs(comparator, axis=1, level="policy").reindex(columns=series_list).to_numpy()
            tree = wide.xs("lgbm", axis=1, level="policy").reindex(columns=series_list).to_numpy()
            change = ref-tree
            for length in lengths:
                index = block_indices(len(wide), length, replicates, seed)
                estimate = 100*change.sum(axis=0)/jit.sum(axis=0)
                sampled = 100*change[index].sum(axis=1)/jit[index].sum(axis=1)
                for j, name in enumerate([*series_list, "equal_series"]):
                    mean = float(estimate[j] if j < len(estimate) else estimate.mean())
                    values = sampled[:, j] if j < len(estimate) else sampled.mean(axis=1)
                    lo, hi = np.quantile(values, [.025, .975])
                    records.append(dict(kind="cost", panel=panel, series=name, model="lgbm", comparison=comparator,
                                        block_months=length, n_months=len(wide), replicates=replicates,
                                        estimate=mean, low=lo, high=hi, unit="% of matched JIT expenditure"))
        # Forecast paired differences: by calendar origin, matched across series and lead.
        pair = pairs.loc[pairs["panel"].eq(panel) & pairs["lag"].eq(2) & pairs["lead"].le(3)]
        pivot = pair.pivot(index="origin", columns=["series", "model", "lead"], values="scaled").dropna()
        diff = (pivot.xs("rw", axis=1, level="model")-pivot.xs("lgbm", axis=1, level="model"))
        for length in lengths:
            index = block_indices(len(diff), length, replicates, seed)
            for name in [*series_list, "equal_series"]:
                mean_by_month = (diff if name=="equal_series" else diff[name]).mean(axis=1).to_numpy()
                distribution = mean_by_month[index].mean(axis=1)
                lo, hi = np.quantile(distribution, [.025, .975])
                records.append(dict(kind="forecast", panel=panel, series=name, model="lgbm", comparison="rw",
                                    block_months=length, n_months=len(diff), replicates=replicates,
                                    estimate=mean_by_month.mean(), low=lo, high=hi, unit="MASE gain"))
    return pd.DataFrame(records)
