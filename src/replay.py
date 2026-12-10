"""Replay matched inventory policies and persist the decision ledger."""

import numpy as np
import pandas as pd

from forecast import FORECAST_MODELS
from procurement import TOL, ledger, lp_plan, rolling_plan

SIMPLE_POLICIES = ("jit", "cal1", "cal2", "cal3", "hist90_1", "hist90_2", "hist100_1", "hist100_2")
ALL_POLICIES = (*SIMPLE_POLICIES, *FORECAST_MODELS, "spread_mean", "spread_q25", "oracle")


def pick_simple(price_panel, forecast_panel, start, end, rate, capacity, horizon, lag, refs):
    pieces = []
    for series, prices in price_panel.items():
        group = forecast_panel.loc[forecast_panel["series"].eq(series)]
        for policy in (*SIMPLE_POLICIES, "rw", "seasonal"):
            arr = index_inputs(prices, group, start, end, lag, refs[series], rate)
            log = simulate(arr, policy, horizon, capacity)
            pieces.append(dict(series=series, policy=policy,
                               relative_cost=log["cost"].sum()/arr["prices"].sum()))
    scores = pd.DataFrame(pieces).groupby("policy")["relative_cost"].mean().to_dict()
    # Where validation costs tie, prefer a baseline with fewer decision inputs.
    simple = min(SIMPLE_POLICIES, key=lambda p: (round(scores[p], 12), SIMPLE_POLICIES.index(p)))
    naive = min(("rw", "seasonal"), key=lambda p: (round(scores[p], 12), p))
    return simple, naive, scores


def index_inputs(series, f, start, end, lag, ref, rate, carry="fixed"):
    use = series.loc[start:end]
    p = series.to_numpy(dtype=float)
    start_i = series.index.get_loc(use.index[0])
    stop_i = start_i + len(use)
    obs = np.arange(start_i, stop_i) - lag
    rolling = np.array([p[i-11:i+1].mean() for i in obs])
    months = use.index.astype(str).to_numpy()
    f = f.loc[f["origin"].isin(months) & f["lag"].eq(lag)]
    paths = {model: fragment.pivot(index="origin", columns="lead", values="prediction").reindex(months).to_numpy()
             for model, fragment in f.groupby("model", sort=False)}
    if any(not np.isfinite(path).all() for path in paths.values()):
        raise ValueError("Incomplete decision-time forecast paths")
    tree = f.loc[f["model"].eq("lgbm") & f["lead"].eq(1)].set_index("origin").reindex(months)
    return dict(months=months, prices=use.to_numpy(dtype=float), observed=p[obs], prior=p[obs-3],
                holding=rate*(np.full(len(use), ref) if carry=="fixed" else rolling),
                rolling=rolling, paths=paths, q25=tree["spread_q25"].to_numpy()
                if "spread_q25" in tree else np.full(len(use), np.nan))


def simulate(inputs, policy, horizon, capacity):
    prices = inputs["prices"]
    holding = inputs["holding"]
    n = len(prices)
    inventory = np.zeros(n)
    purchase = np.zeros(n)
    statuses = np.full(n, "rule", dtype="U16")
    horizons = np.minimum(horizon, n-np.arange(n))
    if policy == "oracle":
        purchase, inventory = lp_plan(prices, holding, capacity)
        statuses[:] = "highs_optimal"
    else:
        stock = 0
        for t, h in enumerate(horizons):
            room = min(capacity, n - t - 1)
            initial_closing = max(0, stock-1)
            target = 0
            if policy in FORECAST_MODELS:
                try:
                    buy, close = rolling_plan(inputs["paths"][policy][t, :h], holding[t], capacity, stock)
                    purchase[t], inventory[t] = buy[0], close[0]
                    statuses[t] = "network_optimal"
                except ValueError:
                    purchase[t], inventory[t] = 1+initial_closing-stock, initial_closing
                    statuses[t] = "fallback"
                stock = int(inventory[t])
                continue
            if policy.startswith("cal") and stock == 0:
                target = int(policy[-1])
            if policy.startswith("hist"):
                threshold, units = policy.removeprefix("hist").split("_")
                if inputs["observed"][t] <= inputs["rolling"][t]*int(threshold)/100 and inputs["observed"][t] <= inputs["prior"][t]:
                    target = int(units)
            if policy in ("spread_mean", "spread_q25") and h >= 2:
                spread = np.diff(inputs["paths"]["lgbm"][t, :2])[0] if policy == "spread_mean" else inputs["q25"][t]
                if np.isfinite(spread) and spread > holding[t]+TOL:
                    target = 1
                elif not np.isfinite(spread):
                    statuses[t] = "fallback"
            closing = max(initial_closing, min(room, target))
            purchase[t], inventory[t] = 1 + closing - stock, closing
            stock = closing
    purchasing, carry = ledger(prices, holding, purchase, inventory, capacity)
    out = pd.DataFrame(dict(month=inputs["months"], q=purchase, opening=np.r_[0, inventory[:-1]],
                            inventory=inventory, realized_price=prices, holding_rate_currency=holding,
                            purchase_cost=purchasing, holding_cost=carry, cost=purchasing+carry,
                            actual_horizon=horizons, solver_status=statuses))
    if policy in inputs["paths"]:
        path = inputs["paths"][policy]
        for j in range(horizon):
            out[f"forecast_{j+1}"] = np.where(horizons > j, path[:, j], np.nan)
    return out


def replay_panel(price_panel, forecast_panel, panel, schemes, policies, refs, demand):
    pieces = []
    for scenario in schemes:
        for series, prices in price_panel.items():
            group = forecast_panel.loc[forecast_panel["series"].eq(series)]
            arr = index_inputs(prices, group, scenario["start"], scenario["end"], scenario["lag"],
                               refs[series], scenario["rate"], scenario["carry"])
            for policy in policies:
                result = simulate(arr, policy, scenario["horizon"], scenario["capacity"])
                for field in ("q", "opening", "inventory", "purchase_cost", "holding_cost", "cost"):
                    result[field] *= demand
                result["demand_tonnes"] = demand
                result["panel"], result["series"], result["policy"] = panel, series, policy
                for field, value in scenario.items():
                    result[field] = value
                pieces.append(result)
    return pd.concat(pieces, ignore_index=True)
