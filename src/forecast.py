"""Generate expanding-window forecasts with quarterly fitting."""

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import Holt

from prepare_features import LOOKBACK, available_at, matrices, training_count

SIMPLE = ("rw", "seasonal", "mean12")
FORECAST_MODELS = (*SIMPLE, "ets", "ridge", "lgbm", "blend")
TREE_SPECS = {"tree_a": dict(n_estimators=60, max_depth=2, num_leaves=4, min_child_samples=18),
              "tree_b": dict(n_estimators=100, max_depth=3, num_leaves=7, min_child_samples=24)}


def fit_damped(history):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Holt(history, damped_trend=True, initialization_method="estimated").fit(
            optimized=True, use_brute=False)
    if not np.isfinite(model.forecast(1)).all() or any("failed to converge" in str(w.message) for w in caught):
        return None
    return model.params


def damped_forecast(history, params, n):
    if params is None:
        return np.full(n, history[-1])
    model = Holt(history, damped_trend=True, initialization_method="known",
                 initial_level=params["initial_level"], initial_trend=params["initial_trend"]).fit(
        optimized=False, smoothing_level=params["smoothing_level"],
        smoothing_trend=params["smoothing_trend"], damping_trend=params["damping_trend"])
    return np.asarray(model.forecast(n))


def forecasts(series, start, end, lag, horizon, seed, tree_ids=("tree_a", "tree_b")):
    idx = series.index
    prices = series.to_numpy(dtype=float)
    if not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError("Forecast input calendar is incomplete")
    ordinal = idx[0].ordinal
    first, last = idx.get_loc(pd.Period(start, "M")), idx.get_loc(pd.Period(end, "M"))
    x, y = matrices(prices, ordinal, lag, horizon)
    records = []
    refit = None
    for origin in range(first, last + 1):
        cutoff = available_at(origin, lag)
        history = prices[:cutoff + 1]
        if refit is None or idx[origin].month in (1, 4, 7, 10):
            refit = origin
            fit_cutoff = cutoff
            eta = fit_damped(history)
            fits = {}
            for step in range(horizon):
                earliest = lag + LOOKBACK
                n = training_count(origin, lag, step + 1, fit_cutoff)
                if n < 18:
                    raise ValueError(f"{idx[origin]} has only {n} mature training rows at lead {step+1}")
                train_x = x[step, earliest:earliest+n]
                train_y = y[step, earliest:earliest+n]
                ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                specifications = {"ridge": ridge}
                for tag in tree_ids:
                    specifications[tag] = LGBMRegressor(**TREE_SPECS[tag], learning_rate=.05, reg_lambda=2.0,
                                                       random_state=seed, n_jobs=1, verbosity=-1,
                                                       deterministic=True, force_col_wise=True)
                fits[step] = {model_id: model.fit(pd.DataFrame(train_x), train_y)
                              for model_id, model in specifications.items()}
        ets = damped_forecast(history, eta, lag + horizon - 1)
        for step in range(horizon):
            target = origin + step
            observed = history[-1]
            row = pd.DataFrame(x[step, [origin]])
            predictions = {model_id: observed * (1 + float(model.predict(row)[0]))
                           for model_id, model in fits[step].items()}
            predictions.update(rw=observed, seasonal=prices[target-12], mean12=history[-12:].mean(),
                               ets=ets[lag+step-1])
            for model, pred in predictions.items():
                clipped = bool(not np.isfinite(pred) or pred <= 0)
                if clipped:
                    pred = observed if not np.isfinite(pred) else .01 * observed
                records.append(dict(origin=str(idx[origin]), target=str(idx[origin]+step), lead=step+1,
                                    effective_horizon=lag+step, latest_observation=str(idx[cutoff]),
                                    last_observed_price=observed, lag=lag, fit_origin=str(idx[refit]),
                                    fit_cutoff=str(idx[fit_cutoff]), fit_target_max=str(idx[fit_cutoff]),
                                    n_training=training_count(refit, lag, step+1, fit_cutoff)
                                               if model in fits[step] else (fit_cutoff+1 if model=="ets" else 0),
                                    model=model, prediction=pred,
                                    actual=prices[target] if target < len(prices) else np.nan,
                                    invalid_clipped=clipped, ets_fallback=model=="ets" and eta is None))
    return pd.DataFrame(records)


def select_tree(validation, scales):
    candidates = validation.loc[validation["model"].isin(TREE_SPECS) & validation["lead"].le(3)].copy()
    candidates["scaled_error"] = abs(candidates["actual"] - candidates["prediction"]) / candidates["series"].map(scales)
    score = candidates.groupby(["model", "series"])["scaled_error"].mean().groupby("model").mean()
    return sorted(score.items(), key=lambda item: (item[1], item[0]))[0][0], score.to_dict()


def final_models(frame, tree_id):
    frame = frame.loc[frame["model"].isin((*SIMPLE, "ets", "ridge", tree_id))].copy()
    frame.loc[frame["model"].eq(tree_id), "model"] = "lgbm"
    keys = ["series", "origin", "target", "lead", "lag"]
    blend = frame.loc[frame["model"].eq("lgbm")].copy().set_index(keys)
    predictions = frame.loc[frame["model"].isin(["rw", "ridge", "lgbm"])].groupby(keys)["prediction"].mean()
    blend["prediction"] = predictions
    blend["model"] = "blend"
    blend["invalid_clipped"] = False
    return pd.concat([frame, blend.reset_index()], ignore_index=True)
