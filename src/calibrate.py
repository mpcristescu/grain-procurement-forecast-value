"""Empirical, matured residual intervals and a two-price spread quantile."""

import numpy as np

QUANTILES = (.10, .50, .90)


def calibrate(frame, lookback, min_residuals, spread_lookback=None):
    frame = frame.copy().reset_index(drop=True)
    frame[["q10", "q50", "q90", "spread_q25", "n_calibration", "n_spread_paths"]] = np.nan
    for _, indexes in frame.groupby(["series", "model", "lag"], sort=False).groups.items():
        group = frame.loc[indexes].sort_values(["origin", "lead"])
        spread = group.loc[group["lead"].le(2)].pivot(index="origin", columns="lead",
                                                    values=["prediction", "actual", "target"])
        spread_error = (spread["actual"] / spread["prediction"] - 1).to_numpy(dtype=float)
        spread_targets = spread["target"][2].to_numpy(dtype=str)
        spread_by_origin = {}
        for lead, distance in group.groupby("lead", sort=True):
            matured = distance["target"].to_numpy(dtype=str)
            errors = (distance["actual"] / distance["prediction"] - 1).to_numpy()
            for i, (row, projection, cutoff) in enumerate(zip(distance.index, distance["prediction"],
                                                            distance["latest_observation"], strict=True)):
                stop = np.searchsorted(matured, cutoff, side="right")
                residuals = errors[max(0, stop-lookback):stop]
                residuals = residuals[np.isfinite(residuals)]
                frame.loc[row, "n_calibration"] = len(residuals)
                if len(residuals) >= min_residuals:
                    frame.loc[row, ["q10", "q50", "q90"]] = projection * (1+np.quantile(residuals, QUANTILES))
                if lead == 2:
                    available = np.searchsorted(spread_targets, cutoff, side="right")
                    paths = spread_error[max(0, available-(spread_lookback or lookback)):available]
                    paths = paths[np.isfinite(paths).all(axis=1)]
                    if len(paths) >= min_residuals:
                        origin = distance.iloc[i]["origin"]
                        forecast_path = spread["prediction"].loc[origin].to_numpy(dtype=float)
                        spread_by_origin[origin] = (float(np.quantile(np.diff(forecast_path*(1+paths), axis=1), .25)),
                                                    len(paths))
        for row in group.loc[group["lead"].eq(1)].itertuples():
            if row.origin in spread_by_origin:
                frame.loc[row.Index, ["spread_q25", "n_spread_paths"]] = spread_by_origin[row.origin]
    return frame
