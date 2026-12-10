"""Point-in-time features for direct conditional-relative-price forecasts."""

import numpy as np

FEATURES = ("relative_1", "relative_2", "relative_3", "relative_6", "relative_12",
            "range_3", "relative_mean_12", "return_sd_3", "return_sd_12",
            "seasonal_anchor", "month_cos", "month_sin")
LOOKBACK = 12


def available_at(origin, publication_lag):
    """Return the index of the last price usable before the purchase month."""
    return origin - publication_lag


def vector(prices, ordinal, cutoff, target):
    """The latest accessible value anchors relative features and targets."""
    if cutoff < LOOKBACK:
        raise ValueError("Insufficient contiguous price history")
    history = np.asarray(prices[cutoff - LOOKBACK:cutoff + 1], dtype=float)
    if not np.all(np.isfinite(history) & (history > 0)):
        raise ValueError("Feature window must consist of observed positive prices")
    anchor = history[-1]
    returns = np.diff(np.log(history))
    phase = 2 * np.pi * ((ordinal + target) % 12) / 12
    seasonal = target - 12
    if seasonal > cutoff:
        raise ValueError("The chosen seasonal lag would be unavailable")
    return np.array([anchor / history[-1-k] - 1 for k in (1, 2, 3, 6, 12)] +
                    [(max(history[-3:]) - min(history[-3:])) / anchor,
                     anchor / history[-12:].mean() - 1,
                     returns[-3:].std(), returns.std(), prices[seasonal] / anchor - 1,
                     np.cos(phase), np.sin(phase)])


def training_count(origin, lag, lead, fit_cutoff):
    """Latest admissible target is at or before the snapshot used to fit."""
    earliest = LOOKBACK + lag
    stop = min(origin, fit_cutoff - lead + 2)
    return max(0, stop - earliest)


def matrices(prices, ordinal, lag, horizon):
    count = len(prices)
    x = np.empty((horizon, count, len(FEATURES)))
    x.fill(np.nan)
    labels = np.full((horizon, count), np.nan)
    for step in range(horizon):
        for origin in range(lag + LOOKBACK, count):
            cutoff = available_at(origin, lag)
            target = origin + step
            x[step, origin] = vector(prices, ordinal, cutoff, target)
            if target < count:
                labels[step, origin] = prices[target] / prices[cutoff] - 1
    return x, labels
