"""Verify the frozen protocol, fit on validation only, then evaluate the holdout."""

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from acquire_data import digest
from audit_data import audit
from calibrate import calibrate
from evaluate import forecast_scores, intervals, policy_scores, rank_diagnostics, spread_diagnostics
from forecast import final_models, forecasts, select_tree
from replay import ALL_POLICIES, pick_simple, replay_panel


def json_file(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def protocol(root):
    config = root / "config" / "protocol_frozen.yaml"
    checksum = hashlib.sha256(config.read_bytes()).hexdigest()
    locked = (root / "config" / "protocol_sha256.txt").read_text(encoding="utf-8").split()[0]
    if locked != checksum:
        raise ValueError(f"Frozen protocol changed: {checksum}")
    return yaml.safe_load(config.read_text(encoding="utf-8")), checksum


def input_prices(root, spec):
    path = root / "data" / "processed" / f"{spec['panel']}_prices.csv"
    frame = pd.read_csv(path, index_col="month")
    frame.index = pd.PeriodIndex(frame.index, freq="M")
    frame = frame.loc[spec["analysis_start"]:spec["test_end"], spec["series"]]
    expected = pd.period_range(spec["analysis_start"], spec["test_end"], freq="M")
    if not frame.index.equals(expected) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{spec['panel']} does not meet the locked calendar")
    return frame


def forecast_panel(price_panel, spec, end, lag, horizon, seed, trees):
    parts = []
    for name in price_panel:
        frame = forecasts(price_panel[name].loc[:end], spec["calibration_start"], end, lag,
                          horizon, seed, trees)
        frame["series"], frame["panel"] = name, spec["panel"]
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def scenario_grid(spec, settings):
    def case(name, horizon, capacity, rate, lag=None, dates=None, carry="fixed"):
        start, end = dates or (spec["test_start"], spec["test_end"])
        return dict(scenario=name, start=start, end=end, horizon=horizon, capacity=capacity,
                    rate=rate, lag=lag or settings["publication_lag"], carry=carry)
    cases = [case("grid", settings["horizon"], capacity, rate) for capacity, rate in
             itertools.product(settings["capacity_months"], settings["holding_rates"])]
    if spec["panel"] == "wb":
        default = (settings["horizon"], settings["capacity_reference"], settings["holding_rate_reference"])
        cases.extend(case("other_horizon", h, *default[1:]) for h in settings["sensitivity_horizons"])
        cases.append(case("other_lag", *default, lag=settings["sensitivity_lag"]))
        cases.append(case("trailing_carry", *default, carry="trailing12"))
        for i, window in enumerate(settings["subperiods"], 1):
            cases.append(case(f"window_{i}", *default, dates=window))
    return cases


def run(root, output, select_only=False, figures=True):
    wall = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    config, lock = protocol(root)
    audit(root)
    settings = config["comparisons"]
    seed = config["seed"]
    refs, scales, centers, fold_info = {}, {}, {}, {}
    panels = {}
    selected = {}
    for spec in (config["primary"], config["external"]):
        panel = spec["panel"]
        panels[panel] = input_prices(root, spec)
        development = panels[panel].loc[:spec["development_end"]]
        panel_refs = development.median().to_dict()
        panel_scales = development.diff().abs().mean().to_dict()
        refs.update({(panel, key): value for key, value in panel_refs.items()})
        scales.update({(panel, key): value for key, value in panel_scales.items()})
        centers[panel] = dict(reference_price=panel_refs, mase_denominator=panel_scales)
        cal = forecast_panel(panels[panel], spec, spec["validation_end"],
                             settings["publication_lag"], settings["full_forecast_horizon"], seed,
                             ("tree_a", "tree_b"))
        last_origin = str(pd.Period(spec["validation_end"], "M") - 2)
        validation = cal.loc[cal["origin"].between(spec["validation_start"], last_origin)]
        tree, fit = select_tree(validation, panel_scales)
        validation = final_models(cal, tree)
        simple, naive, costs = pick_simple(panels[panel], validation, spec["validation_start"],
                                           spec["validation_end"], settings["holding_rate_reference"],
                                           settings["capacity_reference"], settings["horizon"],
                                           settings["publication_lag"], panel_refs)
        selected[panel] = dict(tree=tree, simple=simple, naive=naive, validation_tree_mase=fit,
                               validation_cost_ratio=costs)
        fold_info[panel] = validation.loc[validation["origin"].between(spec["validation_start"], spec["validation_end"])]
    selection = root / "config" / "validation_selection.json"
    selection_data = dict(protocol_sha256=lock, panels=selected)
    if selection.exists():
        existing = json.loads(selection.read_text(encoding="utf-8"))
        if existing["protocol_sha256"] != lock:
            raise ValueError("Validation selection does not correspond to this protocol")
        for panel, info in selected.items():
            saved = existing["panels"][panel]
            if any(info[k] != saved[k] for k in ("tree", "simple", "naive")) or any(
                not np.isclose(info[metric][key], saved[metric][key], rtol=1e-10, atol=1e-12)
                for metric in ("validation_tree_mase", "validation_cost_ratio") for key in info[metric]
            ):
                raise ValueError("Recomputed validation differs from the frozen selection")
    else:
        selection_data["frozen_utc"] = datetime.now(timezone.utc).isoformat()
        json_file(selection, selection_data)
    print("Validation selection locked:", digest(selection.read_bytes()), flush=True)
    json_file(output / "validation_snapshot.json", selected)
    if select_only:
        return

    all_paths, all_ledgers = [], []
    for spec in (config["primary"], config["external"]):
        panel = spec["panel"]
        lags = (settings["publication_lag"], settings["sensitivity_lag"]) if panel=="wb" else (settings["publication_lag"],)
        paths = []
        for lag in lags:
            raw = forecast_panel(panels[panel], spec, spec["test_end"], lag,
                                 settings["full_forecast_horizon"], seed, (selected[panel]["tree"],))
            models = final_models(raw, selected[panel]["tree"])
            fitted = calibrate(models, spec["calibration_window"], spec["min_residuals"])
            paths.append(fitted.loc[fitted["origin"].ge(spec["test_start"])].copy())
        f = pd.concat(paths, ignore_index=True)
        all_paths.append(f)
        p = replay_panel(panels[panel], f, panel, scenario_grid(spec, settings), ALL_POLICIES,
                         centers[panel]["reference_price"], settings["demand_tonnes_per_month"])
        all_ledgers.append(p)
        print(panel, "held-out forecast rows", len(f), "decision rows", len(p), flush=True)
    predictions = pd.concat(all_paths, ignore_index=True)
    ledger = pd.concat(all_ledgers, ignore_index=True)
    predictions.to_parquet(output / "forecasts.parquet", index=False)
    ledger.to_parquet(output / "policy_decisions.parquet", index=False)
    fs, pairs = forecast_scores(predictions, scales)
    ps = policy_scores(ledger, selected)
    rank = rank_diagnostics(pairs, ps, selected)
    spread = spread_diagnostics(pairs, refs)
    ci = intervals(ledger, pairs, selected, settings["block_lengths"], settings["bootstrap_replicates"], seed)
    grid = ps.loc[ps["scenario"].eq("grid") & ps["policy"].eq("lgbm")].copy()
    threshold = settings["practical_effect_pp"]
    for label in ("naive", "simple"):
        delta = grid[f"gain_{label}_pp"]
        grid[f"regime_vs_{label}"] = np.where(delta.ge(threshold), "material gain",
                                              np.where(delta.le(-threshold), "material loss", "within threshold"))
    primary = ps.loc[ps["scenario"].eq("grid") & ps["rate"].eq(settings["holding_rate_reference"]) &
                     ps["capacity"].eq(settings["capacity_reference"])]
    for name, frame in {
        "forecast_metrics": fs, "policy_metrics": ps, "decision_value_grid": grid,
        "oracle_regret": ps[[*ps.columns[:8], "policy", "oracle_headroom_pct", "regret_per_tonne", "oracle_fraction"]],
        "rank_diagnostics": rank, "spread_diagnostics": spread, "uncertainty_results": ci,
        "robustness_results": ps.loc[~ps["scenario"].eq("grid") | ps["panel"].eq("eu")],
        "primary_policy_results": primary, "point_interval_metrics": fs,
    }.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    highlights = primary.loc[primary["policy"].isin(["lgbm", "rw", "oracle"]),
                             ["panel", "series", "policy", "saving_jit_pct", "gain_naive_pp",
                              "gain_simple_pp", "oracle_headroom_pct", "cost_per_tonne"]]
    json_file(output / "results_summary.json", dict(protocol_sha256=lock,
              validation_selection_sha256=digest(selection.read_bytes()), selection=selected,
              reference_prices_and_scales=centers, heldout_predictions=len(predictions), decisions=len(ledger),
              llp_clipped=int(predictions["invalid_clipped"].sum()), ets_fallback=int(predictions["ets_fallback"].sum()),
              policy_fallbacks=int(ledger["solver_status"].eq("fallback").sum()),
              representative=highlights.to_dict("records")))
    if figures:
        from generate_figures_tables import generate
        generate(root, output, root.parent / "submission_agriculture")
    json_file(output / "execution.json", dict(runtime_seconds=round(time.perf_counter()-wall, 3),
              python=platform.python_version(), system=platform.platform(), cpu=platform.processor(),
              run_completed_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    run(args.root, args.output or args.root / "results", args.select_only, not args.no_figures)
