"""Reconcile saved decisions and independent Highs solutions against reported results."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_inputs(root):
    data = root/"data"
    lock = json.loads((data/"source_snapshots.json").read_text(encoding="utf-8"))
    for name, sha in lock.items():
        check(hashlib.sha256((data/"raw"/name).read_bytes()).hexdigest()==sha, f"Source changed: {name}")
    return len(lock)


def independent_rhs(prices, initial, charge, bound):
    # Inventory is cumulative purchase less cumulative demand. Eliminate
    # inventory from the LP to check a different mathematical representation.
    n = len(prices)
    cumulative = np.tri(n)
    demand = np.arange(1,n+1)-initial
    upper = np.r_[demand+bound, -demand]
    objective = prices+charge*cumulative.sum(axis=0)
    solution = linprog(objective, A_ub=np.r_[cumulative,-cumulative], b_ub=upper,
                       A_eq=cumulative[[-1]], b_eq=demand[[-1]], bounds=(0,None), method="highs")
    check(solution.success, "Independent LP status")
    stock = cumulative@solution.x-demand
    return float(prices@solution.x+charge*stock.sum()), solution.x, stock


def audit(root, rerun=None):
    result = root/"results"
    f = pd.read_parquet(result/"forecasts.parquet")
    p = pd.read_parquet(result/"policy_decisions.parquet")
    common = ["panel","series","scenario","horizon","capacity","rate","lag","carry"]
    keys = [*common,"policy"]
    g = p.groupby(keys,sort=False)
    check(not p.duplicated([*keys,"month"]).any(), "Nonunique policy month keys")
    check(np.allclose(p["q"]+p["opening"]-p["demand_tonnes"],p["inventory"]), "Physical balance")
    check(np.allclose(p["q"]*p["realized_price"],p["purchase_cost"]), "Incorrect purchase expenditure")
    check(np.allclose(p["inventory"]*p["holding_rate_currency"],p["holding_cost"]), "Incorrect holding cost")
    check(np.allclose(p["purchase_cost"]+p["holding_cost"],p["cost"]), "Incorrect combined cost")
    check(p["inventory"].ge(-1e-8).all() and p["inventory"].le(p["capacity"]*p["demand_tonnes"]+1e-8).all(),
          "Closing stock violates bounds")
    check(np.allclose(g["q"].sum(),g["demand_tonnes"].sum()), "Unmatched demand")
    check(np.allclose(g["opening"].first(),0) and np.allclose(g["inventory"].last(),0), "Stock endpoints")
    previous=g["inventory"].shift().fillna(0)
    check(np.allclose(previous,p["opening"]), "Carryover stock not linked to preceding month")
    recomputed = g["cost"].sum().rename("recomputed").reset_index()
    published = pd.read_csv(result/"policy_metrics.csv")
    matched = recomputed.merge(published,on=keys,validate="one_to_one")
    check(len(matched)==len(recomputed)==len(published), "Missing policy metric keys")
    check(np.allclose(matched["recomputed"],matched["total_cost"]), "Recomputed totals differ")
    check(matched["recomputed"].ge(matched["oracle_cost"]-1e-6).all(), "Oracle cost exceeds policy cost")
    check(np.allclose(matched["saving_jit_pct"],100*(matched["jit_cost"]-matched["recomputed"])/matched["jit_cost"]),
          "Relative cost mismatch")
    pkeys=["panel","series","model","lag","origin","lead"]
    check(not f.duplicated(pkeys).any(), "Forecast keys are nonunique")
    forecast_cutoff = pd.PeriodIndex(f["latest_observation"],freq="M")
    origin = pd.PeriodIndex(f["origin"],freq="M")
    target = pd.PeriodIndex(f["target"],freq="M")
    check(((origin.asi8-forecast_cutoff.asi8)==f["lag"]).all(), "Publication lag mismatch")
    check(((target.asi8-origin.asi8)==f["lead"]-1).all(), "Decision leads do not match dates")
    check((f["fit_cutoff"]<=f["latest_observation"]).all() and (f["fit_target_max"]<=f["fit_cutoff"]).all(),
          "Fit or target breaches cutoff")
    check(f["prediction"].gt(0).all(), "Nonpositive forecast")
    intervals=f.dropna(subset=["q10","q50","q90"])
    check((intervals["q10"].gt(0) & intervals["q10"].le(intervals["q50"]) & intervals["q50"].le(intervals["q90"])).all(),
          "Interval crossing or negative bounds")

    pscore=f.dropna(subset=["actual"]).assign(ae=lambda r:abs(r["prediction"]-r["actual"]))
    fkeys=["panel","series","model","lag","lead"]
    fs=pscore.groupby(fkeys)["ae"].agg(["mean","size"]).reset_index()
    fmatched=fs.merge(pd.read_csv(result/"forecast_metrics.csv"),on=fkeys,validate="one_to_one")
    check(len(fmatched)==len(fs) and np.allclose(fmatched["mean"],fmatched["mae"]) and fmatched["size"].eq(fmatched["n"]).all(),
          "Forecast table does not reconcile")

    # Check every Tree/validation-baseline comparison at the primary grid node
    # across months, and sample the other grid nodes for all forecast policies.
    available = p.loc[p["solver_status"].eq("network_optimal")].copy()
    primary = available.loc[available["policy"].isin(["lgbm","rw","seasonal"]) &
                            available["scenario"].eq("grid") & available["rate"].eq(.01)&available["capacity"].eq(2)]
    subset = pd.concat([primary,available.iloc[::731]],ignore_index=True).drop_duplicates([*keys,"month"])
    for row in subset.itertuples():
        vec = np.array([getattr(row,f"forecast_{i+1}") for i in range(row.actual_horizon)])
        initial = row.opening/row.demand_tonnes
        charge = row.holding_rate_currency
        optimum, _, _ = independent_rhs(vec,initial,charge,row.capacity)
        first = row.q/row.demand_tonnes
        if len(vec)==1:
            committed = first*vec[0]
        else:
            remain, _, _ = independent_rhs(vec[1:], row.inventory/row.demand_tonnes,charge,row.capacity)
            committed = first*vec[0]+charge*row.inventory/row.demand_tonnes+remain
        check(abs(optimum-committed)<1e-6,f"Saved first action is suboptimal at {row.month}, {row.policy}")

    ranks=pd.read_csv(result/"rank_diagnostics.csv")
    rank=ranks.loc[ranks["capacity"].eq(2)&ranks["rate"].eq(.01)]
    diagnostic=rank.merge(pd.read_csv(result/"spread_diagnostics.csv"),on=["panel","series","model"],validate="one_to_one")
    columns=["total_cost","mean_mase","spread_mae","classification_regret_per_tonne","balanced_accuracy"]
    association = diagnostic.groupby(["panel","series"])[columns].corr(method="spearman").xs(
        "total_cost",level=-1).drop(columns="total_cost").reset_index()
    association.to_csv(result/"decision_diagnostic_association.csv",index=False)
    file_count=0
    if rerun:
        for name in ("forecasts.parquet","policy_decisions.parquet","forecast_metrics.csv","primary_policy_results.csv",
                     "decision_value_grid.csv","uncertainty_results.csv","rank_diagnostics.csv","spread_diagnostics.csv",
                     "policy_metrics.csv","robustness_results.csv","oracle_regret.csv","results_summary.json"):
            one=result/name
            two=rerun/name
            check(one.read_bytes()==two.read_bytes(),f"Clean rerun file differs: {name}")
            file_count+=1
    summary = dict(source_hashes=check_inputs(root), saved_decision_rows=len(p), policy_totals=len(published),
                   saved_forecast_rows=len(f), forecast_metric_rows=len(fmatched), interval_rows=len(intervals),
                   independent_continuous_lp_actions=len(subset), byte_identical_rerun_files=file_count,
                   zero_capacity_violations=int(published.loc[published["capacity"].eq(0),"saving_jit_pct"].abs().gt(1e-8).sum()),
                   fallbacks=int(p["solver_status"].eq("fallback").sum()))
    (root/"logs"/"independent_audit.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=ROOT)
    cli.add_argument("--rerun",type=Path)
    args=cli.parse_args()
    print(json.dumps(audit(args.root,args.rerun),indent=2))
