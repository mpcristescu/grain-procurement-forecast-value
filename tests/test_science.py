from itertools import product

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from audit_data import WB_SERIES, eu_monthly, euro_price, missing_run, parse_period, usd_tonne, world_bank
from calibrate import calibrate
from evaluate import block_indices, forecast_scores
from forecast import forecasts
from prepare_features import available_at, training_count, vector
from procurement import ledger, lp_plan, rolling_plan
from replay import ALL_POLICIES, index_inputs, simulate


@pytest.mark.parametrize("text,expected", [("2020M01","2020-01"), ("1960M12","1960-12")])
def test_source_period_parser(text, expected):
    assert str(parse_period(text)) == expected


@pytest.mark.parametrize("text", ["2020M00", "2020M13", "2020-01", "date", None])
def test_reject_invalid_period(text):
    with pytest.raises(ValueError):
        parse_period(text)


def test_source_units_missing_and_invalid():
    assert usd_tonne(101.3, "($/mt)") == (101.3, "observed")
    assert usd_tonne("…", "($/mt)")[1] == "missing"
    assert usd_tonne(-2, "($/mt)")[1] == "nonpositive"
    assert usd_tonne("#VALUE!", "($/mt)")[1] == "invalid"
    with pytest.raises(ValueError):
        usd_tonne(3, "($/kg)")
    assert euro_price("€1.203,45") == 1203.45
    with pytest.raises(ValueError):
        euro_price("€,00")


def test_no_monthly_fill_and_source_week_minimum():
    records = pd.DataFrame({"end": pd.to_datetime(["2024-01-07","2024-01-14","2024-01-21",
                                                  "2024-03-03","2024-03-10"]), "eur": [10, 20, 33, 99, 99]})
    prices, weeks = eu_monthly(records)
    assert prices.iloc[0] == 21
    assert np.isnan(prices.iloc[1]) and weeks.iloc[1] == 2
    assert missing_run(prices.reindex(pd.period_range("2024-01", "2024-03", freq="M"))) == 2


def test_reject_duplicate_source_month(tmp_path):
    book=Workbook()
    sheet=book.active
    sheet.title="Monthly Prices"
    book.create_sheet("Description")
    sheet.append([None,*WB_SERIES])
    sheet.append([None,*["($/mt)"]*len(WB_SERIES)])
    for _ in range(2):
        sheet.append(["1990M01",*[100]*len(WB_SERIES)])
    book.save(tmp_path/"CMO-Historical-Data-Monthly.xlsx")
    with pytest.raises(ValueError,match="Duplicate source months"):
        world_bank(tmp_path)


def test_publication_cutoff_and_mature_labels():
    origin, lag, lead = 51, 2, 6
    cutoff = available_at(origin, lag)
    assert cutoff == 49
    last_train_origin = lag + 12 + training_count(origin, lag, lead, cutoff) - 1
    assert last_train_origin + lead - 1 == cutoff
    original = 100.0 + np.arange(60)
    changed = original.copy()
    changed[cutoff+1:] *= 10
    np.testing.assert_array_equal(vector(original, 0, cutoff, origin+lead-1),
                                  vector(changed, 0, cutoff, origin+lead-1))


@pytest.fixture(scope="module")
def forecast_fixture():
    idx = pd.period_range("2000-01", periods=66, freq="M")
    prices = pd.Series(100+np.linspace(0, 60, 66) + 10*np.sin(np.arange(66)), index=idx)
    start = str(idx[48])
    return prices, start


def test_gap_and_future_prices_do_not_affect_earlier_forecasts_or_quantities(forecast_fixture):
    prices, start = forecast_fixture
    altered = prices.copy()
    changed_at = pd.Period(start, "M") - 1
    altered.loc[changed_at:] += 1000
    end = str(prices.index[53])
    a = forecasts(prices, start, end, 2, 3, 5, ("tree_a",))
    b = forecasts(altered, start, end, 2, 3, 5, ("tree_a",))
    prev = a["origin"].eq(start)
    np.testing.assert_allclose(a.loc[prev,"prediction"], b.loc[prev,"prediction"])
    early_a = a.assign(model=a["model"].replace({"tree_a":"lgbm"}))
    early_b = b.assign(model=b["model"].replace({"tree_a":"lgbm"}))
    x = simulate(index_inputs(prices, early_a, start, end, 2, 100, .01), "lgbm", 3, 2)
    y = simulate(index_inputs(altered, early_b, start, end, 2, 100, .01), "lgbm", 3, 2)
    assert x["q"].iloc[0] == y["q"].iloc[0]
    assert x["realized_price"].iloc[0] != y["realized_price"].iloc[0]
    assert (a["fit_target_max"] <= a["latest_observation"]).all()
    assert (a["fit_origin"] <= a["origin"]).all()


@pytest.mark.parametrize("prices,capacity,holding,first_buy",
                         [([100,100,100],2,1,1), ([100,120,125],2,1,3),
                          ([125,120,100],2,1,1), ([100,120,125],0,1,1),
                          ([100,100,100],2,0,1)])
def test_analytic_first_action(prices, capacity, holding, first_buy):
    q, stock = rolling_plan(prices, holding, capacity)
    assert q[0] == first_buy
    ledger(np.array(prices), holding, q, stock, capacity)


def brute_cost(p, h, cap, start):
    values = []
    for ending in product(range(cap+1), repeat=len(p)-1):
        s = np.array([*ending, 0])
        buy = 1+s-np.r_[start, s[:-1]]
        if buy.min() >= 0:
            values.append(p@buy + h*np.sum(s))
    return min(values)


@pytest.mark.parametrize("capacity,start", [(0,0), (1,0), (2,1), (3,2), (6,3)])
def test_integral_solver_equals_highs_and_brute_force(capacity, start):
    rng = np.random.default_rng(20261204)
    for _ in range(8):
        p = rng.uniform(30, 230, size=4)
        h = float(rng.uniform(0, 25))
        q, s = rolling_plan(p, h, capacity, start)
        qa, sa = lp_plan(p, h, capacity, start)
        truth = brute_cost(p, h, capacity, start)
        assert p@q+h*sum(s) == pytest.approx(truth)
        assert p@qa+h*sum(sa) == pytest.approx(truth)
        ledger(p, h, q, s, capacity, demand=1, start=start)
        shifted, _ = rolling_plan(p+173.5, h, capacity, start)
        np.testing.assert_array_equal(shifted, q)


def test_purchase_limit_continuous_reference():
    q, s = lp_plan([100,200,300], .5, 2, purchase_limit=1.5)
    assert q.max() <= 1.5
    ledger(np.array([100,200,300]), .5, q, s, 2)


def test_ledger_rejects_terminal_stock_and_unmatched_service():
    with pytest.raises(ValueError):
        ledger(np.array([1.0, 1.0]), .02, np.array([2.0,1.0]), np.array([1.0,1.0]), 2)
    with pytest.raises(ValueError):
        ledger(np.array([1.0, 1.0]), .02, np.array([0.0,1.0]), np.zeros(2), 2)


def toy_inputs():
    prices = np.array([101, 109, 105, 78, 105, 200], dtype=float)
    return dict(prices=prices, holding=np.full(6, .3), months=np.arange(6).astype(str), observed=prices+8,
                prior=prices-4, rolling=np.full(6, 105),
                paths={name: np.tile([105., 115., 88.], (6, 1)) for name in ALL_POLICIES},
                q25=np.full(6, 2.0))


@pytest.mark.parametrize("capacity", [0,1,2,6])
def test_oracle_and_feasible_policies_have_equal_economic_inputs(capacity):
    arrays = toy_inputs()
    oracle = simulate(arrays, "oracle", 3, capacity)["cost"].sum()
    for policy in ALL_POLICIES:
        log = simulate(arrays, policy, 3, capacity)
        assert log["q"].sum() == 6 and log["inventory"].iloc[-1] == 0
        assert log["cost"].sum() >= oracle - 1e-8
        if capacity == 0:
            assert log["cost"].sum() == arrays["prices"].sum()


def test_zero_anticipation_at_horizon_one():
    arrays = toy_inputs()
    replay = simulate(arrays, "lgbm", 1, 6)
    assert (replay["q"] == 1).all()


def test_calibration_possesses_no_unmatured_information():
    months = pd.period_range("1999-01", periods=15, freq="M")
    data = pd.DataFrame([dict(series="x", model="lgbm", lag=2, origin=str(m), lead=lead,
                              latest_observation=str(m-2), prediction=100., actual=100.+i+lead,
                              target=str(m+lead-1))
                         for i,m in enumerate(months) for lead in (1,2)])
    altered = data.copy()
    origin = str(months[8])
    changed = altered["target"].gt(str(months[6]))
    altered.loc[changed, "actual"] += 500
    a = calibrate(data, 12, 4)
    b = calibrate(altered, 12, 4)
    for frame in (a, b):
        assert (frame["q10"].dropna() > 0).all()
        assert (frame["q10"].dropna() <= frame["q50"].dropna()).all()
        assert (frame["q50"].dropna() <= frame["q90"].dropna()).all()
    fields = ["q10","q50","q90","spread_q25"]
    np.testing.assert_allclose(a.loc[a["origin"].eq(origin),fields],
                                b.loc[b["origin"].eq(origin),fields], equal_nan=True)


def test_forecast_metric_denominators_and_interval():
    p = pd.DataFrame(dict(panel="wb", series="m", model="rw", lag=2, lead=1, effective_horizon=2,
                          prediction=[10., 10.], actual=[12.,8.], last_observed_price=10.,
                          q10=[9., 7.], q50=[10.,10.], q90=[11.,11.]))
    score, _ = forecast_scores(p,{("wb","m"):2.})
    assert score["mae"].iloc[0] == score["rmse"].iloc[0] == 2
    assert score["mase"].iloc[0] == 1 and score["bias"].iloc[0] == 0
    assert score["coverage80"].iloc[0] == .5 and score["n_interval"].iloc[0] == 2


def test_seeded_block_alignment():
    a = block_indices(72, 6, 20, 9)
    assert a.shape == (20, 72) and a.max() < 72 and a.min() >= 0
    np.testing.assert_array_equal(a, block_indices(72, 6, 20, 9))
    assert (np.diff(a[0].reshape(-1,6),axis=1)==1).all()
