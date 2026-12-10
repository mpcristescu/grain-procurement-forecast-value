"""Inspect source structure and build unfilled, monthly series."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
WB_SHEET = "Monthly Prices"
PERIOD_LABEL = re.compile(r"\d{4}M(?:0[1-9]|1[0-2])")
MISSING = {"", "…", "...", "..", "NA", "N/A"}
WB_SERIES = {
    "Maize": ("maize", "maize", r"Maize \(U\.S\.\)", "included"),
    "Wheat, US SRW": ("srw", "wheat", r"Wheat \(U\.S\.\), no\. 2, soft", "included"),
    "Rice, Thai 5%": ("thai5", "rice", r"Rice \(Thailand\), 5%", "included"),
    "Soybeans": ("soybeans", "soybean", r"Soybeans,", "documented quotation changes including 2025-01"),
    "Wheat, US HRW": ("hrw", "wheat", r"Wheat \(U\.S\.\), no\. 2 hard", "grade changes in 2020-07"),
    "Barley": ("barley", "barley", r"Barley \(U\.S\.\)", "incomplete after 2020-08 and changed basis"),
    "Sorghum": ("sorghum", "sorghum", r"Sorghum \(US\)", "incomplete after 2020-08"),
    "Rice, Thai 25%": ("thai25", "rice", r"Rice \(Thailand\), 25%", "incomplete and duplicate family"),
    "Rice, Thai A.1": ("thaia1", "rice", r"Rice \(Thailand\), 100%", "grade changes in 2006 and duplicate family"),
    "Rice, Viet Namese 5%": ("viet5", "rice", r"Rice \(Vietnam\), 5%", "short development history and duplicate family"),
}
EU_PRODUCTS = {"Feed maize": "maize", "Milling wheat": "wheat", "Breadmaking common wheat": "wheat"}
EU_STAGES = (
    "Departure from silo - after some storage - on truck or other transport means",
    "Free On Board - Incoterm",
    "Deliver to first customer - silo or processing plant - on truck or other transport means",
    "Delivered to a port silo, by train or truck or barge - grain exchange quotation",
    "Delivered to processor after one intermediary",
    "Delivered to processor after one intermediary - grains exchange quotation",
    "Rendu Port - Delivered",
)


def parse_period(label):
    if not isinstance(label, str) or not PERIOD_LABEL.fullmatch(label):
        raise ValueError(f"Unknown period label {label!r}")
    return pd.Period(label.replace("M", "-"), freq="M")


def usd_tonne(value, unit):
    if unit != "($/mt)":
        raise ValueError(f"Unsupported raw unit {unit!r}")
    if value is None or (isinstance(value, str) and value.strip().upper() in MISSING):
        return np.nan, "missing"
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
        return np.nan, "invalid"
    if value <= 0:
        return np.nan, "nonpositive"
    return float(value), "observed"


def missing_run(series):
    largest = run = 0
    for value in series.isna():
        run = run + 1 if value else 0
        largest = max(largest, run)
    return largest


def coverage(series, panel, key, family, definition, reason, start, end, evaluation_start):
    in_study = series.reindex(pd.period_range(start, end, freq="M"))
    dev = in_study.loc[:evaluation_start - 1]
    ev = in_study.loc[evaluation_start:]
    valid = series.dropna()
    # Flag large changes for inspection. Keep every observed positive price.
    extreme = (np.log(series).diff().abs() >= np.log(1.25)).sum()
    return dict(panel=panel, series=key, family=family, definition=definition, eligibility=reason,
                first_observed=str(valid.index.min()), last_observed=str(valid.index.max()),
                source_months=len(series), source_observed=len(valid),
                study_expected=len(in_study), study_observed=int(in_study.notna().sum()),
                development_and_validation_observed=int(dev.notna().sum()),
                test_expected=len(ev), test_observed=int(ev.notna().sum()),
                max_missing_run_study=missing_run(in_study),
                large_adjacent_log_change_flags=int(extreme))


def world_bank(raw):
    with_book = load_workbook(raw / "CMO-Historical-Data-Monthly.xlsx", read_only=True, data_only=True)
    try:
        rows = list(with_book[WB_SHEET].values)
        desc = list(with_book["Description"].values)
        comparison_rows = list(with_book["Mismatch Details"].values) if "Mismatch Details" in with_book.sheetnames else []
        sheets = {sheet.title: [sheet.max_row, sheet.max_column] for sheet in with_book}
    finally:
        with_book.close()
    headers = [i for i, row in enumerate(rows) if all(key in {str(x).strip() for x in row} for key in WB_SERIES)]
    if len(headers) != 1:
        raise ValueError("Could not uniquely locate the monthly price table")
    header = headers[0]
    labels = [str(x).strip() for x in rows[header]]
    records = [(parse_period(row[0]), row) for row in rows[header + 2:] if row[0] is not None]
    if len(records) != len({period for period, _ in records}):
        raise ValueError("Duplicate source months")
    universe = pd.period_range(records[0][0], records[-1][0], freq="M")
    prices = []
    audits = []
    definition_sources = {}
    for label, (key, family, pattern, reason) in WB_SERIES.items():
        column = labels.index(label)
        unit = rows[header + 1][column]
        definition, sources = next((str(row[1]), str(row[19])) for row in desc
                                   if row[1] and re.match(pattern, str(row[1]), re.IGNORECASE))
        definition_sources[key] = sources
        parsed = [usd_tonne(row[column], unit) for _, row in records]
        values = pd.Series([num for num, _ in parsed], index=[p for p, _ in records]).reindex(universe)
        status = pd.Series([flag for _, flag in parsed]).value_counts()
        item = coverage(values, "wb", key, family, definition, reason, "1990-01", "2025-12",
                        pd.Period("2020-01", freq="M"))
        item.update(raw_unit=unit, missing_cells=int(status.get("missing", 0)),
                    invalid_cells=int(status.get("invalid", 0)),
                    nonpositive_cells=int(status.get("nonpositive", 0)), duplicates=0)
        audits.append(item)
        if reason == "included":
            if not values.loc["1990-01":"2025-12"].notna().all():
                raise ValueError(f"Missing price in primary sample for {key}")
            prices.append(values.rename(key))
    schema = dict(sheets=sheets, header_row_1_based=header + 1,
                  units_row_1_based=header + 2, raw_rows=len(records), missing_period_rows=len(universe)-len(records),
                  first_month=str(universe[0]), last_month=str(universe[-1]),
                  workbook_version=next(row[0] for row in rows[:header] if str(row[0]).startswith("Updated")),
                  definitions_providers=definition_sources,
                  workbook_comparison_flags={str(k): int(v) for k, v in
                                             pd.Series([row[1] for row in comparison_rows[4:] if row[1]],
                                                       dtype=str).value_counts().items()})
    return pd.concat(prices, axis=1), audits, schema


def euro_price(text):
    if not isinstance(text, str) or not re.fullmatch(r"€[\d.\u00a0\u202f ]*,\d{1,2}", text):
        raise ValueError(f"Invalid EUR price {text!r}")
    value = float(re.sub(r"[.\s]", "", text[1:]).replace(",", "."))
    if value <= 0:
        raise ValueError(f"Nonpositive EU price {text!r}")
    return value


def eu_monthly(frame):
    # Group by the end-of-week date. The last week's committee date may fall
    # in the following month, still before the two-month-lag decision.
    frame = frame.assign(month=frame["end"].dt.to_period("M"))
    estimates = frame.groupby("month")["eur"].agg(["mean", "size"])
    return estimates["mean"].where(estimates["size"].ge(3)), estimates["size"]


def europe(raw):
    sources = sorted(raw.glob("ec_bulk_*.json"))
    if not sources:
        return pd.DataFrame(), [], {"status": "No EU snapshots"}
    records = []
    source_counts = {}
    for source in sources:
        block = json.loads(source.read_text(encoding="utf-8"))
        records.extend(block)
        source_counts[source.name] = len(block)
    fields = ["memberStateCode", "productName", "marketName", "stageName",
              "unit", "beginDate", "endDate", "referencePeriod", "weekNumber", "price"]
    df = pd.DataFrame(records).loc[:, fields]
    exact_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    source_keys = set(map(tuple, df[fields].itertuples(index=False, name=None)))
    key = fields[:7]
    conflicts = df.duplicated(subset=key, keep=False)
    conflict_rows = df.loc[conflicts].copy()
    # Exclude every conflicting week unless there is a unique observed record.
    df = df.loc[~conflicts].copy()
    date_fields = {"beginDate": "begin", "endDate": "end", "referencePeriod": "available"}
    for field, column in date_fields.items():
        df[column] = pd.to_datetime(df[field], format="%d/%m/%Y", errors="raise")
    df["family"] = df["productName"].map(EU_PRODUCTS)
    candidate = df.loc[df["family"].notna() & df["stageName"].isin(EU_STAGES)
                       & df["unit"].eq("TONNES") & ~df["marketName"].eq("National Average")].copy()
    parsed = []
    price_flags = []
    for quotation in candidate["price"]:
        try:
            parsed.append(euro_price(quotation))
            price_flags.append("observed")
        except ValueError:
            parsed.append(np.nan)
            price_flags.append(str(quotation))
    candidate["eur"] = parsed
    price_codes = pd.Series(price_flags, dtype=str).value_counts()
    candidate = candidate.loc[candidate["eur"].notna()].copy()
    if not (candidate["end"] - candidate["begin"]).dt.days.eq(6).all():
        raise ValueError("EU dates do not represent seven-day observations")
    candidate["available"] = pd.to_datetime(candidate["available"])
    if not (candidate["available"] > candidate["end"]).all():
        raise ValueError("EU release dates must follow the end of the price week")
    publication_limit = (candidate["end"].dt.to_period("M") + 2).dt.to_timestamp()
    late = int((candidate["available"] >= publication_limit).sum())
    if late:
        raise ValueError("EU records exceed the common lag convention")

    start, end = pd.Period("2017-01", "M"), pd.Period("2025-12", "M")
    test_start = pd.Period("2023-01", "M")
    audits = []
    candidates = {}
    for series_id, frame in candidate.groupby(key[:4], dropna=False):
        iso, product, market, stage = series_id
        family = EU_PRODUCTS[product]
        identifier = "|".join(series_id)
        months, weeks = eu_monthly(frame)
        months = months.reindex(pd.period_range(months.index.min(), months.index.max(), freq="M"))
        check = months.reindex(pd.period_range(start, end, freq="M"))
        reason = "eligible" if check.notna().all() else "incomplete 2017 to 2025 under three-week minimum"
        row = coverage(months, "eu", identifier, family, f"{market}, {product}, {stage}", reason,
                       start, end, test_start)
        row.update(country=iso, market=market, product=product, stage=stage, raw_unit="EUR/tonne",
                   candidate_weeks=len(frame), months_with_fewer_than_three_weeks=int(weeks.lt(3).sum()))
        if reason == "eligible":
            candidates[identifier] = months
        audits.append(row)

    checks = {}
    for source in sorted(raw.glob("ec_sample_*.json")):
        alternative = json.loads(source.read_text(encoding="utf-8"))
        same = sum(tuple(item.get(field) for field in fields) in source_keys for item in alternative)
        checks[source.name] = dict(rows=len(alternative), matched= same, unmatched=len(alternative) - same)

    schema = dict(source_counts=source_counts, records=len(records), exact_duplicate_rows=exact_duplicates,
                  quarantined_conflicting_rows=len(conflict_rows), homogeneous_weekly_records=len(candidate),
                  max_committee_lag_days=int((candidate["available"] - candidate["end"]).dt.days.max()),
                  record_keys=key, cross_filter_check=checks, provisional_candidates=list(candidates),
                  excluded_price_codes={str(k): int(v) for k, v in price_codes.items() if k != "observed"})
    eligible = pd.DataFrame(candidates)
    return eligible, audits, schema


def audit(root=ROOT):
    raw = root / "data" / "raw"
    out = root / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    wb, wb_audit, wb_schema = world_bank(raw)
    eu, eu_audit, eu_schema = europe(raw)
    for panel, frame in (("wb", wb), ("eu", eu)):
        if not frame.empty:
            frame.to_csv(out / f"{panel}_prices.csv", index_label="month")
    audited = pd.DataFrame(wb_audit + eu_audit)
    audited.to_csv(root / "data" / "series_coverage.csv", index=False)
    (root / "data" / "schema.json").write_text(json.dumps({"wb": wb_schema, "eu": eu_schema},
                                                         ensure_ascii=False, indent=2), encoding="utf-8")
    return audited


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    audited = audit(parser.parse_args().root)
    print(audited.loc[audited["eligibility"].isin(["included", "eligible"]),
                      ["panel", "series", "study_observed", "test_observed"]].to_string(index=False))
