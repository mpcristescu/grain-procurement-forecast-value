# Grain price forecasts and procurement value

The study pairs World Bank monthly grain benchmarks with a rolling historical procurement experiment and repeats the evaluation on one independently sourced Romanian milling wheat quotation. The analysis retains gains and losses and treats the perfect-information policy as a bound.

## Reproduce the analysis

Python 3.13.7 was used with the transitive dependency lock in `requirements.txt`. A CPU is sufficient. Install dependencies in an isolated environment, acquire the source snapshots and run the complete pipeline.

```text
python -m pip install -r requirements.txt
python src/acquire_data.py
python run_all.py --no-figures
python -m pytest -q tests
```

`python run_all.py` additionally exports the quantitative graphics and table data. These files are placed in the adjacent `submission_agriculture` directory. The clean research archive contains no Word template or manuscript builder. Python writes into a local project tree. No account or private data is necessary.

Acquisition checks every result against `data/source_snapshots.json`, including workbook structure and archive CRCs. The providers may revise historical values or replace a file at an unchanged URL. A changed hash stops exact replication. Use the corresponding archived bytes if available, retain the original hashes and treat any run on a newer vintage as a separate exercise. Public source files are downloaded from the original providers. The raw workbook and API responses are retained locally and excluded from distributable packages.

`config/protocol_frozen.yaml` describes the pre-evaluation design. `config/protocol_sha256.txt` records its hash and internal lock time. `config/validation_selection.json` records the tree and benchmark selections made before final evaluation. `data/data_manifest.csv`, `data/schema.json` and `data/series_coverage.csv` record provenance, schema and eligibility.

The pipeline uses expanding quarterly fits, computes publication-aware monthly forecasts, calibrates intervals on matured relative residuals, and replays matched procurement policies. The final price and decision Parquet files are written locally. CSV files report normalized costs, oracle gaps and the forecasts' predictive and threshold diagnostics. `src/independent_audit.py` independently reconciles the recorded results and checks the first committed action with a separate LP.

```text
python src/independent_audit.py
```

In the study archive the verified aggregate CSV and JSON files are retained under `results`. A new run can regenerate the underlying records. Data access and reuse are governed by the respective providers' terms. The two benchmark sources use different currencies and stages of delivery.
