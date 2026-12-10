"""Acquire and hash the official historical price snapshots."""

import argparse
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
WB_PAGE = "https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/world-bank-commodities-price-data-the-pink-sheet"
WB = WB_PAGE.rsplit("/", 1)[0] + "/related/"
EC = "https://api.tech.ec.europa.eu/agrifood/"
EC_DOC = "https://agridata.ec.europa.eu/extensions/API_Documentation/cereals.html"
COUNTRIES = ("RO", "FR", "DE", "PL")
PRICES_XLSX = "CMO-Historical-Data-Monthly.xlsx"
RELEASE = "CMO-Pink-Sheet-December-2026.pdf"
WB_TERMS = "https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets"
EC_TERMS = "https://commission.europa.eu/legal-notice_en"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def request_snapshot(url, params):
    """Keep requests bounded and honor observed provider throttling."""
    for delay in (4, 8, 16, None):
        response = requests.get(url, params=params, timeout=(15, 75))
        if response.status_code not in (429, 502, 503, 504) or delay is None:
            return response
        retry_after = response.headers.get("Retry-After", "")
        pause = max(delay, int(retry_after)) if retry_after.isdecimal() else delay
        if pause > 60:
            return response
        time.sleep(pause)


def retrieve(raw, name, url, kind, expected, existing, provider, documentation,
             terms, params=None):
    target = raw / name
    log = dict(filename=name, provider=provider, original_url=url, parameters=params,
               documentation=documentation, reuse_terms=terms)
    if target.exists() and name in existing:
        log.update(existing[name])
        content = target.read_bytes()
    else:
        log["retrieval_utc"] = datetime.now(timezone.utc).isoformat()
        response = request_snapshot(url, params)
        log.update(resolved_url=response.url, http_status=response.status_code,
                   last_modified=response.headers.get("Last-Modified"),
                   content_type=response.headers.get("Content-Type"))
        response.raise_for_status()
        content = response.content
    sha = digest(content)
    prior = existing.get(name, {}).get("sha256")
    if (expected and sha != expected) or (prior and sha != prior):
        raise ValueError(f"{name}: provider snapshot has changed, SHA-256={sha}")
    if kind == "xlsx":
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if archive.testzip() is not None or "xl/workbook.xml" not in archive.namelist():
                raise ValueError(f"{name}: invalid XLSX")
    elif kind == "pdf":
        if not content.startswith(b"%PDF"):
            raise ValueError(f"{name}: invalid PDF")
    else:
        records = json.loads(content)
        if kind == "records":
            if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
                raise ValueError(f"{name}: expected JSON record array")
            log["records"] = len(records)
        elif not isinstance(records, dict) or "/api/cereal/prices" not in records.get("paths", {}):
            raise ValueError(f"{name}: unexpected OpenAPI specification")
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(target)
    elif digest(target.read_bytes()) != sha:
        raise ValueError(f"{name}: existing local snapshot differs")
    log.update(bytes=len(content), sha256=sha, integrity="passed")
    return log


def acquire(root=ROOT, include_eu=True):
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    csv_path = root / "data" / "data_manifest.csv"
    provenance = root / "data" / "source_snapshots.json"
    locked = json.loads(provenance.read_text(encoding="utf-8")) if provenance.exists() else {}
    existing = {}
    if csv_path.exists():
        existing = pd.read_csv(csv_path).set_index("filename", drop=False).fillna("").to_dict("index")
    # Register first-download provenance if an official file was acquired during schema inspection.
    for path in (root / "logs").glob("*source_probes.json"):
        for entry in json.loads(path.read_text(encoding="utf-8")):
            if "error" not in entry and entry["filename"] not in existing:
                entry["retrieval_utc"] = entry.pop("retrieved_utc")
                existing[entry["filename"]] = {k: v for k, v in entry.items() if k != "sample"}
    initial_path = root / "logs" / "initial_acquisition.json"
    if initial_path.exists():
        for entry in json.loads(initial_path.read_text(encoding="utf-8")):
            if "error" not in entry and entry["filename"] not in existing:
                entry["retrieval_utc"] = entry.pop("retrieved_utc")
                entry["content_type"] = entry.pop("type")
                existing[entry["filename"]] = entry

    specs = [(PRICES_XLSX, WB + PRICES_XLSX, "xlsx", "World Bank", WB_PAGE, WB_TERMS, None),
             (RELEASE, WB + RELEASE, "pdf", "World Bank", WB_PAGE, WB_TERMS, None)]
    if include_eu:
        specs.append(("ec_cereals_api_schema.json", EC + "v3/api-docs/cereals", "schema",
                      "European Commission", EC_DOC, EC_TERMS, None))
        for label in ("products", "stages", "markets"):
            specs.append((f"ec_{label}.json", EC + f"api/cereal/{label}", "records",
                          "European Commission", EC_DOC, EC_TERMS, None))
        for iso in COUNTRIES:
            params = dict(memberStateCodes=iso, beginDate="01/01/2000", endDate="31/12/2025")
            specs.append((f"ec_bulk_{iso}.json", EC + "api/cereal/prices",
                          "records", "European Commission", EC_DOC, EC_TERMS, params))
            verify = dict(memberStateCodes=iso, beginDate="01/07/2025", endDate="31/08/2025")
            specs.append((f"ec_sample_{iso}_2025.json", EC + "api/cereal/prices",
                          "records", "European Commission", EC_DOC, EC_TERMS, verify))

    def job(spec):
        name, url, kind, who, doc, terms, params = spec
        try:
            return retrieve(raw, name, url, kind, locked.get(name), existing, who, doc, terms, params)
        except (ValueError, KeyError, requests.RequestException, zipfile.BadZipFile) as exc:
            return dict(filename=name, provider=who, original_url=url, parameters=params,
                        retrieval_utc=datetime.now(timezone.utc).isoformat(), error=str(exc))

    with ThreadPoolExecutor(max_workers=3) as pool:
        logs = list(pool.map(job, specs))
    failures = [row for row in logs if row.get("error")]
    pd.DataFrame(logs).to_csv(csv_path, index=False)
    if failures:
        raise RuntimeError(json.dumps(failures, indent=2))
    updated = locked | {row["filename"]: row["sha256"] for row in logs}
    if updated != locked:
        provenance.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return logs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wb-only", action="store_true", help="Acquire the two primary snapshots")
    args = parser.parse_args()
    for result in acquire(include_eu=not args.wb_only):
        print(result["filename"], result["bytes"], result.get("records", ""), result["sha256"])
