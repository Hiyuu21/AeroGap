"""Download recent hourly PM2.5 data from selected OpenAQ locations.

The script keeps raw API responses and maintains a de-duplicated CSV suitable
for exploratory analysis. It intentionally does not impute missing values.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_ROOT = "https://api.openaq.org/v3"
# DEFAULT_LOCATION_IDS = "6551644,6308396"
DEFAULT_LOCATION_IDS = "6551644,6308396,3331918,3400978,6488126,6531214" # Updated to include more stations


def get_json(path: str, api_key: str, params: dict[str, str] | None = None) -> dict:
    query = f"?{urlencode(params)}" if params else ""
    request = Request(
        f"{API_ROOT}{path}{query}",
        headers={"X-API-Key": api_key, "Accept": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        if response.status != 200:
            raise RuntimeError(f"OpenAQ returned HTTP {response.status} for {path}")
        return json.load(response)


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def sensor_for_pm25(location_id: str, api_key: str) -> dict:
    payload = get_json(f"/locations/{location_id}/sensors", api_key, {"limit": "100"})
    sensors = payload.get("results", [])
    matches = [
        sensor
        for sensor in sensors
        if str(sensor.get("parameter", {}).get("name", "")).lower() in {"pm25", "pm2.5"}
    ]
    if not matches:
        raise RuntimeError(f"No PM2.5 sensor found for OpenAQ location {location_id}")
    # Prefer the sensor with the latest reported observation.
    matches.sort(key=lambda item: item.get("datetimeLast", {}).get("utc", ""), reverse=True)
    return matches[0]


def fetch_hourly(sensor_id: str, start: datetime, end: datetime, api_key: str) -> list[dict]:
    rows: list[dict] = []
    page = 1
    while True:
        payload = get_json(
            f"/sensors/{sensor_id}/hours",
            api_key,
            {
                "datetime_from": start.isoformat().replace("+00:00", "Z"),
                "datetime_to": end.isoformat().replace("+00:00", "Z"),
                "limit": "1000",
                "page": str(page),
            },
        )
        results = payload.get("results", [])
        rows.extend(results)
        meta = payload.get("meta", {})
        found = meta.get("found")
        if not results or (isinstance(found, int) and len(rows) >= found) or len(results) < 1000:
            break
        page += 1
    return rows


def normalize(location_id: str, sensor: dict, rows: list[dict]) -> list[dict[str, str]]:
    output = []
    for row in rows:
        period = row.get("period", {})
        dt = period.get("datetimeFrom", {}).get("utc")
        if not dt:
            continue
        output.append(
            {
                "location_id": str(location_id),
                "sensor_id": str(sensor["id"]),
                "sensor_name": str(sensor.get("name", "")),
                "parameter": str(sensor.get("parameter", {}).get("name", "pm25")),
                "units": str(sensor.get("parameter", {}).get("units", "")),
                "datetime_utc": dt,
                "value": "" if row.get("value") is None else str(row["value"]),
                "source": "OpenAQ v3 /hours",
            }
        )
    return output


def merge_csv(path: Path, new_rows: list[dict[str, str]]) -> None:
    fields = [
        "location_id",
        "sensor_id",
        "sensor_name",
        "parameter",
        "units",
        "datetime_utc",
        "value",
        "source",
    ]
    existing: dict[tuple[str, str, str], dict[str, str]] = {}
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (row["location_id"], row["sensor_id"], row["datetime_utc"])
                existing[key] = row
    for row in new_rows:
        key = (row["location_id"], row["sensor_id"], row["datetime_utc"])
        existing[key] = row

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(existing):
            writer.writerow(existing[key])


def main() -> int:
    api_key = os.environ.get("OPENAQ_API_KEY")
    if not api_key:
        print("OPENAQ_API_KEY is required", file=sys.stderr)
        return 2

    location_ids = [
        item.strip()
        for item in os.environ.get("OPENAQ_LOCATION_IDS", DEFAULT_LOCATION_IDS).split(",")
        if item.strip()
    ]
    end = utc_now()
    start = end - timedelta(days=int(os.environ.get("OPENAQ_LOOKBACK_DAYS", "2")))
    run_stamp = end.strftime("%Y%m%dT%H%M%SZ")
    raw_dir = Path("data/raw/openaq") / run_stamp
    all_rows: list[dict[str, str]] = []
    raw_dir.mkdir(parents=True, exist_ok=True)

    for location_id in location_ids:
        sensor = sensor_for_pm25(location_id, api_key)
        rows = fetch_hourly(str(sensor["id"]), start, end, api_key)
        raw_payload = {
            "retrieved_at_utc": end.isoformat(),
            "location_id": location_id,
            "sensor": sensor,
            "start_utc": start.isoformat(),
            "end_utc": end.isoformat(),
            "results": rows,
        }
        (raw_dir / f"location_{location_id}.json").write_text(
            json.dumps(raw_payload, indent=2), encoding="utf-8"
        )
        all_rows.extend(normalize(location_id, sensor, rows))

    merge_csv(Path("data/processed/openaq_hourly_pm25.csv"), all_rows)
    print(f"Saved {len(all_rows)} hourly rows for {len(location_ids)} locations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
