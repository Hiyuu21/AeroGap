"""Backfill December 2026 for the sensors listed in stations.csv."""

import csv
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError

from openaq_ingest import get_json, normalize

START = datetime(2026, 12, 1, tzinfo=timezone.utc)
STOP = datetime(2027, 1, 1, tzinfo=timezone.utc)
FIELDS = ['location_id', 'sensor_id', 'sensor_name', 'parameter', 'units',
          'datetime_utc', 'value', 'source']
OUTPUT = Path('data/processed/openaq_hourly_pm25_backfilled_2026-12.csv')
REPORT = Path('reports/openaq_backfill_2026-12.csv')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def stamp(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError(f'UTC offset missing: {value}')
    return dt.astimezone(timezone.utc)


def key(row):
    return row['location_id'], row['sensor_id'], stamp(row['datetime_utc'])


def request(path, api_key, params):
    for attempt in range(5):
        try:
            return get_json(path, api_key, params)
        except HTTPError as exc:
            if exc.code != 429 or attempt == 4:
                raise
            delay = exc.headers.get('Retry-After', '60')
            time.sleep(max(1, min(120, int(delay) if delay.isdigit() else 60)))


def longest_gap(hours):
    longest = current = 0
    dt = START
    while dt < STOP:
        current = 0 if dt in hours else current + 1
        longest = max(longest, current)
        dt += timedelta(hours=1)
    return longest


def main():
    api_key = os.environ.get('OPENAQ_API_KEY')
    if not api_key:
        raise SystemExit('OPENAQ_API_KEY is required')
    stations = read_csv(Path('data/metadata/stations.csv'))
    existing = {}
    for row in read_csv(Path('data/processed/openaq_hourly_pm25.csv')):
        k = key(row)
        if k in existing and existing[k] != row:
            raise ValueError(f'Conflicting existing records: {k}')
        existing[k] = row
    run = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    raw = Path('data/raw/openaq_backfill') / run
    raw.mkdir(parents=True)
    report = []
    for station in stations:
        sid, sensor_id = station['location_id'], station['pm25_sensor_id']
        sensor_list = request(f'/locations/{sid}/sensors', api_key, {'limit': '100'})
        sensors = [s for s in sensor_list['results'] if str(s['id']) == sensor_id]
        if len(sensors) != 1:
            raise ValueError(f'Sensor {sensor_id} not found at location {sid}')
        sensor = sensors[0]
        parameter = sensor.get('parameter', {})
        if parameter.get('name') != 'pm25' or parameter.get('units') != 'µg/m³':
            raise ValueError(f'Unexpected parameter or units for sensor {sensor_id}')
        before = {k[2] for k, r in existing.items()
                  if k[:2] == (sid, sensor_id) and START <= k[2] < STOP and r['value'].strip()}
        added = conflicts = 0
        page = 1
        while True:
            params = {'datetime_from': START.isoformat(), 'datetime_to': STOP.isoformat(),
                      'limit': '1000', 'page': str(page)}
            payload = request(f'/sensors/{sensor_id}/hours', api_key, params)
            (raw / f'location_{sid}_page_{page}.json').write_text(
                json.dumps({'location_id': sid, 'sensor_id': sensor_id, 'request': params,
                            'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
                            'response': payload}), encoding='utf-8')
            rows = payload['results']
            for row in normalize(sid, sensor, rows):
                k = key(row)
                if not START <= k[2] < STOP or not row['value'].strip():
                    continue
                if k[2].minute or k[2].second or k[2].microsecond:
                    raise ValueError(f'Non-hourly timestamp: {k}')
                if k in existing and existing[k]['value'].strip():
                    if float(existing[k]['value']) != float(row['value']):
                        conflicts += 1
                    continue  # Preserve the existing observed value.
                existing[k] = row
                added += 1
            found = payload.get('meta', {}).get('found')
            if not rows or (str(found).isdigit() and page * int(payload.get('meta', {}).get('limit') or 1000) >= int(found)):
                break
            if found is None and len(rows) < int(payload.get('meta', {}).get('limit') or 1000):
                break
            page += 1
            if page > 100:
                raise RuntimeError('Unexpected pagination length')
        after = {k[2] for k, r in existing.items()
                 if k[:2] == (sid, sensor_id) and START <= k[2] < STOP and r['value'].strip()}
        expected = int((STOP - START).total_seconds() / 3600)
        report.append([sid, sensor_id, expected, len(before), added, len(after),
                       expected - len(after), longest_gap(after), conflicts])
        print(f'{sid}: {len(before)} before, {len(after)} after, {added} added')

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(existing[k] for k in sorted(existing))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['location_id', 'sensor_id', 'expected_hours', 'before_hours',
                         'added_records', 'after_hours', 'missing_hours', 'longest_gap_hours',
                         'conflicting_values_kept_existing'])
        writer.writerows(report)
    print(f'Saved {OUTPUT} and {REPORT}')


if __name__ == '__main__':
    main()
