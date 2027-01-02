"""Build a UTC hourly analysis table without imputing PM2.5."""

import argparse
import csv
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

WEATHER = (
    'temperature_2m', 'relative_humidity_2m', 'precipitation',
    'wind_speed_10m', 'wind_direction_10m', 'surface_pressure', 'cloud_cover',
)


def utc_hour(value):
    stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        raise ValueError(f'Timestamp lacks timezone: {value}')
    stamp = stamp.astimezone(timezone.utc)
    if stamp.minute or stamp.second or stamp.microsecond:
        raise ValueError(f'Expected an hourly timestamp: {value}')
    return stamp


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def insert_unique(records, key, value, source):
    if key in records and records[key] != value:
        raise ValueError(f'Conflicting records for {key} in {source}')
    records[key] = value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', required=True, type=date.fromisoformat)
    parser.add_argument('--end', required=True, type=date.fromisoformat, help='Inclusive UTC date')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--openaq-input', type=Path, default=Path('data/processed/openaq_hourly_pm25.csv'))
    args = parser.parse_args()
    if args.end < args.start:
        parser.error('end must be on or after start')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    start = datetime.combine(args.start, time.min, timezone.utc)
    stop = datetime.combine(args.end + timedelta(days=1), time.min, timezone.utc)
    stations = {}
    for row in read_csv(Path('data/metadata/stations.csv')):
        sid = row['location_id']
        if sid in stations:
            raise ValueError(f'Duplicate station ID: {sid}')
        stations[sid] = row['station_name']

    air = {}
    for row in read_csv(args.openaq_input):
        sid = row['location_id']
        if sid not in stations:
            continue
        stamp = utc_hour(row['datetime_utc'])
        if not start <= stamp < stop:
            continue
        if row['parameter'].lower() != 'pm25' or row['units'] != 'µg/m³':
            raise ValueError(f'Unexpected PM2.5 parameter or units for {sid}')
        insert_unique(air, (sid, stamp), (row['sensor_id'], row['value'].strip()), 'OpenAQ')

    weather = {}
    files = sorted(Path('data/raw/meteo/historical').glob('*.csv'))
    if not files:
        raise FileNotFoundError('No historical weather CSV files found')
    for path in files:
        for row in read_csv(path):
            sid = row['station_id']
            if sid not in stations:
                continue
            stamp = utc_hour(row['datetime_utc'])
            if start <= stamp < stop:
                insert_unique(weather, (sid, stamp), tuple(row[name] for name in WEATHER), path)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ['location_id', 'station_name', 'datetime_utc', 'sensor_id',
              'pm25_observed_ug_m3', 'pm25_missing', *WEATHER, 'weather_missing']
    with args.output.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for sid, name in sorted(stations.items()):
            observed = 0
            stamp = start
            while stamp < stop:
                sensor, pm25 = air.get((sid, stamp), ('', ''))
                meteo = weather.get((sid, stamp), ('',) * len(WEATHER))
                observed += bool(pm25)
                writer.writerow([sid, name, stamp.isoformat().replace('+00:00', 'Z'),
                                 sensor, pm25, int(not pm25), *meteo,
                                 int(any(not value.strip() for value in meteo))])
                stamp += timedelta(hours=1)
            print(f'{sid}: {observed} observed PM2.5 hours')
    print(f'Saved {args.output}. Missing means absent from local data, not confirmed outage.')


if __name__ == '__main__':
    main()
