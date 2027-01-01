"""Download Open-Meteo historical weather for one station coordinate."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--station', required=True)
    parser.add_argument('--lat', type=float, required=True)
    parser.add_argument('--lon', type=float, required=True)
    parser.add_argument('--start', required=True, help='YYYY-MM-DD')
    parser.add_argument('--end', required=True, help='YYYY-MM-DD, inclusive')
    parser.add_argument('--out', type=Path, default=Path('data/raw/meteo/historical'))
    args = parser.parse_args()
    start = datetime.strptime(args.start, '%Y-%m-%d').date()
    end = datetime.strptime(args.end, '%Y-%m-%d').date()
    if end < start:
        parser.error('end must be on or after start')
    variables = 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,surface_pressure,cloud_cover'
    params = dict(latitude=args.lat, longitude=args.lon, start_date=args.start,
                  end_date=args.end, hourly=variables, timezone='GMT')
    url = 'https://archive-api.open-meteo.com/v1/archive?' + urlencode(params)
    with urlopen(url, timeout=90) as response:
        payload = json.load(response)
    hourly = payload['hourly']
    fields = variables.split(',')
    times = hourly['time']
    if any(len(hourly[field]) != len(times) for field in fields):
        raise ValueError('Hourly arrays have inconsistent lengths')
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f'{args.station}_{args.start}_{args.end}'
    with (args.out / f'{stem}.json').open('w', encoding='utf-8') as f:
        json.dump({'source': 'Open-Meteo historical weather', 'request': params,
                   'station_id': args.station, 'retrieved_at_utc': datetime.now(timezone.utc).isoformat(),
                   'response': payload}, f)
    with (args.out / f'{stem}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['station_id', 'datetime_utc', *fields])
        for i, time in enumerate(times):
            writer.writerow([args.station, time + 'Z', *(hourly[field][i] for field in fields)])
    print(f'Saved {len(times)} hourly weather rows. Units are in the JSON response.')


if __name__ == '__main__':
    main()
