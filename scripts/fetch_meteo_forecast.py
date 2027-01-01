"""Archive Open-Meteo weather and CAMS air quality forecasts for one location."""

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
    parser.add_argument('--out', type=Path, default=Path('data/raw/meteo/forecast'))
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    sources = [
        ('weather', 'https://api.open-meteo.com/v1/forecast',
         'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,surface_pressure,cloud_cover'),
        ('air_quality', 'https://air-quality-api.open-meteo.com/v1/air-quality',
         'pm2_5,pm10,nitrogen_dioxide'),
    ]
    for name, endpoint, variables in sources:
        params = dict(latitude=args.lat, longitude=args.lon, hourly=variables,
                      timezone='GMT', forecast_days=3)
        with urlopen(endpoint + '?' + urlencode(params), timeout=90) as response:
            payload = json.load(response)
        hourly = payload['hourly']
        fields = variables.split(',')
        times = hourly['time']
        if any(len(hourly[field]) != len(times) for field in fields):
            raise ValueError(f'{name}: hourly arrays have inconsistent lengths')
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        stem = f'{args.station}_{stamp}'
        with (folder / f'{stem}.json').open('w', encoding='utf-8') as f:
            json.dump({'source': name, 'request': params, 'station_id': args.station,
                       'retrieved_at_utc': stamp, 'response': payload}, f)
        with (folder / f'{stem}.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['station_id', 'retrieved_at_utc', 'valid_time_utc', *fields])
            for i, time in enumerate(times):
                writer.writerow([args.station, stamp, time + 'Z', *(hourly[field][i] for field in fields)])
        print(f'Saved {len(times)} {name} forecast rows for {args.station}.')


if __name__ == '__main__':
    main()
