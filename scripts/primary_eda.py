"""Descriptive station-level EDA. No imputation or model fitting."""
import argparse
import csv
import hashlib
import math
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

WEATHER = ['temperature_2m', 'relative_humidity_2m', 'precipitation',
           'wind_speed_10m', 'surface_pressure', 'cloud_cover']


def number(s):
    if s is None or not s.strip():
        return None
    x = float(s)
    if not math.isfinite(x):
        raise ValueError('Non-finite numeric value')
    return x


def pearson(pairs):
    if len(pairs) < 3:
        return None
    a, b = zip(*pairs)
    if statistics.pstdev(a) == 0 or statistics.pstdev(b) == 0:
        return None
    return statistics.correlation(a, b)


def quantile(values, p):
    x = (len(values) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def fmt(x):
    return 'NA' if x is None else f'{x:.2f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    args = parser.parse_args()
    with args.input.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f, strict=True))
    groups = {}
    for r in rows:
        dt = datetime.fromisoformat(r['datetime_utc'].replace('Z', '+00:00'))
        if dt.tzinfo is None:
            raise ValueError('Timestamp lacks timezone')
        dt = dt.astimezone(timezone.utc)
        if dt.minute or dt.second or dt.microsecond:
            raise ValueError('Expected hourly timestamps')
        group = groups.setdefault(r['location_id'], {})
        if dt in group:
            raise ValueError('Duplicate station timestamp')
        pm = number(r['pm25_observed_ug_m3'])
        if (pm is None) != (r['pm25_missing'] == '1'):
            raise ValueError('Inconsistent PM2.5 missingness flag')
        group[dt] = (pm, {w: number(r[w]) for w in WEATHER})
    if not groups:
        raise ValueError('Empty data')
    args.out.mkdir(parents=True, exist_ok=False)
    report = ['# Primary data EDA', '',
              'Descriptive analysis of the collected station data. Beijing data and forecasting models are untouched.', '',
              f'Input SHA-256: `{hashlib.sha256(args.input.read_bytes()).hexdigest()}`', '',
              'Station labels S1–S6 follow ascending location ID. Times are UTC except the local-hour plot (UTC+8).', '',
              '| Station | Observed / grid hours | Mean | Median | IQR | Missing runs | Longest run (h) |',
              '|---|---:|---:|---:|---:|---:|---:|']
    lag_lines = ['| Station | Lag 1 h (pairs) | Lag 24 h (pairs) | Lag 168 h (pairs) |', '|---|---:|---:|---:|']
    weather_lines = ['| Station | ' + ' | '.join(WEATHER) + ' |', '|---|' + '---:|' * len(WEATHER)]
    profiles = []
    for i, (_, g) in enumerate(sorted(groups.items()), 1):
        times = sorted(g)
        if any(b-a != timedelta(hours=1) for a, b in zip(times, times[1:])):
            raise ValueError('Expected complete hourly grid per station')
        vals = [g[t][0] for t in times]
        obs = sorted(v for v in vals if v is not None)
        if not obs:
            raise ValueError('Station has no observations')
        runs = []
        length = 0
        for v in vals + [0]:
            if v is None:
                length += 1
            elif length:
                runs.append(length)
                length = 0
        label = f'S{i}'
        q1, med, q3 = (quantile(obs, p) for p in (.25, .5, .75))
        report.append(f'| {label} | {len(obs)} / {len(vals)} | {statistics.mean(obs):.2f} | {med:.2f} | {q3-q1:.2f} | {len(runs)} | {max(runs, default=0)} |')
        lags = []
        for lag in (1, 24, 168):
            pairs = [(vals[j-lag], vals[j]) for j in range(lag, len(vals))
                     if vals[j-lag] is not None and vals[j] is not None]
            lags.append(f'{fmt(pearson(pairs))} ({len(pairs)})')
        lag_lines.append('| ' + ' | '.join([label, *lags]) + ' |')
        correlations = []
        for w in WEATHER:
            pairs = [(g[t][0], g[t][1][w]) for t in times if g[t][0] is not None and g[t][1][w] is not None]
            correlations.append(f'{fmt(pearson(pairs))} ({len(pairs)})')
        weather_lines.append('| ' + ' | '.join([label, *correlations]) + ' |')
        profile = []
        for hour in range(24):
            subset = [g[t][0] for t in times if (t.hour + 8) % 24 == hour and g[t][0] is not None]
            profile.append(statistics.mean(subset) if subset else None)
        profiles.append((label, profile))
    report += ['', 'PM2.5 summaries are in µg/m³; IQR is the 75th minus 25th percentile.', '',
               '## Lagged association', '', 'Pearson correlations use pairs at exact hourly offsets. Counts are in parentheses.', '', *lag_lines,
               '', '## Weather associations', '',
               'Concurrent Pearson correlations, calculated separately per station using available pairs. Wind direction is circular and excluded from ordinary Pearson correlation.', '', *weather_lines,
               '', '## Interpretation and limitations', '',
               'See the local-hour profiles in `daily_profiles.svg`. Each hour averages only observed values; missingness can distort the profile.',
               'Weather values are retrospective Open-Meteo model estimates. These associations are exploratory, not causal or evidence of forecast improvement.',
               'Remaining gaps are missing from the available OpenAQ records; their causes are unverified. One month cannot establish annual seasonality.',
               'No values were imputed or removed, and no model was trained. Different stations and hours are not independent.',
               '', '## Procedural reference', '',
               'Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. https://doi.org/10.48550/arXiv.2609.00065']
    (args.out / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    width, height = 800, 120 + 120 * len(profiles)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="30" y="28" font-family="sans-serif" font-size="19">Mean observed PM2.5 by local hour (UTC+8)</text>']
    maximum = max(v for _, p in profiles for v in p if v is not None) or 1
    for i, (label, profile) in enumerate(profiles):
        top = 48 + i * 120
        svg.append(f'<text x="12" y="{top+25}" font-family="sans-serif" font-size="14">{label}</text>')
        svg.append(f'<path d="M 65 {top} V {top+85} H 765" stroke="#999" fill="none"/>')
        svg.append(f'<text x="30" y="{top+10}" font-family="sans-serif" font-size="11">{maximum:.0f}</text>')
        svg.append(f'<text x="43" y="{top+85}" font-family="sans-serif" font-size="11">0</text>')
        last = None
        for h, value in enumerate(profile):
            if value is None:
                last = None
                continue
            x, y = 65 + h * 700 / 23, top + 85 - value / maximum * 80
            if last is not None:
                svg.append(f'<line x1="{last[0]:.1f}" y1="{last[1]:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="#176b9e" stroke-width="2"/>')
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" fill="#176b9e"/>')
            last = (x, y)
        for h in (0, 6, 12, 18, 23):
            svg.append(f'<text x="{65+h*700/23:.1f}" y="{top+101}" text-anchor="middle" font-family="sans-serif" font-size="11">{h}</text>')
    svg.append('</svg>')
    (args.out / 'daily_profiles.svg').write_text('\n'.join(svg), encoding='utf-8')
    print(f'Wrote descriptive EDA to {args.out}')


if __name__ == '__main__':
    main()
