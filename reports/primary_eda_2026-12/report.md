# Primary data EDA

Descriptive analysis of the collected station data. Beijing data and forecasting models are untouched.

Input SHA-256: `de930d63fbe24893d6ca48c05decf2bfb66fbfe752ef2966e7c3a663d1b81276`

Station labels S1–S6 follow ascending location ID. Times are UTC except the local-hour plot (UTC+8).

| Station | Observed / grid hours | Mean | Median | IQR | Missing runs | Longest run (h) |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 726 / 744 | 23.00 | 22.35 | 16.90 | 1 | 18 |
| S2 | 742 / 744 | 13.73 | 10.00 | 16.88 | 1 | 2 |
| S3 | 139 / 744 | 4.36 | 2.40 | 6.65 | 15 | 254 |
| S4 | 744 / 744 | 17.33 | 16.70 | 19.68 | 0 | 0 |
| S5 | 740 / 744 | 15.69 | 11.55 | 20.12 | 1 | 4 |
| S6 | 744 / 744 | 29.58 | 28.40 | 18.97 | 0 | 0 |

PM2.5 summaries are in µg/m³; IQR is the 75th minus 25th percentile.

## Lagged association

Pearson correlations use pairs at exact hourly offsets. Counts are in parentheses.

| Station | Lag 1 h (pairs) | Lag 24 h (pairs) | Lag 168 h (pairs) |
|---|---:|---:|---:|
| S1 | 0.87 (724) | 0.19 (684) | 0.01 (558) |
| S2 | 0.88 (740) | 0.20 (716) | -0.03 (574) |
| S3 | 0.66 (125) | -0.01 (71) | -0.21 (37) |
| S4 | 0.85 (743) | 0.26 (720) | -0.02 (576) |
| S5 | 0.83 (738) | 0.35 (712) | -0.02 (568) |
| S6 | 0.66 (743) | 0.28 (720) | 0.09 (576) |

## Weather associations

Concurrent Pearson correlations, calculated separately per station using available pairs. Wind direction is circular and excluded from ordinary Pearson correlation.

| Station | temperature_2m | relative_humidity_2m | precipitation | wind_speed_10m | surface_pressure | cloud_cover |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 0.01 (726) | 0.06 (726) | -0.15 (726) | -0.07 (726) | -0.15 (726) | -0.00 (726) |
| S2 | 0.08 (742) | -0.03 (742) | -0.08 (742) | -0.04 (742) | -0.13 (742) | -0.07 (742) |
| S3 | 0.07 (139) | -0.02 (139) | -0.04 (139) | -0.00 (139) | -0.34 (139) | -0.15 (139) |
| S4 | -0.02 (744) | 0.08 (744) | -0.08 (744) | -0.05 (744) | -0.13 (744) | -0.02 (744) |
| S5 | -0.04 (740) | 0.09 (740) | -0.06 (740) | -0.10 (740) | -0.14 (740) | 0.02 (740) |
| S6 | -0.18 (744) | 0.22 (744) | -0.08 (744) | -0.09 (744) | 0.10 (744) | -0.03 (744) |

## Interpretation and limitations

See the local-hour profiles in `daily_profiles.svg`. Each hour averages only observed values; missingness can distort the profile.
Weather values are retrospective Open-Meteo model estimates. These associations are exploratory, not causal or evidence of forecast improvement.
Remaining gaps are missing from the available OpenAQ records; their causes are unverified. One month cannot establish annual seasonality.
No values were imputed or removed, and no model was trained. Different stations and hours are not independent.

## Procedural reference

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. https://doi.org/10.48550/arXiv.2609.00065
