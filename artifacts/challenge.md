# Challenge Extension: Forecast Residuals and NAB Scoring

The forecast detector uses 30-minute means and additive Holt-Winters seasonality with 48 periods. Forecasts are rolling one-step-ahead forecasts. Its anomaly score is the absolute residual divided by rolling 24-hour residual standard deviation.

The simplified NAB score awards +1 for each anomaly window with at least one alarm and -0.11 for each false-alarm episode outside anomaly windows.

Forecast and LightGBM thresholds were selected using only the primary series' inner validation period. The autoencoder threshold is the Task 5 training-normal 0.995 quantile. These thresholds were then held fixed for both test evaluations.

| Series | Detector | NAB score | Windows detected | False-alarm episodes |
|---|---|---:|---:|---:|
| machine_temp | forecast | -0.100 | 1 | 10 |
| machine_temp | autoencoder | 0.560 | 1 | 4 |
| machine_temp | lightgbm | -0.220 | 0 | 2 |
| ec2_latency | forecast | 2.000 | 2 | 0 |
| ec2_latency | autoencoder | 1.780 | 2 | 2 |
| ec2_latency | lightgbm | 0.890 | 1 | 1 |

## Transfer discussion

The LightGBM classifier and autoencoder were transferred using their saved primary-series weights; neither was retrained using labels from the EC2 series. The autoencoder uses per-series pre-test normalization, but retains its learned weights and original threshold. LightGBM uses the original feature schema and the primary validation threshold. The forecast detector is refitted on each series' pre-test history, without using test labels.

This is a transfer test, not a claim that a detector will generalize equally well across different metric distributions. Differences in NAB scores indicate how sensitive each approach is to changes in the underlying signal. The forecast method adapts its seasonal baseline to each series, while the learned detectors retain patterns learned from the machine-temperature series.

## Threshold provenance

- Forecast threshold: 3.43891916 (primary inner validation)
- LightGBM threshold: 0.27984509 (primary inner validation)
- Autoencoder threshold: 0.17778190 (Task 5 training-normal quantile)
- Secondary validation boundary: 2014-03-15 13:16:00
- Secondary test boundary: 2014-03-18 08:31:00
