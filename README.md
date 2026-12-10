# Cloud Server Metrics: Anomaly Detection and Forecasting

Can simple models flag abnormal behaviour in cloud server metrics without raising too many false alarms, and can they forecast next-day load better than naive baselines?

## Data
- [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB), `data/realAWSCloudwatch`: 8 AWS EC2 CPU utilization series, 5-minute readings, 14 days each (32,256 readings).
- Anomaly windows from NAB's `labels/combined_windows.json`: 12 labelled windows across 7 servers; 1 server has none.

## Methods
**Anomaly detection** (per server)
1. Rolling z-score: flag a reading more than 3 standard deviations from the trailing 1-day mean.
2. Rolling z-score + persistence: keep a flag only when 3 or more readings in a row are flagged.
3. Isolation Forest (scikit-learn, 200 trees, 1% contamination) on value, 5-minute change, 1-hour spread and distance from 1-day mean.

Scored against labelled windows: window recall (windows with at least one flag), precision (flags inside a window), false flags per server-day.

**Forecasting** (per server, hourly means): hold out the last 24 hours; compare last-value naive, seasonal naive (same hour yesterday) and additive Holt-Winters (24-hour season, statsmodels) by mean absolute error.

## Results
| Method | Windows caught | Precision | False flags / day |
|---|---|---|---|
| Rolling z-score | 11 of 12 | 0.30 | 3.32 |
| Rolling z-score + persistence | 5 of 12 | 0.38 | 1.54 |
| Isolation Forest | 11 of 12 | 0.30 | 2.04 |

- Isolation Forest cut false flags per day by 38.4% compared with the rolling z-score while catching the same 11 of 12 windows.
- The gain comes from noisy servers (for example `fe7f93`: 147 to 31 false flags). On quiet servers the fixed 1% contamination adds false flags, so the threshold should be tuned per server.
- Persistence filtering removed false flags but missed more than half of the windows.

![Example server](anomaly_example.png)

Example server `fe7f93`: grey bands are labelled anomaly windows; ticks show each method's flags.

| Forecast (24 h ahead) | Mean MAE across 8 servers (CPU %) |
|---|---|
| Last-value naive | 2.58 |
| Seasonal naive | 6.12 |
| Holt-Winters | 3.25 |

- Holt-Winters beat seasonal naive on average but did not beat the last-value naive forecast; it won on 4 of 8 servers. With 14 days of history and sudden level shifts, a simple baseline was hard to beat.

## Limitations
- NAB windows are wide, so precision counts any flag inside a window as true.
- 8 servers and 14 days each; no capacity-growth trend long enough to estimate time to saturation.
- One 24-hour holdout per server; no rolling backtest.

## Run

With Docker (same library versions as the results above):
```bash
docker build -t cloud-metrics-demo .
docker run --rm cloud-metrics-demo
```

Without Docker:
```bash
git clone --depth 1 https://github.com/numenta/NAB.git
pip install -r requirements.txt
python cloud_metrics_demo.py --nab NAB
```
