"""Cloud server metric anomaly detection and forecasting demo.

Question
    Can simple models flag abnormal behaviour in cloud server CPU metrics
    without raising too many false alarms, and can they forecast the next
    24 hours better than naive baselines?

Data
    Numenta Anomaly Benchmark (NAB), realAWSCloudwatch folder:
    8 AWS EC2 CPU utilization series, one reading every 5 minutes, 14 days each.
    NAB also labels the time windows in which a real anomaly happened.
        git clone --depth 1 https://github.com/numenta/NAB.git

Run
    python cloud_metrics_demo.py --nab path/to/NAB
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.holtwinters import ExponentialSmoothing

READINGS_PER_DAY = 288   # 24 hours x 12 readings per hour (one every 5 minutes)


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load(nab):
    """Read every EC2 CPU series and mark each reading inside a labelled anomaly window.

    Returns a dict: series name -> DataFrame with columns timestamp, value, label
    (label = 1 when the reading falls inside one of NAB's anomaly windows).
    """
    lab = json.load(open(os.path.join(nab, "labels/combined_windows.json")))
    out = {}
    for f in sorted(glob.glob(os.path.join(nab, "data/realAWSCloudwatch/ec2_cpu_utilization_*.csv"))):
        name = os.path.basename(f)
        d = pd.read_csv(f, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        d["label"] = 0
        # Each window is a [start, end] pair of timestamps.
        for a, b in lab["realAWSCloudwatch/" + name]:
            d.loc[(d.timestamp >= pd.Timestamp(a)) & (d.timestamp <= pd.Timestamp(b)), "label"] = 1
        out[name[:-4]] = d
    return out


# ---------------------------------------------------------------------------
# 2. Anomaly detection: three ways to raise an alarm
# ---------------------------------------------------------------------------
def persist(flag, k=3):
    """Keep a flag only if it is part of a run of k or more flags in a row.

    Idea: a single spike is often noise; a problem that lasts 15 minutes
    (3 readings) is more likely to be real.
    """
    s = pd.Series(flag.astype(int))
    run = s.groupby((s != s.shift()).cumsum()).transform("size")   # length of each run
    return flag & (run.values >= k)


def detect(d):
    """Return one True/False flag per reading for each of the three methods."""
    v = d.value

    # Method 1: rolling z-score.
    # Compare each reading with the mean and spread of the previous day.
    # shift(1) makes sure a reading is never compared with itself.
    mu = v.rolling(READINGS_PER_DAY, min_periods=72).mean().shift(1)
    sd = v.rolling(READINGS_PER_DAY, min_periods=72).std().shift(1)
    z = ((v - mu) / sd.replace(0, np.nan)).fillna(0)
    f_z = (z.abs() > 3).values            # more than 3 standard deviations away -> alarm

    # Method 2: rolling z-score + persistence (fewer alarms, but may miss short events).
    f_zp = persist(f_z, 3)

    # Method 3: Isolation Forest (unsupervised machine learning).
    # Each reading is described by 4 features; points that are easy to isolate
    # from the rest are treated as anomalies.
    X = np.c_[
        v,                                                    # the CPU value itself
        v.diff().fillna(0),                                   # change from the previous reading
        v.rolling(12, min_periods=1).std().fillna(0),         # how much it moved in the last hour
        v - v.rolling(READINGS_PER_DAY, min_periods=1).mean() # distance from the 1-day average
    ]
    # contamination=0.01: the model flags about 1% of readings on every server.
    # This is fixed for simplicity; tuning it per server would be the next step.
    f_if = IsolationForest(n_estimators=200, contamination=0.01, random_state=0).fit(X).predict(X) == -1

    return {"rolling_z": f_z, "rolling_z_persist": f_zp, "isolation_forest": f_if}


def window_ids(d):
    """Give each labelled anomaly window its own number (0 = outside any window).

    Used to count how many windows received at least one alarm.
    """
    g = (d.label.diff().fillna(d.label) == 1).cumsum()
    return np.where(d.label == 1, g, 0)


# ---------------------------------------------------------------------------
# 3. Run both experiments and print the results
# ---------------------------------------------------------------------------
def main(nab):
    series = load(nab)
    rows, frows = [], []

    for sid, d in series.items():
        # --- Anomaly detection: score each method against the labels ---
        wid = window_ids(d)
        y = d.label.values == 1
        for m, f in detect(d).items():
            rows.append(dict(
                series=sid, method=m,
                flags=int(f.sum()),                       # all alarms
                true_flags=int((f & y).sum()),            # alarms inside a labelled window
                false_flags=int((f & ~y).sum()),          # alarms outside any window
                windows=len(set(wid) - {0}),              # labelled windows on this server
                windows_hit=len(set(wid[f]) - {0}),       # windows with at least one alarm
                days=len(d) / READINGS_PER_DAY))

        # --- Forecasting: predict the last 24 hours from everything before ---
        h = d.set_index("timestamp").value.resample("1h").mean().interpolate()   # hourly averages
        train, test = h.iloc[:-24], h.iloc[-24:]
        # Holt-Winters with a 24-hour daily pattern.
        hw = ExponentialSmoothing(train, trend=None, seasonal="add", seasonal_periods=24).fit().forecast(24).values
        mae = lambda p: float(np.mean(np.abs(test.values - p)))                  # mean absolute error
        frows.append(dict(
            series=sid,
            naive=mae(np.repeat(train.iloc[-1], 24)),     # "the last value stays the same"
            seasonal_naive=mae(train.iloc[-24:].values),  # "same as the same hour yesterday"
            holt_winters=mae(hw)))

    # Pool all 8 servers into one summary per method.
    R = pd.DataFrame(rows)
    S = R.groupby("method")[["flags", "true_flags", "false_flags", "windows", "windows_hit", "days"]].sum()
    S["precision"] = S["true_flags"] / S["flags"]                  # share of alarms that were real
    S["window_recall"] = S["windows_hit"] / S["windows"]           # share of anomaly windows caught
    S["false_flags_per_day"] = S["false_flags"] / S["days"]        # wrong alarms per server per day
    F = pd.DataFrame(frows)

    print(S.round(3).to_string())
    print(F.round(3).to_string())
    print("mean MAE:", F[["naive", "seasonal_naive", "holt_winters"]].mean().round(3).to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nab", default="NAB", help="path to a local clone of the NAB repository")
    main(p.parse_args().nab)
