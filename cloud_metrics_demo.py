"""Cloud server metric anomaly detection and forecasting demo.

Data: Numenta Anomaly Benchmark (NAB), realAWSCloudwatch EC2 CPU series.
  git clone --depth 1 https://github.com/numenta/NAB.git
Run:  python cloud_metrics_demo.py --nab path/to/NAB
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def load(nab):
    lab = json.load(open(os.path.join(nab, "labels/combined_windows.json")))
    out = {}
    for f in sorted(glob.glob(os.path.join(nab, "data/realAWSCloudwatch/ec2_cpu_utilization_*.csv"))):
        name = os.path.basename(f)
        d = pd.read_csv(f, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        d["label"] = 0
        for a, b in lab["realAWSCloudwatch/" + name]:
            d.loc[(d.timestamp >= pd.Timestamp(a)) & (d.timestamp <= pd.Timestamp(b)), "label"] = 1
        out[name[:-4]] = d
    return out


def persist(flag, k=3):
    s = pd.Series(flag.astype(int))
    run = s.groupby((s != s.shift()).cumsum()).transform("size")
    return flag & (run.values >= k)


def detect(d):
    v = d.value
    mu = v.rolling(288, min_periods=72).mean().shift(1)   # trailing 1 day of 5-min readings
    sd = v.rolling(288, min_periods=72).std().shift(1)
    z = ((v - mu) / sd.replace(0, np.nan)).fillna(0)
    f_z = (z.abs() > 3).values
    f_zp = persist(f_z, 3)                                 # flag only if 3+ readings in a row
    X = np.c_[v, v.diff().fillna(0), v.rolling(12, min_periods=1).std().fillna(0),
              v - v.rolling(288, min_periods=1).mean()]
    f_if = IsolationForest(n_estimators=200, contamination=0.01, random_state=0).fit(X).predict(X) == -1
    return {"rolling_z": f_z, "rolling_z_persist": f_zp, "isolation_forest": f_if}


def window_ids(d):
    g = (d.label.diff().fillna(d.label) == 1).cumsum()
    return np.where(d.label == 1, g, 0)


def main(nab):
    series = load(nab)
    rows, frows = [], []
    for sid, d in series.items():
        wid = window_ids(d); y = d.label.values == 1
        for m, f in detect(d).items():
            rows.append(dict(series=sid, method=m, flags=int(f.sum()), true_flags=int((f & y).sum()),
                             false_flags=int((f & ~y).sum()), windows=len(set(wid) - {0}),
                             windows_hit=len(set(wid[f]) - {0}), days=len(d) / 288))
        h = d.set_index("timestamp").value.resample("1h").mean().interpolate()
        train, test = h.iloc[:-24], h.iloc[-24:]
        hw = ExponentialSmoothing(train, trend=None, seasonal="add", seasonal_periods=24).fit().forecast(24).values
        mae = lambda p: float(np.mean(np.abs(test.values - p)))
        frows.append(dict(series=sid, naive=mae(np.repeat(train.iloc[-1], 24)),
                          seasonal_naive=mae(train.iloc[-24:].values), holt_winters=mae(hw)))
    R = pd.DataFrame(rows)
    S = R.groupby("method")[["flags", "true_flags", "false_flags", "windows", "windows_hit", "days"]].sum()
    S["precision"] = S["true_flags"] / S["flags"]
    S["window_recall"] = S["windows_hit"] / S["windows"]
    S["false_flags_per_day"] = S["false_flags"] / S["days"]
    F = pd.DataFrame(frows)
    print(S.round(3).to_string()); print(F.round(3).to_string())
    print("mean MAE:", F[["naive", "seasonal_naive", "holt_winters"]].mean().round(3).to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--nab", default="NAB"); main(p.parse_args().nab)
