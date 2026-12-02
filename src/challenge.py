import json
import warnings
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from torch import nn

from common import ART, EXPERIMENT, INNER_END, TRAIN_END, NAB, MODEL_NAME
from features import make_features

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.set_num_threads(2)

PRIMARY = "realKnownCause/machine_temperature_system_failure.csv"
SECONDARY = "realKnownCause/ec2_request_latency_system_failure.csv"
WIN = 36


# Same architecture as Task 5. Load the saved weights; do not retrain.
class AE(nn.Module):
    def __init__(self, n=WIN):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 4))
        self.dec = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, n))

    def forward(self, x):
        return self.dec(self.enc(x))


ae_model = AE()
ae_model.load_state_dict(
    torch.load(ART / "autoencoder.pt", map_location="cpu", weights_only=True)
)
ae_model.eval()

ae_metrics = json.load(open(ART / "metrics_unsupervised.json"))["autoencoder"]
AE_THRESHOLD = float(ae_metrics["threshold"])

lgb_model = joblib.load(ART / "lgbm_tuned.joblib")

with open(NAB / "labels" / "combined_windows.json") as f:
    ALL_WINDOWS = json.load(f)


def load_nab(series):
    df = pd.read_csv(NAB / "data" / series, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    df["label"] = 0
    windows = ALL_WINDOWS[series]
    for start, end in windows:
        df.loc[pd.Timestamp(start):pd.Timestamp(end), "label"] = 1
    return df, windows


def inside_window(times, windows):
    result = np.zeros(len(times), dtype=bool)
    for start, end in windows:
        result |= (times >= pd.Timestamp(start)) & (times <= pd.Timestamp(end))
    return result


def nab_score(times, alarms, windows):
    times = pd.DatetimeIndex(times)
    alarms = np.asarray(alarms, dtype=bool)
    in_window = inside_window(times, windows)

    hits = 0
    for start, end in windows:
        mask = (times >= pd.Timestamp(start)) & (times <= pd.Timestamp(end))
        if np.any(alarms & mask):
            hits += 1

    false_alarms = alarms & ~in_window
    episodes = int(
        false_alarms[0]
        + np.sum(false_alarms[1:] & ~false_alarms[:-1])
    )
    return float(hits - 0.11 * episodes), hits, episodes


def choose_threshold(scores, times, windows):
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    scores = scores[valid]
    times = pd.DatetimeIndex(times)[valid]

    candidates = np.unique(np.quantile(scores, np.linspace(0.50, 0.999, 100)))
    best = None
    for threshold in candidates:
        result = nab_score(times, scores > threshold, windows)
        candidate = (result[0], -threshold, threshold, result)
        if best is None or candidate[:2] > best[:2]:
            best = candidate

    return float(best[2]), best[3]


def forecast_scores(train, target):
    train = train.astype(float).dropna()
    target = target.astype(float).dropna()

    if len(train) < 120 or len(target) == 0:
        raise ValueError(
            f"Insufficient forecast data: train={len(train)}, target={len(target)}"
        )

    history = train.copy()
    forecasts = []

    for day, group in target.groupby(target.index.normalize()):
        fitted = ExponentialSmoothing(
            history,
            trend=None,
            seasonal="add",
            seasonal_periods=48,
            initialization_method="estimated",
        ).fit(optimized=True)

        alpha = float(fitted.params["smoothing_level"])
        gamma = float(fitted.params["smoothing_seasonal"])
        level = float(fitted.level[-1])
        season = list(np.asarray(fitted.season[-48:], dtype=float))

        # One-step prediction, followed by state update using the actual value.
        for actual in group.to_numpy(dtype=float):
            seasonal_value = season[0]
            forecasts.append(level + seasonal_value)

            old_level = level
            level = alpha * (actual - seasonal_value) + (1.0 - alpha) * old_level
            updated_season = (
                gamma * (actual - level)
                + (1.0 - gamma) * seasonal_value
            )
            season = season[1:] + [updated_season]

        history = pd.concat([history, group])

    residuals = target - np.asarray(forecasts)
    rolling_std = residuals.rolling(48, min_periods=12).std()
    rolling_std = rolling_std.bfill().ffill().fillna(residuals.std())
    return residuals.abs() / (rolling_std + 1e-8)


def autoencoder_scores(df, normalization_end, use_labels_for_normal=False):
    values = df["value"].to_numpy(dtype=float)
    index = df.index

    train_mask = index < normalization_end
    if use_labels_for_normal:
        train_mask &= df["label"].to_numpy() == 0

    train_values = values[train_mask]
    if len(train_values) < WIN:
        raise ValueError("Not enough training observations for autoencoder normalization")

    mu = float(np.mean(train_values))
    sd = float(np.std(train_values))
    if sd == 0:
        raise ValueError("Zero standard deviation in autoencoder normalization")

    z = ((values - mu) / sd).astype(np.float32)
    windows = sliding_window_view(z, WIN).copy()
    scores = []

    with torch.no_grad():
        for start in range(0, len(windows), 512):
            batch = torch.from_numpy(windows[start:start + 512])
            reconstructed = ae_model(batch)
            error = ((reconstructed - batch) ** 2).mean(dim=1)
            scores.extend(error.numpy().tolist())

    return pd.Series(scores, index=index[WIN - 1:])


def get_lightgbm_scores(df):
    X, y = make_features(df)
    probabilities = lgb_model.predict_proba(X)[:, 1]
    return pd.Series(probabilities, index=X.index), y


def score_test(series, df, windows, test_start, forecast_threshold,
               lightgbm_threshold, ae_threshold, normalization_end,
               use_labels_for_normal):
    # Forecast detector: 30-minute mean series, trained only before test.
    values_30m = df["value"].resample("30min").mean().dropna()
    forecast_train = values_30m[values_30m.index < test_start]
    forecast_test = values_30m[values_30m.index >= test_start]
    f_scores = forecast_scores(forecast_train, forecast_test)

    test_windows = windows
    f_result = nab_score(
        f_scores.index, f_scores.to_numpy() > forecast_threshold, test_windows
    )

    # Saved Task 5 autoencoder weights; no label-based retraining.
    ae_scores = autoencoder_scores(
        df, normalization_end, use_labels_for_normal=use_labels_for_normal
    )
    ae_scores = ae_scores[ae_scores.index >= test_start]
    ae_result = nab_score(
        ae_scores.index, ae_scores.to_numpy() > ae_threshold, test_windows
    )

    # Saved tuned LightGBM model and primary-validation threshold.
    l_scores, _ = get_lightgbm_scores(df)
    l_scores = l_scores[l_scores.index >= test_start]
    l_result = nab_score(
        l_scores.index, l_scores.to_numpy() > lightgbm_threshold, test_windows
    )

    return {
        "forecast": (f_result, f_scores),
        "autoencoder": (ae_result, ae_scores),
        "lightgbm": (l_result, l_scores),
    }


# ---------------- Primary series: validation and test ----------------
primary, primary_windows = load_nab(PRIMARY)

primary_30m = primary["value"].resample("30min").mean().dropna()
val_forecast_train = primary_30m[primary_30m.index < INNER_END]
val_forecast_target = primary_30m[
    (primary_30m.index >= INNER_END) & (primary_30m.index < TRAIN_END)
]
val_forecast_scores = forecast_scores(val_forecast_train, val_forecast_target)
forecast_val_windows = [
    (s, e) for s, e in primary_windows
    if pd.Timestamp(e) >= INNER_END and pd.Timestamp(s) < TRAIN_END
]
forecast_threshold, forecast_val_result = choose_threshold(
    val_forecast_scores.values, val_forecast_scores.index, forecast_val_windows
)

primary_features, primary_y = get_lightgbm_scores(primary)
val_mask = (
    (primary_features.index >= INNER_END)
    & (primary_features.index < TRAIN_END)
)
lightgbm_val_windows = [
    (s, e) for s, e in primary_windows
    if pd.Timestamp(e) >= INNER_END and pd.Timestamp(s) < TRAIN_END
]
lightgbm_threshold, lightgbm_val_result = choose_threshold(
    primary_features[val_mask].values,
    primary_features[val_mask].index,
    lightgbm_val_windows,
)

print("===== PRIMARY VALIDATION THRESHOLDS =====")
print(f"Forecast threshold: {forecast_threshold:.6f}")
print(f"LightGBM threshold: {lightgbm_threshold:.6f}")
print(f"AE threshold (Task 5 training quantile): {AE_THRESHOLD:.6f}")

primary_results = score_test(
    PRIMARY, primary, primary_windows, TRAIN_END,
    forecast_threshold, lightgbm_threshold, AE_THRESHOLD,
    TRAIN_END, True
)

# ---------------- Secondary series: transfer without label retraining ----------------
secondary, secondary_windows = load_nab(SECONDARY)

# Use chronological 60/20/20 boundaries for this independent series.
n = len(secondary)
secondary_val_start = secondary.index[int(n * 0.60)]
secondary_test_start = secondary.index[int(n * 0.80)]

secondary_results = score_test(
    SECONDARY, secondary, secondary_windows, secondary_test_start,
    forecast_threshold, lightgbm_threshold, AE_THRESHOLD,
    secondary_test_start, False
)

# ---------------- One MLflow run with six required metrics ----------------
metrics = {}
report = [
    "# Challenge Extension: Forecast Residuals and NAB Scoring",
    "",
    "The forecast detector uses 30-minute means and additive Holt-Winters seasonality "
    "with 48 periods. Forecasts are rolling one-step-ahead forecasts. Its anomaly score "
    "is the absolute residual divided by rolling 24-hour residual standard deviation.",
    "",
    "The simplified NAB score awards +1 for each anomaly window with at least one alarm "
    "and -0.11 for each false-alarm episode outside anomaly windows.",
    "",
    "Forecast and LightGBM thresholds were selected using only the primary series' "
    "inner validation period. The autoencoder threshold is the Task 5 training-normal "
    "0.995 quantile. These thresholds were then held fixed for both test evaluations.",
    "",
    "| Series | Detector | NAB score | Windows detected | False-alarm episodes |",
    "|---|---|---:|---:|---:|",
]

for series, results in [
    ("machine_temp", primary_results),
    ("ec2_latency", secondary_results),
]:
    for detector, (result, scores) in results.items():
        score, hits, false_episodes = result
        key = f"nab_{detector}_{series}"
        metrics[key] = float(score)
        report.append(
            f"| {series} | {detector} | {score:.3f} | {hits} | {false_episodes} |"
        )
        print(
            f"{key}: score={score:.3f}, "
            f"windows={hits}, false_alarm_episodes={false_episodes}"
        )

report.extend([
    "",
    "## Transfer discussion",
    "",
    "The LightGBM classifier and autoencoder were transferred using their saved "
    "primary-series weights; neither was retrained using labels from the EC2 series. "
    "The autoencoder uses per-series pre-test normalization, but retains its learned "
    "weights and original threshold. LightGBM uses the original feature schema and "
    "the primary validation threshold. The forecast detector is refitted on each "
    "series' pre-test history, without using test labels.",
    "",
    "This is a transfer test, not a claim that a detector will generalize equally well "
    "across different metric distributions. Differences in NAB scores indicate how "
    "sensitive each approach is to changes in the underlying signal. The forecast "
    "method adapts its seasonal baseline to each series, while the learned detectors "
    "retain patterns learned from the machine-temperature series.",
    "",
    "## Threshold provenance",
    "",
    f"- Forecast threshold: {forecast_threshold:.8f} (primary inner validation)",
    f"- LightGBM threshold: {lightgbm_threshold:.8f} (primary inner validation)",
    f"- Autoencoder threshold: {AE_THRESHOLD:.8f} (Task 5 training-normal quantile)",
    f"- Secondary validation boundary: {secondary_val_start}",
    f"- Secondary test boundary: {secondary_test_start}",
])

report_path = ART / "challenge.md"
report_path.write_text("\n".join(report) + "\n")

mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name="challenge-nab-score"):
    mlflow.log_params({
        "forecast_seasonal_periods": 48,
        "forecast_resample": "30min",
        "forecast_threshold": forecast_threshold,
        "lightgbm_threshold": lightgbm_threshold,
        "autoencoder_threshold": AE_THRESHOLD,
        "secondary_test_fraction": 0.20,
    })
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(report_path))

print("\nPASS: one MLflow run logged six NAB metrics")
print("PASS: artifacts/challenge.md created")
print("Logged metrics:", json.dumps(metrics, indent=2))
