"""Shared helpers for the AIOps advanced ML lab."""
import json
import os
import pathlib
import pandas as pd

BASE = pathlib.Path(os.environ.get("LAB_HOME", pathlib.Path.home() / "aiops-lab"))
NAB = BASE / "data" / "NAB"
SERIES = "realKnownCause/machine_temperature_system_failure.csv"
ART = BASE / "artifacts"
ART.mkdir(exist_ok=True)

EXPERIMENT = "aiops-machine-temp"
MODEL_NAME = "machine-temp-anomaly"

INNER_END = pd.Timestamp("2014-01-20")
TRAIN_END = pd.Timestamp("2014-02-01")

def load_series():
    """Return (df, windows), with value and binary label columns."""
    df = pd.read_csv(NAB / "data" / SERIES, parse_dates=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    with open(NAB / "labels" / "combined_windows.json") as fh:
        windows = json.load(fh)[SERIES]
    df["label"] = 0
    for start, end in windows:
        df.loc[pd.Timestamp(start):pd.Timestamp(end), "label"] = 1
    return df, windows

def split_masks(index):
    """Boolean masks for chronological train and validation partitions."""
    return {
        "inner_train": index < INNER_END,
        "inner_valid": (index >= INNER_END) & (index < TRAIN_END),
        "train": index < TRAIN_END,
        "test": index >= TRAIN_END,
    }
