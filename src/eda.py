import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from common import ART, TRAIN_END, load_series, split_masks

df, windows = load_series()

print(f"Rows: {len(df)}  Range: {df.index.min()} -> {df.index.max()}")
print(f"Median sampling interval: {df.index.to_series().diff().median()}")
print("Anomaly windows:")
for s, e in windows:
    print(f"  {s[:16]} -> {e[:16]}")
print(f"Labelled points: {df.label.sum()} ({df.label.mean():.1%})")

m = split_masks(df.index)
for k, mask in m.items():
    sub = df[mask]
    print(f"{k:12s} rows={len(sub):6d}  positives={int(sub.label.sum()):5d}  rate={sub.label.mean():.3f}")

print("\nValue summary:\n", df.value.describe().round(2).to_string())

stl = STL(df.value, period=288, robust=True).fit()
resid = stl.resid
print(f"\nSTL residual std: {resid.std():.2f}")
print(f"Mean |residual| inside windows : {resid[df.label == 1].abs().mean():.2f}")
print(f"Mean |residual| outside windows: {resid[df.label == 0].abs().mean():.2f}")

adf_stat, pval, *_ = adfuller(df.value.values[::6], autolag="AIC")
print(f"ADF statistic={adf_stat:.3f}  p-value={pval:.4f}")

fig, ax = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
for a, series, title in zip(
    ax, [df.value, stl.trend, stl.seasonal, resid],
    ["value", "trend", "seasonal (daily)", "residual"]
):
    a.plot(series.index, series.values, lw=0.6)
    a.set_title(title)
    for s, e in windows:
        a.axvspan(s, e, color="red", alpha=0.15)

ax[0].axvline(TRAIN_END, color="k", ls="--")
plt.tight_layout()
plt.savefig(ART / "eda_stl.png", dpi=90)

json.dump({
    "rows": len(df),
    "positives": int(df.label.sum()),
    "resid_in": float(resid[df.label == 1].abs().mean()),
    "resid_out": float(resid[df.label == 0].abs().mean())
}, open(ART / "eda_summary.json", "w"), indent=2)

print("Saved artifacts/eda_stl.png and artifacts/eda_summary.json")
