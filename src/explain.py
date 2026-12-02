import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap

from common import ART, EXPERIMENT, load_series, split_masks
from features import make_features

model = joblib.load(ART / "lgbm_tuned.joblib")
X, y = make_features(load_series()[0])

test_mask = split_masks(X.index)["test"]
Xte = X.iloc[test_mask]
yte = y.iloc[test_mask]

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(Xte)
print("SHAP matrix shape:", sv.shape)

base = explainer.expected_value
margin = model.predict(Xte, raw_score=True)
err = np.abs(base + sv.sum(1) - margin).max()
print(f"Max additivity error: {err:.2e}")

imp = pd.Series(
    np.abs(sv).mean(0), index=Xte.columns
).sort_values(ascending=False)

print("\nGlobal importance (mean |SHAP|):")
print(imp.round(4).to_string())
imp.to_csv(ART / "shap_importance.csv", header=["mean_abs_shap"])

shap.summary_plot(sv, Xte, show=False, max_display=12)
plt.tight_layout()
plt.savefig(ART / "shap_summary.png", dpi=90)
plt.close()

top = imp.index[0]
shap.dependence_plot(top, sv, Xte, show=False)
plt.tight_layout()
plt.savefig(ART / "shap_dependence_top.png", dpi=90)
plt.close()

proba = model.predict_proba(Xte)[:, 1]
i = int(np.argmax(proba))
row = pd.DataFrame({
    "value": Xte.iloc[i],
    "shap": sv[i]
}).sort_values("shap", key=np.abs, ascending=False)

print(f"\nTop alarm at {Xte.index[i]} p={proba[i]:.3f} true label={int(yte.iloc[i])}")
print(row.head(5).round(3).to_string())

mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name="shap-explanations"):
    for f in (
        "shap_importance.csv",
        "shap_summary.png",
        "shap_dependence_top.png"
    ):
        mlflow.log_artifact(str(ART / f))

json.dump({
    "top_feature": top,
    "additivity_error": float(err),
    "top_alarm_time": str(Xte.index[i])
}, open(ART / "shap_summary.json", "w"), indent=2)

print("Saved SHAP artifacts")
