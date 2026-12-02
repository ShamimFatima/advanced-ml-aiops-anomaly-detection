import json
import time
import lightgbm as lgb
import mlflow
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from common import ART, EXPERIMENT, load_series, split_masks
from features import make_features

X, y = make_features(load_series()[0])
m = split_masks(X.index)
Xtr, ytr = X[m["train"]], y[m["train"]]
Xte, yte = X[m["test"]], y[m["test"]]
spw = float((ytr == 0).sum() / (ytr == 1).sum())

print(f"Train={len(Xtr)} Test={len(Xte)} Test positive rate={yte.mean():.3f}")

models = {
    "xgboost": XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        scale_pos_weight=spw, eval_metric="aucpr",
        n_jobs=2, random_state=42
    ),
    "lightgbm": lgb.LGBMClassifier(
        n_estimators=300, num_leaves=31, learning_rate=0.05,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        scale_pos_weight=spw, n_jobs=2,
        random_state=42, verbose=-1
    )
}

mlflow.set_experiment(EXPERIMENT)
results = {}

for name, model in models.items():
    with mlflow.start_run(run_name=f"baseline-{name}"):
        start = time.time()
        model.fit(Xtr, ytr)
        elapsed = time.time() - start
        p = model.predict_proba(Xte)[:, 1]

        metrics = {
            "roc_auc": roc_auc_score(yte, p),
            "pr_auc": average_precision_score(yte, p),
            "f1_at_0.5": f1_score(yte, (p >= 0.5).astype(int)),
            "fit_seconds": elapsed
        }
        mlflow.log_params({
            "model": name,
            "n_estimators": 300,
            "scale_pos_weight": spw
        })
        mlflow.log_metrics({
            k.replace("@", "_"): float(v)
            for k, v in metrics.items()
        })
        results[name] = metrics
        print(
            f"{name}: ROC-AUC={metrics['roc_auc']:.3f} "
            f"PR-AUC={metrics['pr_auc']:.3f} "
            f"F1={metrics['f1_at_0.5']:.3f} "
            f"time={elapsed:.1f}s"
        )

results["test_positive_rate"] = float(yte.mean())
with open(ART / "metrics_baseline.json", "w") as f:
    json.dump(results, f, indent=2)

print("Saved artifacts/metrics_baseline.json")
