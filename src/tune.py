import json
import joblib
import lightgbm as lgb
import mlflow
import optuna
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import average_precision_score, roc_auc_score

from common import ART, EXPERIMENT, MODEL_NAME, load_series, split_masks
from features import make_features

N_TRIALS = 30

X, y = make_features(load_series()[0])
m = split_masks(X.index)

Xi, yi = X[m["inner_train"]], y[m["inner_train"]]
Xv, yv = X[m["inner_valid"]], y[m["inner_valid"]]
Xtr, ytr = X[m["train"]], y[m["train"]]
Xte, yte = X[m["test"]], y[m["test"]]

def build(params, ytrain):
    spw = float((ytrain == 0).sum() / (ytrain == 1).sum())
    return lgb.LGBMClassifier(
        **params, subsample_freq=1, scale_pos_weight=spw,
        n_jobs=2, random_state=42, verbose=-1
    )

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 64),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }

    with mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True):
        model = build(params, yi).fit(Xi, yi)
        ap = average_precision_score(yv, model.predict_proba(Xv)[:, 1])
        mlflow.log_params(params)
        mlflow.log_metric("val_pr_auc", ap)

    return ap

mlflow.set_experiment(EXPERIMENT)
optuna.logging.set_verbosity(optuna.logging.WARNING)

with mlflow.start_run(run_name="optuna-lightgbm") as parent:
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="lgbm-machine-temp"
    )
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    print(f"Best validation PR-AUC: {study.best_value:.3f}")
    print("Best params:", json.dumps(study.best_params, indent=2))

    final = build(study.best_params, ytr).fit(Xtr, ytr)
    p = final.predict_proba(Xte)[:, 1]

    test = {
        "test_roc_auc": roc_auc_score(yte, p),
        "test_pr_auc": average_precision_score(yte, p)
    }
    print(f"Test ROC-AUC={test['test_roc_auc']:.3f}")
    print(f"Test PR-AUC={test['test_pr_auc']:.3f}")

    mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
    mlflow.log_metrics({"best_val_pr_auc": study.best_value, **test})

    trials = study.trials_dataframe()[["number", "value"]]
    trials.sort_values("value", ascending=False).to_csv(
        ART / "optuna_trials.csv", index=False
    )
    mlflow.log_artifact(str(ART / "optuna_trials.csv"))

    signature = infer_signature(Xte, final.predict(Xte))
    mlflow.lightgbm.log_model(
        final,
        artifact_path="model",
        signature=signature,
        input_example=Xte.head(3),
        registered_model_name=MODEL_NAME
    )

client = MlflowClient()
version = max(
    int(v.version)
    for v in client.search_model_versions(f"name='{MODEL_NAME}'")
)
client.set_registered_model_alias(MODEL_NAME, "champion", str(version))

joblib.dump(final, ART / "lgbm_tuned.joblib")
json.dump(
    {
        **test,
        "best_val_pr_auc": study.best_value,
        "best_params": study.best_params,
        "model_version": version,
        "n_trials": N_TRIALS
    },
    open(ART / "metrics_tuned.json", "w"),
    indent=2
)

print(f"Registered {MODEL_NAME} version {version} with alias champion")
