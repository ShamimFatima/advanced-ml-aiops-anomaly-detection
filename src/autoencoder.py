import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from common import ART, EXPERIMENT, TRAIN_END, load_series, split_masks
from features import make_features

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)

WIN, EPOCHS, QUANTILE = 36, 25, 0.995

df, _ = load_series()
v, lab, idx = df.value.values, df.label.values, df.index

train_pts = (idx < TRAIN_END) & (lab == 0)
mu, sd = v[train_pts].mean(), v[train_pts].std()
z = (v - mu) / sd

W = sliding_window_view(z, WIN).astype(np.float32)
W_lab = sliding_window_view(lab, WIN).max(1)
end_t = idx[WIN - 1:]
end_lab = lab[WIN - 1:]

tr_mask = (end_t < TRAIN_END) & (W_lab == 0)
te_mask = end_t >= TRAIN_END
print(f"windows total={len(W)} train(normal)={tr_mask.sum()} test={te_mask.sum()}")

class AE(nn.Module):
    def __init__(self, n=WIN):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, 4))
        self.dec = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, n))

    def forward(self, x):
        return self.dec(self.enc(x))

Xtr = torch.from_numpy(W[tr_mask])
perm = torch.randperm(len(Xtr))
n_val = len(Xtr) // 10
Xval, Xfit = Xtr[perm[:n_val]], Xtr[perm[n_val:]]

model, loss_fn = AE(), nn.MSELoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1, EPOCHS + 1):
    model.train()
    for b in torch.split(Xfit[torch.randperm(len(Xfit))], 256):
        opt.zero_grad()
        loss = loss_fn(model(b), b)
        loss.backward()
        opt.step()

    if epoch % 5 == 0 or epoch == 1:
        model.eval()
        with torch.no_grad():
            print(
                f"epoch {epoch:2d} "
                f"train_mse={loss_fn(model(Xfit), Xfit):.4f} "
                f"val_mse={loss_fn(model(Xval), Xval):.4f}"
            )

model.eval()
with torch.no_grad():
    err = (
        (model(torch.from_numpy(W)) - torch.from_numpy(W)) ** 2
    ).mean(1).numpy()

thr = float(np.quantile(err[tr_mask], QUANTILE))

def event_metrics(alarm, labels, times):
    detected = bool((alarm & (labels == 1)).any())
    fa = alarm & (labels == 0)
    episodes = int(((fa[1:]) & (~fa[:-1])).sum() + fa[0])
    days = (times[-1] - times[0]).total_seconds() / 86400
    first = times[np.argmax(alarm & (labels == 1))] if detected else None
    return detected, episodes, episodes / days, first

yt, et, tt = end_lab[te_mask], err[te_mask], end_t[te_mask]
ae_alarm = et > thr
ae = {
    "roc_auc": roc_auc_score(yt, et),
    "pr_auc": average_precision_score(yt, et),
    "threshold": thr
}
ae["detected"], ae["fa_episodes"], ae["fa_per_day"], first = event_metrics(
    ae_alarm, yt, tt
)
ae["first_detection"] = str(first)

print(
    f"\nAutoencoder ROC-AUC={ae['roc_auc']:.3f} "
    f"PR-AUC={ae['pr_auc']:.3f} threshold={thr:.4f} "
    f"detected={ae['detected']} first={first} "
    f"FA episodes={ae['fa_episodes']} ({ae['fa_per_day']:.2f}/day)"
)

X, y = make_features(df)
m = split_masks(X.index)

iso = IsolationForest(
    n_estimators=300, contamination="auto",
    random_state=42, n_jobs=2
)
iso.fit(X[m["train"] & (y == 0).values])

s_tr = -iso.score_samples(X[m["train"] & (y == 0).values])
s_te = -iso.score_samples(X[m["test"]])
iso_thr = float(np.quantile(s_tr, QUANTILE))
y_te = y[m["test"]].values

isf = {
    "roc_auc": roc_auc_score(y_te, s_te),
    "pr_auc": average_precision_score(y_te, s_te),
    "threshold": iso_thr
}
isf["detected"], isf["fa_episodes"], isf["fa_per_day"], first_i = event_metrics(
    s_te > iso_thr, y_te, X.index[m["test"]]
)
isf["first_detection"] = str(first_i)

print(
    f"IsolationForest ROC-AUC={isf['roc_auc']:.3f} "
    f"PR-AUC={isf['pr_auc']:.3f} detected={isf['detected']} "
    f"first={first_i} FA episodes={isf['fa_episodes']} "
    f"({isf['fa_per_day']:.2f}/day)"
)

plt.figure(figsize=(12, 4))
plt.plot(tt, et, linewidth=0.6)
plt.axhline(thr, linestyle="--")
plt.tight_layout()
plt.savefig(ART / "ae_test_error.png", dpi=90)
plt.close()

torch.save(model.state_dict(), ART / "autoencoder.pt")

mlflow.set_experiment(EXPERIMENT)
with mlflow.start_run(run_name="autoencoder-vs-iforest"):
    mlflow.log_params({
        "window": WIN, "epochs": EPOCHS,
        "quantile": QUANTILE, "latent_dim": 4
    })
    mlflow.log_metrics({
        f"ae_{k}": float(v) for k, v in ae.items()
        if k != "first_detection"
    })
    mlflow.log_metrics({
        f"if_{k}": float(v) for k, v in isf.items()
        if k != "first_detection"
    })
    mlflow.log_artifact(str(ART / "ae_test_error.png"))
    mlflow.log_artifact(str(ART / "autoencoder.pt"))

json.dump(
    {"autoencoder": ae, "isolation_forest": isf},
    open(ART / "metrics_unsupervised.json", "w"),
    indent=2, default=str
)
print("Saved artifacts/metrics_unsupervised.json")
