"""Train the MLP classifier on the Breast Cancer Wisconsin dataset.

Same dataset and model family as my `pytorch-ml-classifier` project:
a 2-hidden-layer MLP (30 -> 64 -> 32 -> 2) on the 30 standardized
features, trained with Adam + cross-entropy. The trained model and the
standardizer are saved so the SHAP and LIME explainers use exactly the
model that is explained -- no retraining between steps.
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "outputs")


class MLP(nn.Module):
    def __init__(self, input_dim=30, hidden=(64, 32), output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], output_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_data():
    data = load_breast_cancer()
    X = data.data.astype(np.float32)
    y = data.target.astype(np.int64)
    return X, y, list(data.feature_names), list(data.target_names)


def train_mlp(seed=0, epochs=100, lr=1e-3, batch_size=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, y, feature_names, target_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    model = MLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    X_t = torch.from_numpy(X_train_s)
    y_t = torch.from_numpy(y_train)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X_t))
        for i in range(0, len(X_t), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_t[idx]), y_t[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_test_s)).argmax(dim=1).numpy()
    metrics = {
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_f1": round(float(f1_score(y_test, preds)), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X.shape[1]),
        "target_names": target_names,
    }
    return {
        "model": model,
        "scaler": scaler,
        "X_train": X_train_s,
        "X_test": X_test_s,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "metrics": metrics,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    result = train_mlp()
    torch.save(result["model"].state_dict(), os.path.join(OUT_DIR, "mlp.pt"))
    import joblib

    joblib.dump(result["scaler"], os.path.join(OUT_DIR, "scaler.joblib"))
    np.savez(
        os.path.join(OUT_DIR, "splits.npz"),
        X_train=result["X_train"],
        X_test=result["X_test"],
        y_train=result["y_train"],
        y_test=result["y_test"],
    )
    with open(os.path.join(OUT_DIR, "mlp_metrics.json"), "w") as f:
        json.dump(result["metrics"], f, indent=2)
    print(json.dumps(result["metrics"], indent=2))
    return result


if __name__ == "__main__":
    main()
