"""LIME explanations for the MLP classifier (LimeTabularExplainer).

LIME fits a small interpretable model around one prediction, so it answers
"why did the model call *this* patient malignant/benign?" for individual
cases. We explain 3 held-out patients and save the local weights.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from lime.lime_tabular import LimeTabularExplainer

from mlp import OUT_DIR, train_mlp


def predict_proba(model):
    def fn(x):
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(np.asarray(x, dtype=np.float32)))
            return torch.softmax(logits, dim=1).numpy()

    return fn


def run_lime(result=None, n_explain=3, seed=0):
    if result is None:
        result = train_mlp(seed=seed)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = result["model"]
    X_train, X_test, y_test = result["X_train"], result["X_test"], result["y_test"]
    feature_names = result["feature_names"]

    explainer = LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=["malignant", "benign"],
        mode="classification",
        random_state=seed,
    )
    explanations = []
    for i in range(n_explain):
        exp = explainer.explain_instance(
            X_test[i], predict_proba(model), num_features=8, num_samples=1000
        )
        weights = sorted(exp.as_list(), key=lambda t: abs(t[1]), reverse=True)
        explanations.append(
            {
                "test_index": i,
                "true_label": int(y_test[i]),
                "predicted_label": int(
                    np.argmax(predict_proba(model)(X_test[i : i + 1]))
                ),
                "local_weights": [[k, round(float(v), 4)] for k, v in weights],
            }
        )
        # Save LIME's own figure for the first instance.
        if i == 0:
            fig = exp.as_pyplot_figure()
            fig.tight_layout()
            fig.savefig(os.path.join(OUT_DIR, "lime_instance_0.png"), dpi=120)
            plt.close(fig)

    output = {"method": "LIME (LimeTabularExplainer) on the MLP", "explanations": explanations}
    with open(os.path.join(OUT_DIR, "lime_summary.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    run_lime()
