"""SHAP explanations for the MLP classifier (DeepExplainer).

DeepExplainer (Deep SHAP) backpropagates attribution through the network,
so the explanations describe this exact MLP. We explain 10 held-out
patients and rank features by mean |SHAP value| for the malignant class.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

from mlp import MLP, OUT_DIR, load_data, train_mlp


def run_shap(result=None, n_background=100, n_explain=10, seed=0):
    if result is None:
        result = train_mlp(seed=seed)
    model = result["model"]
    X_train, X_test = result["X_train"], result["X_test"]
    feature_names = result["feature_names"]

    os.makedirs(OUT_DIR, exist_ok=True)
    background = torch.from_numpy(X_train[:n_background])
    to_explain = torch.from_numpy(X_test[:n_explain])
    explainer = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(to_explain)
    # shap >= 0.46 returns one array (n_explain, n_features, n_classes);
    # older versions return one array per class. Handle both.
    # Class index 0 = malignant in this dataset (target_names[0] == 'malignant').
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        malignant, benign = arr[:, :, 0], arr[:, :, 1]
    else:
        malignant = np.asarray(shap_values[0])
        benign = np.asarray(shap_values[1])
    assert malignant.shape == (n_explain, len(feature_names)), (
        f"unexpected SHAP shape {malignant.shape}"
    )

    mean_abs = np.abs(malignant).mean(axis=0)
    ranking = sorted(
        zip(feature_names, mean_abs.tolist()), key=lambda t: t[1], reverse=True
    )
    output = {
        "method": "SHAP DeepExplainer on the MLP (malignant class)",
        "n_background": n_background,
        "n_explained": n_explain,
        "shap_values_shape_malignant": list(malignant.shape),
        "mean_abs_shap_by_feature": {k: round(v, 4) for k, v in ranking},
        "top_10_features": [k for k, _ in ranking[:10]],
    }
    with open(os.path.join(OUT_DIR, "shap_summary.json"), "w") as f:
        json.dump(output, f, indent=2)

    # Bar chart of the top 10 features by mean |SHAP|.
    top = ranking[:10][::-1]
    plt.figure(figsize=(8, 5))
    plt.barh([k for k, _ in top], [v for _, v in top])
    plt.xlabel("Mean |SHAP value| (malignant class)")
    plt.title("Top 10 features by SHAP importance — MLP, Breast Cancer Wisconsin")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_top10.png"), dpi=120)
    plt.close()

    # Beeswarm-style summary plot (saved as a figure, no interactive display).
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        malignant, to_explain.numpy(), feature_names=feature_names, show=False, max_display=10
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "shap_summary_plot.png"), dpi=120)
    plt.close()
    print("SHAP top 10:", [k for k, _ in ranking[:10]])
    return output


if __name__ == "__main__":
    run_shap()
