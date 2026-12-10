"""Unit tests for the XAI lab (kept fast: small epochs, few samples)."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from gradcam import gradcam_heatmap, train_cnn
from lime_explain import run_lime
from mlp import train_mlp
from shap_explain import run_shap


def test_mlp_trains_and_scores():
    result = train_mlp(epochs=30)
    assert result["metrics"]["test_accuracy"] > 0.90
    assert result["metrics"]["n_features"] == 30


def test_shap_values_shape_and_ranking():
    result = train_mlp(epochs=30)
    out = run_shap(result=result, n_background=50, n_explain=5)
    assert out["shap_values_shape_malignant"] == [5, 30]
    assert len(out["top_10_features"]) == 10
    assert set(out["top_10_features"]) <= set(result["feature_names"])


def test_lime_returns_local_weights():
    result = train_mlp(epochs=30)
    out = run_lime(result=result, n_explain=2)
    assert len(out["explanations"]) == 2
    for exp in out["explanations"]:
        assert len(exp["local_weights"]) == 8
        assert exp["true_label"] in (0, 1)


def test_cnn_trains_and_gradcam_heatmap():
    model, X_test, y_test, metrics = train_cnn(epochs=5)
    assert metrics["test_accuracy"] > 0.80
    heatmap = gradcam_heatmap(model, X_test[0], int(y_test[0]))
    assert heatmap.shape == (8, 8)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0 + 1e-6
    assert heatmap.max() > 0.0  # the heatmap is not empty
