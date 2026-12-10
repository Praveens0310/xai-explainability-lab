"""Run the full XAI pipeline: train models, explain with SHAP, LIME, Grad-CAM.

Writes every figure and JSON summary into outputs/ and prints a combined
summary. Run from the repo root:  python src/run_all.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gradcam import run_gradcam
from lime_explain import run_lime
from mlp import OUT_DIR, main as train_main
from shap_explain import run_shap


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    result = train_main()
    shap_out = run_shap(result=result)
    lime_out = run_lime(result=result)
    gradcam_out = run_gradcam()
    summary = {
        "mlp_metrics": result["metrics"],
        "shap_top_10": shap_out["top_10_features"],
        "lime_explained_instances": len(lime_out["explanations"]),
        "gradcam": {
            "test_accuracy": gradcam_out["test_accuracy"],
            "examples": gradcam_out["examples"],
        },
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
