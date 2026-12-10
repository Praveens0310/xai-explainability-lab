# XAI Explainability Lab

Three explainability methods applied to two small models I trained myself,
so the explanations describe models whose training I control — not a
black box I downloaded.

Built to close a real skill gap: applied XAI (SHAP, LIME, Grad-CAM) as
implemented work.

## What is in here

| Method | Model explained | Question it answers |
|---|---|---|
| **SHAP** (DeepExplainer) | MLP on Breast Cancer Wisconsin (30 features) | Which features drive the diagnosis, on average? |
| **LIME** (tabular explainer) | Same MLP | Why did the model call *this* patient malignant/benign? |
| **Grad-CAM** | Small CNN on sklearn digits (8×8 images) | Which pixels drove *this* digit prediction? |

## How the methods differ

**SHAP** is grounded in Shapley values from cooperative game theory: each
feature gets the average of its marginal contributions over all possible
feature coalitions. DeepExplainer backpropagates those attributions through
the network, so the result is a *global* ranking (mean |SHAP| per feature)
plus per-example attributions that are consistent across examples. The
price is compute: explaining many examples is expensive, and the
"background" distribution you compare against shapes the answer.

**LIME** is local and model-agnostic: it perturbs one input, watches the
model's predictions change, and fits a small interpretable model (a sparse
linear model) in that neighbourhood. It answers the single-case question
well, but the explanation is only valid near that one example, and it can
be unstable across random samples.

**Grad-CAM** is specific to convolutional networks: it takes the gradient
of the predicted class with respect to the last convolutional layer's
feature maps, averages those gradients into one weight per feature map,
and combines the maps into a heatmap over the input image. It shows *where*
the model looked, not *why* in feature terms — and it is coarse (here the
last feature map is 2×2, upsampled to 8×8).

The honest comparison: SHAP and LIME can disagree on a single example
because they ask different questions (global attribution vs local
approximation), and Grad-CAM answers a different question again
(spatial localisation). The lab saves all three side by side so the
differences are visible instead of papered over.

## Measured results

Measured on 11 Dec 2026, CPU-only, seed 0 (full JSON in `outputs/`):

| Item | Value |
|---|---|
| MLP test accuracy (Breast Cancer Wisconsin, 114 held-out) | **0.947** |
| MLP test F1 | 0.958 |
| CNN test accuracy (sklearn digits, 360 held-out) | **0.961** |
| SHAP top feature (mean \|SHAP\|, malignant class) | mean concavity (1.88) |
| LIME / SHAP agreement on instance 0 | Agree: both rank **mean concavity** and **worst smoothness** among the top drivers for the first explained patient (SHAP #1 mean concavity, #3 worst smoothness; LIME #1 worst smoothness, #2 mean concavity). The methods still disagree in detail — expected, since SHAP is a global attribution and LIME is a local approximation. |
| Grad-CAM examples | 4/4 correct predictions, heatmaps saved per instance |

SHAP top 10 (mean |SHAP|, malignant class): mean concavity, mean
concave points, worst smoothness, worst concavity, worst perimeter,
radius error, worst concave points, worst radius, worst texture,
worst area. (The MLP here scores 94.7%, below the 98.25% of my separate
`pytorch-ml-classifier` project — different split, seed and
hyperparameters; reported as measured, not cherry-picked.)

Figures in `outputs/`: `shap_top10.png`, `shap_summary_plot.png`,
`lime_instance_0.png`, `gradcam_instance_0..3.png`.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests/ -q
python src/run_all.py
```

## Honest limits

- Local CPU lab; small models (2-layer MLP, 2-conv CNN) and small public
  datasets (569 patients, 1,797 digit images).
- Explanations describe *these local models only* — they are not clinical
  claims, and the Breast Cancer Wisconsin features are measurements, not a
  diagnosis.
- SHAP DeepExplainer depends on the background sample (100 training
  examples here); different backgrounds shift the numbers.
- LIME explanations vary with random sampling; the saved figures are one
  run with a fixed seed.
- No production deployment, no large models, no RLHF.
