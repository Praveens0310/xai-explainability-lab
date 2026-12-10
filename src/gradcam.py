"""Grad-CAM for a small CNN on the sklearn digits dataset (8x8 images).

Grad-CAM uses the gradients of the target class flowing into the last
convolutional layer to weight its feature maps, producing a heatmap of the
image regions that drove the prediction. Dataset: sklearn `load_digits`
(1,797 handwritten digits, 8x8 grayscale) -- small, public, no download.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from mlp import OUT_DIR


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 16 x 4 x 4
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 32 x 2 x 2
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def train_cnn(seed=0, epochs=15, lr=1e-3, batch_size=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    digits = load_digits()
    X = (digits.data.reshape(-1, 1, 8, 8) / 16.0).astype(np.float32)
    y = digits.target.astype(np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    model = SmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    X_t = torch.from_numpy(X_train)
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
        preds = model(torch.from_numpy(X_test)).argmax(dim=1).numpy()
    metrics = {
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    return model, X_test, y_test, metrics


def gradcam_heatmap(model, image, target_class):
    """Return an 8x8 Grad-CAM heatmap (values in [0, 1]) for one image."""
    activations, gradients = {}, {}

    def forward_hook(module, inp, out):
        activations["value"] = out

    def backward_hook(module, grad_in, grad_out):
        gradients["value"] = grad_out[0]

    handle_f = model.conv2.register_forward_hook(forward_hook)
    handle_b = model.conv2.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad()
        x = torch.from_numpy(image).unsqueeze(0).requires_grad_(True)
        logits = model(x)
        logits[0, target_class].backward()
        acts = activations["value"][0]  # (32, 2, 2)
        grads = gradients["value"][0]  # (32, 2, 2)
        weights = grads.mean(dim=(1, 2))  # global average pooling of gradients
        heatmap = torch.relu((weights[:, None, None] * acts).sum(dim=0))  # (2, 2)
        heatmap = F.interpolate(
            heatmap.unsqueeze(0).unsqueeze(0), size=(8, 8), mode="bilinear", align_corners=False
        )[0, 0]
        heatmap = heatmap / (heatmap.max() + 1e-8)
        return heatmap.detach().numpy()
    finally:
        handle_f.remove()
        handle_b.remove()


def run_gradcam(seed=0, n_examples=4):
    os.makedirs(OUT_DIR, exist_ok=True)
    model, X_test, y_test, metrics = train_cnn(seed=seed)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "cnn.pt"))
    examples = []
    for i in range(n_examples):
        image, label = X_test[i], int(y_test[i])
        with torch.no_grad():
            pred = int(model(torch.from_numpy(image).unsqueeze(0)).argmax(dim=1))
        heatmap = gradcam_heatmap(model, image, pred)
        assert heatmap.shape == (8, 8)
        assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0 + 1e-6
        examples.append(
            {
                "test_index": i,
                "true_label": label,
                "predicted_label": pred,
                "heatmap_max": round(float(heatmap.max()), 4),
                "heatmap_mean": round(float(heatmap.mean()), 4),
            }
        )
        fig, axes = plt.subplots(1, 2, figsize=(6, 3))
        axes[0].imshow(image[0], cmap="gray")
        axes[0].set_title(f"Digit {label} (pred {pred})")
        axes[0].axis("off")
        axes[1].imshow(image[0], cmap="gray")
        axes[1].imshow(heatmap, cmap="jet", alpha=0.55)
        axes[1].set_title("Grad-CAM overlay")
        axes[1].axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"gradcam_instance_{i}.png"), dpi=120)
        plt.close(fig)

    output = {"method": "Grad-CAM on SmallCNN, sklearn digits (8x8)", **metrics, "examples": examples}
    with open(os.path.join(OUT_DIR, "gradcam_summary.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    run_gradcam()
