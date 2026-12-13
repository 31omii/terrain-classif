import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from config import *
from dataset import get_loader
from model import get_model


@torch.no_grad()
def evaluate(name, loader):
    folder = OUTPUT_DIR / name
    checkpoint = torch.load(
        folder / BEST_MODEL_NAME, map_location=DEVICE, weights_only=True
    )
    if (
        checkpoint.get("class_names", CLASS_NAMES) != CLASS_NAMES
        or checkpoint["model_name"] != name
    ):
        raise ValueError("Checkpoint metadata mismatch")
    model = get_model(name, pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    actual, predicted = [], []
    for images, labels in loader:
        actual.extend(labels.tolist())
        predicted.extend(model(images.to(DEVICE)).argmax(1).cpu().tolist())
    labels = list(range(NUM_CLASSES))
    if not set(predicted).issubset(labels):
        raise ValueError("Unexpected prediction index")
    p, r, f, _ = precision_recall_fscore_support(
        actual, predicted, average="weighted", zero_division=0
    )
    cm = confusion_matrix(actual, predicted, labels=labels)
    totals = cm.sum(axis=1)
    normalized = (
        np.divide(
            cm,
            totals[:, None],
            out=np.zeros_like(cm, dtype=float),
            where=totals[:, None] != 0,
        )
        * 100
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(normalized, display_labels=CLASS_NAMES).plot(
        ax=ax, values_format=".1f", cmap="Blues", xticks_rotation=30
    )
    ax.set_title(f"{name} – Confusion matrix (%)")
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(CLASS_NAMES, normalized.diagonal())
    ax.set(ylabel="Accuracy (%)", ylim=(0, 100), title=f"{name} – Per-class accuracy")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(folder / "class_accuracy.png", dpi=300)
    plt.close(fig)
    return dict(
        model=name,
        accuracy=accuracy_score(actual, predicted),
        precision=p,
        recall=r,
        f1=f,
    )


if __name__ == "__main__":
    loader = get_loader(TEST_DIR)
    results = pd.DataFrame([evaluate(name, loader) for name in MODELS])
    results.to_csv(OUTPUT_DIR / "test_results.csv", index=False)
    print(results.to_string(index=False))
