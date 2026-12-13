import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from config import *
from dataset import get_loader
from model import get_model


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def train(model_name):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_loader = get_loader(TRAIN_DIR, training=True)
    val_loader = get_loader(VAL_DIR)
    model = get_model(model_name).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE, min_lr=MIN_LR
    )
    folder = OUTPUT_DIR / model_name
    folder.mkdir(exist_ok=True)
    best_acc, stale = -1, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, train_loader, criterion, optimizer)
        vl, va = run_epoch(model, val_loader, criterion)
        history.append(
            dict(
                epoch=epoch,
                train_loss=tl,
                val_loss=vl,
                train_accuracy=ta,
                val_accuracy=va,
                lr=optimizer.param_groups[0]["lr"],
            )
        )
        scheduler.step(vl)
        print(
            f"{model_name} | Epoch {epoch}/{EPOCHS} | Train {ta:.2%} | Val {va:.2%} | Loss {vl:.4f}"
        )
        if va > best_acc:
            best_acc, stale = va, 0
            torch.save(
                dict(
                    model_name=model_name,
                    model_state_dict=model.state_dict(),
                    best_accuracy=best_acc,
                    class_names=CLASS_NAMES,
                ),
                folder / BEST_MODEL_NAME,
            )
        else:
            stale += 1
            if stale >= PATIENCE:
                print("Early stopping")
                break
    df = pd.DataFrame(history)
    df.to_csv(folder / "training_history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        for split in ["train", "val"]:
            ax.plot(df.epoch, df[f"{split}_{metric}"], label=split)
        ax.set(xlabel="Epoch", ylabel=metric.title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_curves.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    for name in MODELS:
        train(name)
