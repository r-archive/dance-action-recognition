"""p3: train the baseline MLP (MODIFIED from the baseline: only the items below).

Changes from the baseline p3
  - num_classes is read from labels.json (the baseline had num_classes=2)
  - --seed option, so the same setting can be repeated with seeds 42 / 0 / 1
  - saves results/train_history.csv, results/train_curve.png and
    results/train_summary.json (best validation accuracy) for the report

Model, optimizer, learning rate, batch size and epochs are the SAME as the baseline.

Usage
  python scripts\\p3_train_mlp.py
  python scripts\\p3_train_mlp.py --seed 0
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| seed:", args.seed)

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")
    print("X_train:", X_train.shape, "X_val:", X_val.shape, "classes:", labels)

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                torch.tensor(y_val, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model = ActionMLP(input_size=X_train.shape[1] * X_train.shape[2],
                      num_classes=len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc, best_epoch, history = -1.0, 0, []

    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_correct = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                val_loss += criterion(logits, y).item() * len(y)
                val_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)
        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)
        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc])

        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch + 1
            torch.save(model.state_dict(), MODEL_DIR / "best_mlp.pth")

    with open(RESULTS_DIR / "train_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(history)
    with open(RESULTS_DIR / "train_summary.json", "w") as f:
        json.dump({"seed": args.seed, "best_val_acc": best_val_acc, "best_epoch": best_epoch,
                   "train_windows": len(train_dataset), "val_windows": len(val_dataset)}, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h = np.asarray(history)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(h[:, 0], h[:, 1], label="train"); ax[0].plot(h[:, 0], h[:, 3], label="val")
        ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend()
        ax[1].plot(h[:, 0], h[:, 2], label="train"); ax[1].plot(h[:, 0], h[:, 4], label="val")
        ax[1].set(title="Accuracy", xlabel="epoch", ylim=(0, 1.05)); ax[1].legend()
        fig.tight_layout(); fig.savefig(RESULTS_DIR / "train_curve.png", dpi=150); plt.close(fig)
    except Exception as e:
        print("Could not save the training curve:", e)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (epoch {best_epoch})")
    print("Saved: checkpoints/best_mlp.pth, results/train_curve.png, results/train_summary.json")


if __name__ == "__main__":
    main()
