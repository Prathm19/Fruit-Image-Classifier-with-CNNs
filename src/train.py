# src/train.py

from pathlib import Path
from typing import Dict, Optional
import time
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


# -------------------------------
# Custom CNN (FruitCNN)
# -------------------------------
from typing import Optional as _Optional

class FruitCNN(nn.Module):
    def __init__(self, num_classes: int = 10, input_size: _Optional[int] = None):
        """
        Custom CNN with optional `input_size`.
        Builds classifier lazily on first forward. When building, classifier is moved
        to the same device as the batch tensor to avoid device mismatches.
        """
        super(FruitCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = None
        self.num_classes = num_classes
        self.input_size = input_size

        # Optional pre-build (kept for API compatibility). If used, classifier will be registered
        # on CPU initially; model.to(device) will move it later.
        if self.input_size is not None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, self.input_size, self.input_size)
                feat = self.features(dummy)
                flatten_dim = feat.view(1, -1).size(1)
                self._build_classifier_from_dim(flatten_dim)

    def _build_classifier_from_dim(self, flatten_dim: int, device: Optional[torch.device] = None):
        """Create classifier and ensure it is moved to `device` (if provided)."""
        # infer device if not provided
        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        classifier = nn.Sequential(
            nn.Linear(flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, self.num_classes),
        )
        classifier = classifier.to(device)
        self.classifier = classifier

    def _build_classifier(self, x: torch.Tensor):
        """Compute flatten dim and build classifier on same device as `x`."""
        flatten_dim = x.view(x.size(0), -1).size(1)
        self._build_classifier_from_dim(flatten_dim, device=x.device)

    def forward(self, x: torch.Tensor):
        x = self.features(x)
        x = torch.flatten(x, 1)

        if self.classifier is None:   # build on first batch
            self._build_classifier(x)

        return self.classifier(x)

# Alias for consistency
CustomCNN = FruitCNN


# -------------------------------
# Training Function
# -------------------------------
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    num_epochs: int = 10,
    # Backwards-compatible: accept save_dir OR the newer ckpt_dir/out_dir pair
    ckpt_dir: Path = Path("checkpoints"),
    out_dir: Path = Path("outputs"),
    save_dir: Optional[Path] = None,
    model_name: str = "model",
    class_names=None,
    use_amp: bool = True,                # NEW: enable automatic mixed precision (AMP) when CUDA available
) -> Dict:
    """
    Train `model`. Backward-compatible with older callers that used `save_dir`:
      - If `save_dir` is provided, it will be used as the checkpoint directory (ckpt_dir).
      - `out_dir` is used for curves/plots.
    Returns training info dict with 'best_ckpt' and 'last_ckpt'.
    """

    # Backwards compatibility
    if save_dir is not None:
        ckpt_dir = Path(save_dir)

    model = model.to(device)
    best_acc = -1.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{model_name}_best.pth"
    last_ckpt = ckpt_dir / f"{model_name}_last.pth"

    # Attempt to get class_to_idx mapping from the training dataset (if ImageFolder-like)
    class_to_idx = None
    try:
        if hasattr(train_loader, "dataset") and hasattr(train_loader.dataset, "class_to_idx"):
            class_to_idx = train_loader.dataset.class_to_idx
    except Exception:
        class_to_idx = None

        # AMP setup
    amp_available = torch.cuda.is_available() and use_amp and hasattr(torch.cuda.amp, "autocast")
    scaler = torch.cuda.amp.GradScaler() if amp_available else None
    if amp_available:
        print("⚡ Using Automatic Mixed Precision (AMP)")

    for epoch in range(1, num_epochs + 1):
        start = time.time()

        # ---- Training ----
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, labels in train_loader:
            try:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                if amp_available:
                    with torch.cuda.amp.autocast():
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                running_loss += float(loss.item()) * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += int((preds == labels).sum().item())
                total += labels.size(0)

            except RuntimeError as e:
                # Common cause: CUDA OOM
                if "out of memory" in str(e).lower():
                    print("🔥 CUDA out of memory during training batch.")
                    print("  - Try reducing batch_size, disabling AMP, or using a smaller model (resnet18/custom_cnn).")
                    # free memory and re-raise so the caller can handle or stop
                    torch.cuda.empty_cache()
                    import importlib
                    importlib.import_module("gc").collect()
                    raise
                else:
                    raise

        train_loss = running_loss / total if total > 0 else 0.0
        train_acc = 100.0 * correct / total if total > 0 else 0.0

        # ---- Validation ----
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        val_preds, val_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if amp_available:
                    with torch.cuda.amp.autocast():
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                val_loss += float(loss.item()) * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += int((preds == labels).sum().item())
                val_total += labels.size(0)

                val_preds.extend(preds.cpu().numpy().tolist())
                val_labels.extend(labels.cpu().numpy().tolist())

        val_loss = val_loss / val_total if val_total > 0 else 0.0
        val_acc = 100.0 * val_correct / val_total if val_total > 0 else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Save last checkpoint (guaranteed)
        last_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "val_acc": val_acc,
            "class_to_idx": class_to_idx,
            "class_names": class_names,
            "history": history,
        }
        torch.save(last_payload, last_ckpt)

        # Save best model when validation improves
        if val_acc > best_acc:
            best_acc = val_acc
            best_payload = last_payload.copy()
            torch.save(best_payload, best_ckpt)

        # free some memory fragmentation between epochs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% "
            f"(Time: {time.time() - start:.1f}s)"
        )

    # -------------------------
    # Save training curves (to out_dir)
    # -------------------------
    epochs = list(range(1, num_epochs + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].legend()
    axes[0].set_title("Loss Curve")

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc")
    axes[1].legend()
    axes[1].set_title("Accuracy Curve")

    curves_path = out_dir / f"{model_name}_curves.png"
    plt.tight_layout()
    plt.savefig(curves_path, bbox_inches="tight")
    plt.close(fig)

    # -------------------------
    # Re-load best checkpoint (if exists) and compute final metrics on validation set
    # -------------------------
    cm_path, metrics_path = None, None
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()

        # Re-run validation to compute metrics for the best model
        y_true, y_pred = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if amp_available:
                    with torch.cuda.amp.autocast():
                        outputs = model(inputs)
                else:
                    outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                y_pred.extend(preds.cpu().numpy().tolist())
                y_true.extend(labels.cpu().numpy().tolist())

        # Map indices to names if possible
        if class_to_idx is not None:
            idx_to_class = {v: k for k, v in class_to_idx.items()}
        elif class_names is not None:
            idx_to_class = {i: cname for i, cname in enumerate(class_names)}
        else:
            unique_labels = sorted(set(y_true))
            idx_to_class = {i: str(i) for i in unique_labels}

        y_true_names = [idx_to_class[int(i)] for i in y_true]
        y_pred_names = [idx_to_class[int(i)] for i in y_pred]

        report = classification_report(y_true_names, y_pred_names, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_true_names, y_pred_names, labels=list(idx_to_class.values()))

        # Confusion matrix (saved to out_dir)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=list(idx_to_class.values()), yticklabels=list(idx_to_class.values()), ax=ax)
        ax.set_title(f"{model_name} - Confusion Matrix (best)")
        cm_path = out_dir / f"{model_name}_confusion_matrix.png"
        fig.savefig(cm_path, bbox_inches="tight")
        plt.close(fig)

        # Metrics summary bar chart
        metrics_names = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
        metrics_values = [
            best_acc / 100.0,
            report["macro avg"]["precision"],
            report["macro avg"]["recall"],
            report["macro avg"]["f1-score"],
        ]

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.bar(range(len(metrics_names)), metrics_values)
        ax.set_xticks(range(len(metrics_names)))
        ax.set_xticklabels(metrics_names, rotation=12, ha="right")
        ax.set_ylim(0, 1.0)
        for i, v in enumerate(metrics_values):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
        metrics_path = out_dir / f"{model_name}_metrics.png"
        fig.tight_layout()
        fig.savefig(metrics_path, bbox_inches="tight")
        plt.close(fig)
    else:
        print(f"⚠️ Best checkpoint not found at {best_ckpt}; skipping final metrics/plots.")

    return {
        "best_acc": best_acc,
        "history": history,
        "curves_path": str(curves_path),
        "confusion_matrix_path": str(cm_path) if cm_path else None,
        "metrics_summary_path": str(metrics_path) if metrics_path else None,
        "best_ckpt": str(best_ckpt),
        "last_ckpt": str(last_ckpt),
        "class_to_idx": class_to_idx,
    }
