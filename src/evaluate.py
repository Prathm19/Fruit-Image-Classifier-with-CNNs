
# src/evaluate.py

from pathlib import Path
from typing import Dict
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list,
    save_dir: Path = Path("outputs")
) -> Dict:
    
    model = model.to(device).eval()
    correct, total, running_loss = 0, 0, 0.0

    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Metrics
    accuracy = 100 * correct / total if total > 0 else 0
    avg_loss = running_loss / len(dataloader) if len(dataloader) > 0 else 0

    # Classification report (includes macro averages)
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)

    macro_precision = report["macro avg"]["precision"]
    macro_recall = report["macro avg"]["recall"]
    macro_f1 = report["macro avg"]["f1-score"]

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    save_dir.mkdir(parents=True, exist_ok=True)
    cm_path = save_dir / "confusion_matrix.png"
    fig.savefig(cm_path, bbox_inches="tight")
    plt.close(fig)

    # Plot metrics summary
    metrics_names = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-score (macro)"]
    metrics_values = [accuracy / 100.0, macro_precision, macro_recall, macro_f1]  # normalize accuracy to 0-1 scale

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.barplot(x=metrics_names, y=metrics_values, palette="viridis", ax=ax)
    ax.set_ylim(0, 1.0)
    ax.set_title("Metrics Summary")
    for i, v in enumerate(metrics_values):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    metrics_path = save_dir / "metrics_summary.png"
    fig.savefig(metrics_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "accuracy": accuracy,
        "avg_loss": avg_loss,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "classification_report": report,
        "confusion_matrix_path": str(cm_path),
        "metrics_summary_path": str(metrics_path)
    }


def print_evaluation_results(metrics: Dict, dataset_name: str = "Test"):
    """
    Print evaluation results in human-readable format.
    """
    print(f"📊 {dataset_name} Results")
    print(f"   Accuracy: {metrics['accuracy']:.2f}%")
    print(f"   Avg Loss: {metrics['avg_loss']:.4f}")
    print(f"   Macro Precision: {metrics['macro_precision']:.2f}")
    print(f"   Macro Recall: {metrics['macro_recall']:.2f}")
    print(f"   Macro F1: {metrics['macro_f1']:.2f}")
    print("   Per-class report:")
    for cls, vals in metrics["classification_report"].items():
        if isinstance(vals, dict):
            print(f"     {cls}: precision={vals['precision']:.2f}, recall={vals['recall']:.2f}, f1={vals['f1-score']:.2f}")
    print(f"   Confusion Matrix saved at: {metrics['confusion_matrix_path']}")
    print(f"   Metrics Summary saved at: {metrics['metrics_summary_path']}")
