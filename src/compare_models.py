
#----------------------------------------------------------------------------------------------------------------------
# src/compare_models.py

import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models as tv_models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Import user's unified model builder if available
try:
    from .models import create_model  # returns (model, head_name) or raises
except Exception:
    create_model = None  # fallback handled below


# ---------------------------
# Helpers
# ---------------------------
TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


def _make_test_loader(data_dir: str, batch_size: int = 32) -> Tuple[DataLoader, datasets.ImageFolder]:
    """Return (loader, dataset) by auto-detecting test/val folders."""
    if os.path.isabs(data_dir):
        base = data_dir
    else:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        base = os.path.abspath(os.path.join(project_root, data_dir))

    candidates = ["test", "Test", "validation", "Validation", "val"]
    test_path = None
    for c in candidates:
        p = os.path.join(base, c)
        if os.path.isdir(p):
            test_path = p
            break
    if test_path is None:
        if os.path.isdir(base):
            test_path = base
        else:
            raise FileNotFoundError(f"Could not find test folder under {base}")

    dataset = datasets.ImageFolder(test_path, transform=TEST_TRANSFORM)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return loader, dataset


def _load_checkpoint(checkpoint_path: str, map_location="cpu") -> Tuple[dict, Any]:
    """
    Load checkpoint and return (state_dict, full_ckpt).
    Handles:
      - dict with 'model_state_dict' key
      - dict with 'state_dict' key
      - raw state_dict (dict of tensors)
      - other saved dicts (returns ckpt as second value)
    """
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            return ckpt["model_state_dict"], ckpt
        if "state_dict" in ckpt:
            return ckpt["state_dict"], ckpt
        # If it looks like a state_dict (keys contain 'weight'/'bias' etc), treat it as state_dict
        # Otherwise return ckpt as both (caller will inspect content)
        # Heuristic: check if values are tensors under keys like 'fc.weight' or 'layer1.0.conv1.weight'
        first_key = next(iter(ckpt.keys())) if len(ckpt) > 0 else None
        if isinstance(first_key, str) and any(sub in first_key for sub in (".weight", ".bias", "features.", "layer")):
            return ckpt, ckpt
        return ckpt, ckpt
    # Not a dict: return as-is (unlikely)
    return ckpt, ckpt


def _build_model_from_arch(arch: str, num_classes: int) -> nn.Module:
    """
    Build model according to arch string. Tries:
      1) create_model(...) if available
      2) common torchvision architectures (resnet18, vgg16)
    Raise ValueError if arch unknown.
    """
    arch = (arch or "").lower()
    if create_model is not None:
        try:
            m = create_model(arch, num_classes, mode="scratch")
            # create_model may return (model, head_name) or model
            if isinstance(m, tuple):
                return m[0]
            return m
        except Exception:
            # fall through to torchvision options
            pass

    # torchvision fallbacks
    if arch.startswith("resnet18"):
        m = tv_models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch.startswith("resnet50"):
        m = tv_models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch.startswith("vgg16"):
        m = tv_models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
        return m
    if arch.startswith("custom") or arch.startswith("custom_cnn"):
        # try create_model again without strict arch name
        if create_model is not None:
            try:
                m = create_model("custom_cnn", num_classes, mode="scratch")
                if isinstance(m, tuple):
                    return m[0]
                return m
            except Exception:
                pass

    raise ValueError(f"Unknown arch: {arch}")


# ---------------------------
# Evaluation
# ---------------------------
def evaluate_model_metrics(model: nn.Module,
                           dataloader: DataLoader,
                           device: torch.device,
                           test_dataset: datasets.ImageFolder,
                           checkpoint_class_to_idx: Optional[Dict[str, int]],
                           save_dir: Path,
                           model_name: str) -> Dict[str, float]:
    """
    Evaluate model by converting both predictions and true labels to class NAMES,
    using checkpoint_class_to_idx for predictions (if available) and test_dataset.class_to_idx
    for true labels.
    """
    model.eval()
    y_true_names = []
    y_pred_names = []

    test_idx_to_class = {v: k for k, v in test_dataset.class_to_idx.items()}

    if checkpoint_class_to_idx:
        ckpt_idx_to_class = {v: k for k, v in checkpoint_class_to_idx.items()}
        label_order = [ckpt_idx_to_class[i] for i in range(len(ckpt_idx_to_class))]
    else:
        ckpt_idx_to_class = None
        label_order = test_dataset.classes

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, dim=1)

            # Predicted names:
            if ckpt_idx_to_class:
                pred_names = [ckpt_idx_to_class.get(int(p), f"IDX_{int(p)}") for p in preds.cpu().numpy()]
            else:
                pred_names = [test_idx_to_class.get(int(p), f"IDX_{int(p)}") for p in preds.cpu().numpy()]

            # True names: always use test dataset mapping (these come from the test folder)
            true_names = [test_idx_to_class.get(int(t), f"IDX_{int(t)}") for t in labels.cpu().numpy()]

            y_pred_names.extend(pred_names)
            y_true_names.extend(true_names)

    # classification report (use label_order to keep row/col ordering consistent)
    report = classification_report(y_true_names, y_pred_names, labels=label_order, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true_names, y_pred_names, labels=label_order)

    # Save confusion matrix
    save_dir.mkdir(parents=True, exist_ok=True)
    cm_path = save_dir / f"confusion_matrix_{model_name}.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_order, yticklabels=label_order, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)

    return {
        "accuracy": report.get("accuracy", 0.0) * 100,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "confusion_matrix_path": str(cm_path),
    }


# ---------------------------
# Main compare function
# ---------------------------
def compare_models(data_dir: str = "data", checkpoint_dir: str = "checkpoints", batch_size: int = 32) -> Dict[str, Dict[str, float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔹 Using device: {device}")

    test_loader, test_dataset = _make_test_loader(data_dir, batch_size=batch_size)
    print(f"Detected {len(test_dataset.classes)} classes in test set: {test_dataset.classes}")

    # find *_best.pth
    ckpt_paths = sorted(Path(checkpoint_dir).glob("*_best.pth"))
    if not ckpt_paths:
        print(f"⚠️ No checkpoints found in {checkpoint_dir}")
        return {}

    results: Dict[str, Dict[str, float]] = {}

    for ckpt_path in ckpt_paths:
        model_key = ckpt_path.stem.replace("_best", "")
        print(f"\n--- {model_key} (file: {ckpt_path.name}) ---")

        try:
            state_dict, ckpt = _load_checkpoint(str(ckpt_path), map_location=device)
        except Exception as e:
            print(f"❌ Failed to load checkpoint {ckpt_path}: {e}")
            continue

        # diagnostic print
        if isinstance(ckpt, dict):
            print("Checkpoint keys:", list(ckpt.keys()))
        else:
            print("Checkpoint is not a dict (likely raw state_dict)")

        # determine architecture string (prefer ckpt['arch'] if present)
        arch = None
        if isinstance(ckpt, dict) and "arch" in ckpt:
            arch = ckpt["arch"]
            print("Found arch in checkpoint:", arch)
        else:
            # fallback to model_key from filename
            arch = model_key
            print("No arch in checkpoint; using filename-derived arch:", arch)

        # determine num_classes to construct model
        checkpoint_class_to_idx = ckpt.get("class_to_idx") if isinstance(ckpt, dict) else None
        num_classes = len(checkpoint_class_to_idx) if checkpoint_class_to_idx else len(test_dataset.classes)

        # Build model (try unified builder, else torchvision fallback)
        try:
            model = _build_model_from_arch(arch, num_classes)
        except Exception as e:
            print(f"⚠️ Unable to build model for arch '{arch}': {e}. Attempting to build using filename key '{model_key}'.")
            try:
                model = _build_model_from_arch(model_key, num_classes)
            except Exception as e2:
                print(f"❌ Failed to build model for '{model_key}' as well: {e2}. Skipping.")
                continue

        try:
            model.load_state_dict(state_dict, strict=False)
            print("✅ Loaded weights successfully (strict=False).")
        except Exception as e:
            print("❌ Error loading state_dict into model:", e)
            continue

        model = model.to(device)

        # Diagnostics: compare label sets if checkpoint has mapping
        if checkpoint_class_to_idx:
            ckpt_set = set(checkpoint_class_to_idx.keys())
            test_set = set(test_dataset.class_to_idx.keys())
            if ckpt_set != test_set:
                only_in_ckpt = sorted(list(ckpt_set - test_set))
                only_in_test = sorted(list(test_set - ckpt_set))
                print("⚠️ Class name sets differ between checkpoint and test dataset!")
                if only_in_ckpt:
                    print("  Only in checkpoint:", only_in_ckpt)
                if only_in_test:
                    print("  Only in test dataset:", only_in_test)
            else:
                # report ordering difference
                ckpt_order = [k for k, _ in sorted(checkpoint_class_to_idx.items(), key=lambda kv: kv[1])]
                test_order = test_dataset.classes
                if ckpt_order != test_order:
                    print("⚠️ Class ordering differs. Checkpoint order:", ckpt_order)
                    print("            Test dataset order:", test_order)
                else:
                    print("✅ Checkpoint class ordering matches test dataset ordering.")

        # Evaluate using names
        metrics = evaluate_model_metrics(model, test_loader, device, test_dataset, checkpoint_class_to_idx, Path(checkpoint_dir), model_key)
        results[model_key] = metrics

        print(f"✅ {model_key} -> Acc: {metrics['accuracy']:.2f}% | P: {metrics['macro_precision']:.2f} | R: {metrics['macro_recall']:.2f} | F1: {metrics['macro_f1']:.2f}")
        print(f"   Confusion Matrix saved at {metrics['confusion_matrix_path']}")

    # summary plot
    if results:
        labels = list(results.keys())
        accs = [results[m]["accuracy"] for m in labels]
        precs = [results[m]["macro_precision"] * 100 for m in labels]
        recs = [results[m]["macro_recall"] * 100 for m in labels]
        f1s = [results[m]["macro_f1"] * 100 for m in labels]

        x = range(len(labels))
        width = 0.18
        plt.figure(figsize=(10, 6))
        plt.bar([i - 1.5*width for i in x], accs, width, label="Accuracy")
        plt.bar([i - 0.5*width for i in x], precs, width, label="Precision")
        plt.bar([i + 0.5*width for i in x], recs, width, label="Recall")
        plt.bar([i + 1.5*width for i in x], f1s, width, label="F1-score")
        plt.xticks(x, labels)
        plt.ylabel("Score (%)")
        plt.ylim(0, 100)
        plt.title("Model Comparison (Accuracy, Precision, Recall, F1)")
        plt.legend()
        plt.tight_layout()
        out = Path(checkpoint_dir) / "model_comparison_metrics.png"
        plt.savefig(out)
        plt.close()
        print(f"📊 Saved comparison metrics plot to {out}")

    return results


if __name__ == "__main__":
    compare_models()
