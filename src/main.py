# src/main.py
import argparse
import os
from pathlib import Path
import torch
import torch.nn as nn

from .dataset import get_dataloaders as dataset_get_dataloaders, PREFERRED_10
from .train import train_model
from .compare_models import compare_models
from .evaluate import evaluate_model, print_evaluation_results
from .models import create_model


# ----------------------------
# Helpers
# ----------------------------
def resolve_data_base(data_dir: str) -> str:
    if os.path.isabs(data_dir):
        return data_dir
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return os.path.abspath(os.path.join(project_root, data_dir))


def get_dataloaders(data_dir: str, batch_size: int = 32):
    base_dir = resolve_data_base(data_dir)
    train_loader, val_loader, test_loader, class_names = dataset_get_dataloaders(
        Path(base_dir),
        batch_size=batch_size,
        preferred_classes=PREFERRED_10
    )
    dataloaders = {"train": train_loader, "val": val_loader, "test": test_loader}
    return dataloaders, class_names


# ----------------------------
# Build model wrapper (uses create_model)
# ----------------------------
def build_model(model_name: str, num_classes: int, mode: str = "scratch"):
    # create_model returns (model, head_name)
    model, _ = create_model(model_name, num_classes, mode=mode)
    return model


# ----------------------------
# Train multiple models
# ----------------------------
def run_models(model_names, data_dir, epochs, batch_size, lr, weight_decay, finetune=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataloaders, class_names = get_dataloaders(data_dir, batch_size=batch_size)
    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]
    test_loader = dataloaders["test"]
    num_classes = len(class_names)

    # folders: checkpoints for weights, outputs for plots
    ckpt_dir = Path("checkpoints"); ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("outputs"); out_dir.mkdir(parents=True, exist_ok=True)

    mode = "finetune" if finetune else "scratch"

    for model_name in model_names:
        print(f"\n=== Training {model_name} ===")
        model = build_model(model_name, num_classes, mode=mode).to(device)

        # Loss + Optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        # Train
        train_info = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=epochs,
            ckpt_dir=ckpt_dir,        # matches updated train.py signature
            out_dir=out_dir,          # saves plots to outputs/
            model_name=model_name,
            class_names=class_names,
        )
        print(f"[run_models] {model_name} best_acc -> {train_info.get('best_acc'):.2f}%")

        # Evaluate on test set (you may want to evaluate the best checkpoint instead)
        print(f"\n=== Evaluating {model_name} on test set ===")
        # evaluate_model signature may vary; adapt if needed
        metrics = evaluate_model(model, test_loader, criterion, device, class_names, save_dir=out_dir)
        print_evaluation_results(metrics, dataset_name="Test")

    # If multiple models requested -> comparison plot
    if len(model_names) > 1:
        print("\n=== Running comparison ===")
        # Prefer explicit checkpoints directory
        ckpt_dir_str = str(ckpt_dir)
        print(f"Comparing using checkpoint_dir: {ckpt_dir_str}")
        compare_models(data_dir=data_dir, checkpoint_dir=ckpt_dir_str, batch_size=batch_size)


# ----------------------------
# CLI entrypoint
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Fruit Classifier")
    parser.add_argument("--mode", required=True,
                        choices=["train", "evaluate", "predict", "compare", "all"])
    parser.add_argument("--model", nargs="+", default=["custom_cnn"],
                        help="Model(s) to run: custom_cnn | resnet18 | vgg16 | resnet50")
    parser.add_argument("--data", default="data")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--image", default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--finetune", action="store_true",
                        help="If set, use pretrained weights and freeze backbone where supported")
    args = parser.parse_args()

    if args.mode == "train":
        run_models(args.model, args.data, args.epochs, args.batch_size, args.lr, args.weight_decay, finetune=args.finetune)

    elif args.mode == "all":
        run_models(["custom_cnn", "resnet18", "vgg16"], args.data,
                   args.epochs, args.batch_size, args.lr, args.weight_decay, finetune=args.finetune)

    elif args.mode == "evaluate":
        if not args.checkpoint:
            raise ValueError("Need --checkpoint for evaluate")
        dataloaders, class_names = get_dataloaders(args.data, batch_size=args.batch_size)
        num_classes = len(class_names)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(args.model[0], num_classes, mode="scratch").to(device)
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        criterion = nn.CrossEntropyLoss()
        metrics = evaluate_model(model, dataloaders["test"], criterion, device, class_names, save_dir=Path("outputs"))
        print_evaluation_results(metrics, dataset_name="Test")

    elif args.mode == "compare":
        # use checkpoints folder where training saves weights
        compare_models(data_dir=args.data, checkpoint_dir="checkpoints", batch_size=args.batch_size)


if __name__ == "__main__":
    main()
