
# src/models.py
from typing import Tuple
import torch
import torch.nn as nn


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def _freeze_all(m: nn.Module):
    for p in m.parameters():
        p.requires_grad = False


def create_model(
    arch: str,
    num_classes: int,
    mode: str = "scratch",  # "scratch" or "finetune"
) -> Tuple[nn.Module, str]:
    """
    Returns (model, head_name) where head_name is the attribute replaced for classification.
    """
    arch = arch.lower()

    # ---------------- Custom CNN ----------------
    if arch == "custom_cnn":
        return CustomCNN(num_classes), "classifier"

    # ---------------- VGG16 ----------------
    if arch == "vgg16":
        from torchvision.models import vgg16, VGG16_Weights
        weights = VGG16_Weights.DEFAULT if mode == "finetune" else None
        model = vgg16(weights=weights)
        if mode == "finetune":
            _freeze_all(model.features)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model, "classifier"

    # ---------------- ResNet18 ----------------
    if arch == "resnet18":
        from torchvision.models import resnet18, ResNet18_Weights
        weights = ResNet18_Weights.DEFAULT if mode == "finetune" else None
        model = resnet18(weights=weights)
        if mode == "finetune":
            _freeze_all(model.conv1)
            _freeze_all(model.bn1)
            _freeze_all(model.layer1)
            _freeze_all(model.layer2)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        return model, "fc"

    # ---------------- ResNet50 ----------------
    if arch == "resnet50":
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.DEFAULT if mode == "finetune" else None
        model = resnet50(weights=weights)
        if mode == "finetune":
            _freeze_all(model.conv1)
            _freeze_all(model.bn1)
            _freeze_all(model.layer1)
            _freeze_all(model.layer2)
            _freeze_all(model.layer3)
            _freeze_all(model.layer4)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        return model, "fc"

    raise ValueError(f"Unknown arch: {arch}")
