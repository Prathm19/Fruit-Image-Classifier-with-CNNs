# src/config.py

import torch
import torch.nn as nn
import torchvision.models as models
from .models import CustomCNN  # assuming your custom CNN is in models.py

# Define model configurations

MODEL_CONFIGS = {
    "cnn": {
        "name": "Custom CNN",
        "model": CustomCNN(num_classes=10),
    },
    "resnet18": {
        "name": "ResNet-18",
        "model": models.resnet18(weights="IMAGENET1K_V1"),
    },
    "vgg16": {
        "name": "VGG16",
        "model": models.vgg16(weights="IMAGENET1K_V1"),
    }
}

# Adjust classifier layers for ResNet18 and VGG16
MODEL_CONFIGS["resnet18"]["model"].fc = nn.Linear(
    MODEL_CONFIGS["resnet18"]["model"].fc.in_features, 10
)

MODEL_CONFIGS["vgg16"]["model"].classifier[6] = nn.Linear(
    MODEL_CONFIGS["vgg16"]["model"].classifier[6].in_features, 10
)

# Use GPU if available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
