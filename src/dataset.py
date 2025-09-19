
#-----------------------------------------------------------------------------------------------------------------------------
import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ----------- Helper: Fuzzy matching for class names -----------
def _auto_match_preferred(preferred: List[str], root: Path) -> List[str]:
    """
    Try to match preferred class names with actual dataset folder names
    (case/space/underscore insensitive).
    """
    available = sorted([d.name for d in root.iterdir() if d.is_dir()])
    matched = []

    for p in preferred:
        norm_p = p.lower().replace(" ", "").replace("_", "")
        for a in available:
            norm_a = a.lower().replace(" ", "").replace("_", "")
            if norm_p in norm_a or norm_a in norm_p:
                matched.append(a)
                break

    return matched

import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ----------- Custom Dataset Class -----------
class FilteredImageFolder(datasets.ImageFolder):
    def __init__(self, root, transform=None, target_transform=None, preferred_classes=None, strict=False):
        super().__init__(root, transform=transform, target_transform=target_transform)

        if preferred_classes is not None:
            # normalize names for matching
            available = list(self.class_to_idx.keys())
            matched = []
            for p in preferred_classes:
                norm_p = p.lower().replace(" ", "").replace("_", "")
                for a in available:
                    norm_a = a.lower().replace(" ", "").replace("_", "")
                    if norm_p in norm_a or norm_a in norm_p:
                        matched.append(a)
                        break

            if not matched:
                raise ValueError(f"No preferred classes found in {root}. Available: {available}")

            if strict:
                missing = [c for c in preferred_classes if c not in matched]
                if missing:
                    raise ValueError(f"Strict mode: Missing preferred classes {missing}")

            # keep only matched classes
            keep_classes = matched
            # rebuild mapping: ensure labels go 0..n-1
            self.classes = keep_classes
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

            # filter samples + remap labels
            new_samples = []
            for path, old_idx in self.samples:
                class_name = available[old_idx]
                if class_name in self.class_to_idx:
                    new_idx = self.class_to_idx[class_name]
                    new_samples.append((path, new_idx))

            self.samples = new_samples
            self.targets = [s[1] for s in self.samples]


# ----------- Transforms -----------
def build_transforms(img_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_tf, val_tf, val_tf


# ----------- Get DataLoaders with Debugging -----------
def get_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    img_size: int = 256,
    preferred_classes: Optional[List[str]] = None,
    strict: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    train_tf, val_tf, test_tf = build_transforms(img_size)

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    train_dataset = FilteredImageFolder(train_dir, transform=train_tf, preferred_classes=preferred_classes, strict=strict)
    val_dataset = FilteredImageFolder(val_dir, transform=val_tf, preferred_classes=preferred_classes, strict=strict)
    test_dataset = FilteredImageFolder(test_dir, transform=test_tf, preferred_classes=preferred_classes, strict=strict)

    classes = train_dataset.classes
    num_classes = len(classes)
    print(f"get_dataloaders: using {num_classes} classes -> {classes}")

    # 🔍 Debug: Check label ranges
    for name, ds in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        bad_labels = [t for t in ds.targets if t < 0 or t >= num_classes]
        if bad_labels:
            raise ValueError(f"[DEBUG] {name} dataset has invalid labels: {set(bad_labels)} (expected 0..{num_classes-1})")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader, classes



# ----------- Default Preferred 10 Classes -----------
PREFERRED_10 = [
    "Avocado",
    "Banana",
    "Orange",
    "Strawberry",
    "Grape Blue",
    "Mango",
    "Pineapple",
    "Blueberry",
    "Apple Red Delicious",
    "Lemon",
]


# ----------- Debug/Test Run -----------
if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders(
        data_dir="../data",
        batch_size=8,
        img_size=128,
        preferred_classes=PREFERRED_10,
        strict=False,  # change to True for strict mode
    )
    print("Classes:", classes)
    for images, labels in train_loader:
        print("Batch:", images.shape, labels.shape)
        break
