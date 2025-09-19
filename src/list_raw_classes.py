# src/list_raw_classes.py
from pathlib import Path
import json, os

project_root = Path(__file__).resolve().parent.parent
raw_root = project_root / "_raw_fruits360"

# try to locate the extracted folder that contains Training/
candidates = [p for p in raw_root.iterdir() if p.is_dir()]
found = None
for c in candidates:
    if (c / "Training").exists():
        found = c
        break

if not found:
    print("No extracted Fruits-360 found under", raw_root)
else:
    training_src = found / "Training"
    classes = sorted([d.name for d in training_src.iterdir() if d.is_dir()])
    print(f"Found {len(classes)} classes. Example names (first 50):")
    print(classes[:50])
    # optionally save to json for easy editing
    out = project_root / "outputs" / "raw_classes.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    print("Saved list to", out)
