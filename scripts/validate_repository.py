from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "CITATION.cff",
    "LICENSE",
    "requirements.txt",
    "notebooks/01_ptbxl_record_wise_training.ipynb",
    "notebooks/02_ptbxl_inter_patient_training.ipynb",
    "notebooks/03_mitbih_a3_training.ipynb",
    "notebooks/04_post_training_quantization.ipynb",
    "results/benchmark_models.csv",
    "results/quantization_storage.csv",
    "docs/ECG_Analysis_Research_Paper.pdf",
]

errors = []
for item in REQUIRED:
    path = ROOT / item
    if not path.is_file() or path.stat().st_size == 0:
        errors.append(f"missing or empty: {item}")

for path in (ROOT / "notebooks").glob("*.ipynb"):
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid notebook JSON: {path.name}: {exc}")
        continue
    for idx, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") == "code":
            if cell.get("outputs"):
                errors.append(f"notebook output retained: {path.name}, cell {idx}")
            if cell.get("execution_count") is not None:
                errors.append(f"execution count retained: {path.name}, cell {idx}")

for path in ROOT.rglob("*"):
    if path.is_file() and path.suffix.lower() in {".h5", ".keras", ".tflite", ".zip"}:
        errors.append(f"heavy model/archive committed: {path.relative_to(ROOT)}")
    if path.is_file() and path.stat().st_size > 50 * 1024 * 1024:
        errors.append(f"file exceeds 50 MiB: {path.relative_to(ROOT)}")

manifest = ROOT / "results" / "artifact_manifest.csv"
if manifest.is_file():
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 3 or any(len(row.get("sha256", "")) != 64 for row in rows):
        errors.append("artifact manifest is incomplete")

if errors:
    print("Repository validation FAILED")
    for error in errors:
        print(f"- {error}")
    sys.exit(1)

print("Repository validation PASSED")
print(f"Checked {len(list((ROOT / 'notebooks').glob('*.ipynb')))} clean notebooks and heavy-file exclusions.")
