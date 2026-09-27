# Reproducibility guide

## Environment

The final quantization runs used Python 3.12 and TensorFlow 2.20 on Kaggle. Create a fresh environment and install `requirements.txt`. GPU acceleration is recommended for training; post-training conversion and validation can run on CPU.

## Data preparation

1. Download PTB-XL 1.0.3 and MIT-BIH 1.0.0 from PhysioNet or attach the corresponding Kaggle datasets.
2. Do not copy raw ECG records into this repository.
3. Check the configuration section at the beginning of the selected notebook. Dataset discovery is automatic when exactly one compatible directory is attached; otherwise provide the explicit data root.

## Training

- Run `01_ptbxl_record_wise_training.ipynb` for the record-wise PTB-XL experiment.
- Run `02_ptbxl_inter_patient_training.ipynb` for the official patient split.
- Run `03_mitbih_a3_training.ipynb` for the selected A3 intra-patient experiment.

Each notebook saves best weights, a restorable model, preprocessing metadata, split indices, metrics and an archive. Download the archive before ending the Kaggle session.

## Quantization

1. Attach the corresponding training archive as a private Kaggle input.
2. Attach the required PhysioNet dataset.
3. Open `04_post_training_quantization.ipynb`.
4. Execute only the section matching the archive: PTB-XL record-wise, PTB-XL inter-patient or MIT-BIH A3.
5. Download the result ZIP before ending the session.

The quantization pipeline does not retrain the network. It validates archive fingerprints, restores each fold, calibrates integer variants on training samples only, evaluates all variants on the same held-out indices and records model size and CPU latency.

## Artifact verification

The three original training archives are excluded from Git. Their exact filenames, byte sizes and SHA-256 hashes are stored in `results/artifact_manifest.csv`. Verify a local archive before use:

```python
from hashlib import sha256
from pathlib import Path

path = Path("archive.zip")
digest = sha256(path.read_bytes()).hexdigest()
print(path.name, digest)
```

## Expected variation

Minor latency differences are expected across operating systems, TensorFlow Lite builds and CPU thread settings. Reproduced accuracy should be compared using the same split indices, preprocessing archive and metric definitions. A different split is a new experiment, not a direct reproduction.
