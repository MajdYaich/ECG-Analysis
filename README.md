<p align="center">
  <img src="assets/portfolio_banner.png" alt="Deep Learning-Based ECG Analysis for Embedded Applications" width="100%">
</p>

# Deep Learning-Based ECG Analysis for Embedded Applications

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![TFLite](https://img.shields.io/badge/TensorFlow%20Lite-PTQ-FF6F00)](https://ai.google.dev/edge/litert)
[![Status](https://img.shields.io/badge/status-validated%20internship%20study-18A999)](#reproducibility)
[![License](https://img.shields.io/badge/license-academic%20portfolio-lightgrey)](LICENSE)

This repository documents an end-to-end ECG classification study conducted at **CES Lab** and submitted to **ENET'COM**. It covers corrected model benchmarking, patient-aware validation, an ECGformer implementation for PTB-XL and MIT-BIH, and post-training TensorFlow Lite quantization for future embedded deployment.

The central finding is methodological: a high score is meaningful only when the split protocol prevents patient overlap. On MIT-BIH, the selected A3 model reached **93.43% Macro-F1** with an intra-patient split but only **49.22%** under inter-patient evaluation. Quantization then reduced storage substantially while FP16 and dynamic INT8 preserved FP32 accuracy.

## Project contributions

- Corrected and compared six deep learning baselines for ECG classification.
- Implemented reproducible record-wise and patient-wise evaluation protocols.
- Evaluated ECGformer on PTB-XL and nine MIT-BIH configurations.
- Preserved best checkpoints and preprocessing metadata for five-fold experiments.
- Ran **75 post-training quantization evaluations** across three validated experiments and five TFLite formats.
- Audited model size, Macro-F1 retention, CPU latency and artifact integrity.
- Defined a Raspberry Pi validation protocol as the next deployment step.

## Key results

| Experiment | Protocol | Main result |
|---|---|---:|
| PTB-XL ECGformer | Official inter-patient | **70.46% Macro-F1** |
| PTB-XL ECGformer | Record-wise out-of-fold | **70.21% Macro-F1** |
| MIT-BIH ECGformer A3 | Intra-patient | **93.43% Macro-F1** |
| MIT-BIH ECGformer B1 | Inter-patient | **54.43% Macro-F1** |
| PTB-XL dynamic INT8 | Post-training quantization | **65.93% smaller** |
| MIT-BIH dynamic INT8 | Post-training quantization | **58.64% smaller** |

Dynamic INT8 remained within **0.06 percentage points** of FP32 pooled Macro-F1 on both PTB-XL protocols and within **0.01 points** on MIT-BIH. Static integer variants were not consistently reliable: the MIT-BIH fold-5 score dropped from 94.24% to 37.23%, so those exports are documented as a failure case rather than presented as deployment-ready.

<p align="center">
  <img src="results/figures/mitbih_protocol_gap.png" alt="MIT-BIH split comparison" width="82%">
</p>

## Why the split protocol matters

ECG recordings from the same patient share morphology and acquisition characteristics. If beats from one patient occur in both training and test sets, a model may partially recognize the patient rather than generalize to unseen people. This repository therefore keeps record-wise results for comparison while treating patient-wise evaluation as the stronger estimate of real-world generalization.

## Workflow

```mermaid
flowchart LR
    A[PTB-XL and MIT-BIH] --> B[Signal cleaning and normalization]
    B --> C[Record-wise or patient-wise split]
    C --> D[ECGformer training]
    D --> E[Best checkpoint per fold]
    E --> F[TFLite post-training quantization]
    F --> G[Accuracy, size and CPU latency audit]
    G --> H[Raspberry Pi validation protocol]
```

## Repository map

```text
notebooks/        Clean, output-free Kaggle experiments
src/ecg_ptq/      Reusable post-training quantization utilities
results/          Consolidated CSV tables, figures and artifact hashes
scripts/          Figure generation and repository validation
docs/             Methodology, results, reproducibility notes and research paper
assets/           Portfolio artwork
```

## Quick start

```bash
git clone <repository-url>
cd ECGformer-Embedded-Portfolio
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_figures.py
python scripts/validate_repository.py
```

The training notebooks are designed for Kaggle because the experiments require the public datasets and benefit from GPU acceleration. Attach the datasets and the required private checkpoint archive, check the configuration block, then run only the intended notebook.

## Reproducibility

- Notebook outputs and execution counts were removed to keep Git history reviewable.
- Raw ECG data, trained weights, TFLite binaries and ZIP archives are excluded.
- `results/artifact_manifest.csv` records SHA-256 hashes for the three validated training archives.
- Curated result tables are transcribed from the final verified report; small native summaries are retained under `results/raw_summaries/`.
- The IEEE-format research paper is available at [`docs/ECG_Analysis_Research_Paper.pdf`](docs/ECG_Analysis_Research_Paper.pdf).

Detailed instructions are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), and result provenance is described in [`results/PROVENANCE.md`](results/PROVENANCE.md).

## Datasets

- [PTB-XL, version 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
- [MIT-BIH Arrhythmia Database, version 1.0.0](https://physionet.org/content/mitdb/1.0.0/)

The datasets are not redistributed. Users must obtain them from PhysioNet and comply with their terms and citation requirements.

## Scope and limitations

This is a research and engineering portfolio, not a medical device. Results do not establish clinical safety or diagnostic performance. The exploratory six-model benchmark includes architectures with different input configurations and should not be interpreted as a perfectly controlled leaderboard. Kaggle CPU timing did not demonstrate a consistent quantized speedup, so real-device latency, memory and energy measurements remain necessary.

The preferred next target is Raspberry Pi because it supports the TensorFlow Lite runtime and makes it possible to measure end-to-end latency and memory before considering tighter microcontroller constraints.

## Attribution

The supervisors supplied the initial model code and technical direction. **Majd Yaich** corrected and extended the pipelines, performed the benchmarking and split studies, implemented and evaluated ECGformer experiments, recovered and verified artifacts, carried out the quantization study, and consolidated the analysis and documentation.

Supervision: **Omar Cheikhrouhou** and **Aymen Abid**. Research environment: **CES Lab**. Academic institution: **ENET'COM, University of Sfax**.

## Citation and contact

See [`CITATION.cff`](CITATION.cff) for citation metadata.

**Majd Yaich** — Engineering student, ENET'COM<br>
Email: [majdyaich@yahoo.com](mailto:majdyaich@yahoo.com)
