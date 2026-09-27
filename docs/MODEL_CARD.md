# ECGformer model card

## Intended use

This model family supports research on ECG representation learning, patient-aware evaluation and embedded inference constraints. The repository is suitable for methodological reproduction, education and engineering assessment.

## Out-of-scope use

The models must not be used for autonomous diagnosis, treatment decisions, patient triage or clinical monitoring. No prospective clinical validation, regulatory assessment or target-device verification has been performed.

## Inputs and outputs

- PTB-XL: multi-lead recording input with five diagnostic superclass outputs.
- MIT-BIH: beat-centred ECG context plus R-R-derived features with five beat-class outputs.

Exact shapes and preprocessing parameters are defined in the experiment notebooks and saved fold artifacts.

## Evaluation

The model was evaluated with record-wise and patient-wise protocols. The large MIT-BIH gap between these protocols is a material limitation. Macro-F1 is the headline metric because it weights minority classes equally, but class-level metrics must be reviewed before any deployment decision.

## Quantization

FP16 and dynamic INT8 retained accuracy in the selected experiments. Strict and mixed INT8 were unstable for one MIT-BIH fold. Kaggle CPU latency is not a substitute for target-device benchmarking.

## Ethical and technical limitations

Public datasets may not represent current clinical populations, devices or acquisition environments. Class imbalance, annotation uncertainty and demographic coverage can affect generalization. Deployment requires external validation, calibration monitoring, privacy controls and human clinical oversight.
