# Methodology

## Study design

The work progressed from an exploratory benchmark to controlled ECGformer studies and finally to post-training quantization. PTB-XL was treated as a five-class, multi-label recording classification problem. MIT-BIH was treated as a five-class beat classification problem using the N, S, V, F and Q groups.

## Signal processing

The validated pipelines load the public PhysioNet records, check signal integrity, apply band-limited filtering and normalize with statistics learned from training data. Preprocessing parameters are stored with each fold so the same transformation can be applied during evaluation and TFLite conversion.

## Evaluation protocols

Two split families are retained because they answer different questions:

1. **Record-wise or intra-patient evaluation** measures discrimination when patient identities can occur across partitions. It is useful for comparison with common beat-level studies but can overestimate generalization.
2. **Inter-patient evaluation** keeps patients disjoint across training, validation and test partitions. It provides a more credible estimate for unseen patients.

Metrics are reported as out-of-fold Macro-F1 with class-level precision, recall and F1 where available. Macro averaging gives each diagnostic class equal importance and exposes failure on minority classes.

## ECGformer

The model transforms the ECG sequence into compact patches, applies learned positional information and transformer encoders, pools the sequence representation, and combines it with R-R interval features for classification. The compact token sequence was selected to limit attention cost while preserving temporal context.

## Post-training quantization

Each best fold checkpoint was restored without retraining. The study exported five TensorFlow Lite variants: FP32, FP16, dynamic INT8, mixed INT8 and strict INT8. Representative calibration samples came only from training partitions. Every conversion was followed by fingerprint checks, shape checks, inference on the same held-out indices, model-size measurement and single-sample CPU timing.

Across three experiments, five folds and five formats, this produced 75 evaluated model variants. Accuracy retention and storage reduction were the principal selection criteria; Kaggle timing was treated as preliminary evidence only.
