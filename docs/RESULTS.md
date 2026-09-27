# Results and interpretation

## Corrected benchmark

The corrected exploratory benchmark placed the RNN1D BiLSTM first at 0.733 Macro-F1, followed by xResNet1D at 0.726 and CNN1D at 0.723. Model size changes the engineering conclusion: xResNet1D required roughly 15 MiB in FP32, whereas the leading BiLSTM and CNN1D estimates remained below 1 MiB. Because the benchmark candidates did not all share an identical input representation, the table supports architecture screening rather than a definitive ranking.

![Corrected benchmark](../results/figures/benchmark_macro_f1.png)

## PTB-XL

The official patient-disjoint ECGformer experiment reached 0.7046 Macro-F1. The record-wise out-of-fold result was 0.7021. Their close aggregate scores show that PTB-XL did not exhibit the very large protocol gap observed on MIT-BIH, although the patient-wise result remains the stronger evidence.

![PTB-XL protocols](../results/figures/ptbxl_protocol_comparison.png)

## MIT-BIH

The selected A3 intra-patient configuration reached 93.43% Macro-F1. Under patient-disjoint evaluation, B1 obtained the best aggregate Macro-F1 at 54.43%, while the F class was not detected. The 38.5 to 50.6 percentage-point gaps across configurations demonstrate that beat-level random splitting can hide a severe unseen-patient generalization problem.

![MIT-BIH protocol gap](../results/figures/mitbih_protocol_gap.png)

## Quantization

FP16 and dynamic INT8 preserved FP32 Macro-F1 across all three selected experiments. Dynamic INT8 offered the best storage reduction: 65.93% for PTB-XL and 58.64% for MIT-BIH. Static integer conversion reduced size but was unstable on MIT-BIH; one fold collapsed from 94.24% to 37.23% Macro-F1. This failure prevents recommending strict INT8 without a revised representative dataset and layer-level calibration analysis.

![Accuracy retention](../results/figures/quantization_macro_f1.png)

![Storage reduction](../results/figures/quantization_storage.png)

Kaggle CPU measurements did not show a consistent latency advantage for quantized variants. The deployment decision therefore requires measurements on the target Raspberry Pi, including cold and warm latency, resident memory, model loading time and energy per inference.
