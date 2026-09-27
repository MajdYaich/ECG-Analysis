# Result provenance

The consolidated CSV files in this directory reproduce the validated tables used in the project analysis. They are intentionally small and reviewable.

- PTB-XL record-wise and MIT-BIH A3 native summary files were extracted from the preserved training archives and are retained under `raw_summaries/`.
- The PTB-XL inter-patient archive contains the five saved models and preprocessing artifacts but no single consolidated summary file; its accepted metrics are transcribed from the report.
- The final all-fold quantization archives were not present in the local download directory when this portfolio was assembled. Quantization CSV values are therefore transcribed from the verified consolidated tables used for the research paper, rather than reconstructed from earlier one-fold pilot archives.
- `artifact_manifest.csv` records the hashes of the three preserved training archives. The archives themselves remain private because they contain heavy model files and generated experiment state.

This distinction prevents pilot outputs from being mistaken for the final 75-evaluation study.
