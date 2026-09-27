# Datasets

## PTB-XL

PTB-XL is obtained from PhysioNet: <https://physionet.org/content/ptb-xl/1.0.3/>. The repository uses the database metadata and ECG signals to form five diagnostic superclasses. Follow the dataset page for its licence and citation instructions.

## MIT-BIH Arrhythmia Database

MIT-BIH is obtained from PhysioNet: <https://physionet.org/content/mitdb/1.0.0/>. Beat annotations are mapped to the five AAMI-style groups N, S, V, F and Q in the experiment code. Follow the dataset page for its licence and citation instructions.

## Repository policy

No raw ECG, patient metadata or redistributed dataset files are committed. `.gitignore` excludes common PhysioNet extensions and data directories. Reproduction requires users to obtain the databases from the original provider.
