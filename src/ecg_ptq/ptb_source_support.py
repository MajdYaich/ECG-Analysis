"""Prétraitement repris du notebook PTB-XL fourni, version ALL RECORDS."""
import os, ast, gc
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt
from tqdm.auto import tqdm

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
N_CLASSES = 5
LABEL_IDX = {c:i for i,c in enumerate(CLASSES)}
FLATLINE_MIN_PTP_MV = 0.01
N_LOAD = None
DURATION_SEC = 10
FILTER_ORDER = 4
LOWCUT_HZ = 0.5
HIGHCUT_HZ = 40.0

def register_master(key, value):
    pass  # aucune modification des tableaux par le pipeline de quantification

def is_valid_signal(sig, ptp_min=FLATLINE_MIN_PTP_MV):
    if not np.all(np.isfinite(sig)):
        return (False, 'nan_or_inf')
    ptp = sig.max(axis=0) - sig.min(axis=0)
    if np.any(ptp < ptp_min):
        return (False, 'flatline_lead')
    return (True, None)

def apply_per_lead_norm(X, mean, std):
    return ((X - mean) / (std + np.float32(1e-08))).astype(np.float32)

def get_multilabel_target(scp_codes):
    target = np.zeros(N_CLASSES, dtype=np.float32)
    diagnostic_classes = set()
    for code in scp_codes.keys():
        if code not in agg_df.index:
            continue
        diagnostic_class = agg_df.loc[code, 'diagnostic_class']
        if diagnostic_class in LABEL_IDX:
            diagnostic_classes.add(diagnostic_class)
    for c in diagnostic_classes:
        target[LABEL_IDX[c]] = 1.0
    if target.sum() == 0:
        return None
    return target

def load_full_dataset(sampling_rate='lr', n_load=N_LOAD):
    fs = {'lr': 100, 'hr': 500}[sampling_rate]
    filename_col = {'lr': 'filename_lr', 'hr': 'filename_hr'}[sampling_rate]
    signal_len = fs * DURATION_SEC
    bp_b, bp_a = butter(FILTER_ORDER, [LOWCUT_HZ / (fs / 2), HIGHCUT_HZ / (fs / 2)], btype='band')
    source_limit = len(df) if n_load is None else min(int(n_load), len(df))
    X_list, Y_list, PID_list, FOLD_list, ECG_ID_list, DATE_list = ([], [], [], [], [], [])
    stats = {'no_target_label': 0, 'nan_or_inf': 0, 'flatline_lead': 0, 'filtered_transform_invalid': 0, 'load_error': 0}
    print(f"\nScanning {('all' if n_load is None else source_limit)} PTB-XL records @ {fs} Hz...")
    iterator = df.iterrows()
    for ecg_id, row in tqdm(iterator, total=source_limit):
        target = get_multilabel_target(row['scp_codes'])
        if target is None:
            stats['no_target_label'] += 1
            continue
        try:
            sig, _ = wfdb.rdsamp(os.path.join(PTBXL, row[filename_col]))
            raw = sig.astype(np.float32)
            valid, reason = is_valid_signal(raw)
            if not valid:
                stats[reason] += 1
                continue
            filtered = filtfilt(bp_b, bp_a, raw, axis=0).astype(np.float32)
            if not np.all(np.isfinite(filtered)):
                stats['filtered_transform_invalid'] += 1
                continue
            if len(filtered) < signal_len:
                padded = np.zeros((signal_len, filtered.shape[1]), dtype=np.float32)
                padded[:len(filtered)] = filtered
                filtered = padded
            X_list.append(filtered[:signal_len])
            Y_list.append(target)
            PID_list.append(int(row['patient_id']))
            FOLD_list.append(int(row['strat_fold']) if HAS_STRAT_FOLD else -1)
            ECG_ID_list.append(int(ecg_id))
            DATE_list.append(pd.to_datetime(row.get('recording_date'), errors='coerce'))
        except Exception:
            stats['load_error'] += 1
            continue
        if n_load is not None and len(Y_list) >= int(n_load):
            break
    X = np.asarray(X_list, dtype=np.float32)
    Y = np.asarray(Y_list, dtype=np.float32)
    patient_ids = np.asarray(PID_list, dtype=np.int64)
    official_folds = np.asarray(FOLD_list, dtype=np.int64)
    ecg_ids = np.asarray(ECG_ID_list, dtype=np.int64)
    dates = np.asarray(DATE_list, dtype='datetime64[ns]')
    del X_list, Y_list, PID_list, FOLD_list, ECG_ID_list, DATE_list
    gc.collect()
    register_master(f'X_{sampling_rate}_full_filtered', X)
    register_master(f'Y_{sampling_rate}_full', Y)
    print('\nFULL DATASET SUMMARY')
    print('Retained ECGs :', len(Y))
    print('Patients      :', len(np.unique(patient_ids)))
    print('X shape       :', X.shape)
    for class_idx, class_name in enumerate(CLASSES):
        positives = int(Y[:, class_idx].sum())
        print(f'{class_name:5s}: {positives:6d} ({100 * positives / max(len(Y), 1):5.1f}%)')
    print('Filtering/QC  :', stats)
    return {'sampling_rate': sampling_rate, 'fs': fs, 'signal_len': signal_len, 'X': X, 'Y': Y, 'pid': patient_ids, 'official_folds': official_folds, 'ecg_ids': ecg_ids, 'dates': dates, 'qc': stats}

def fit_stats_from_indices(master, idx, chunk=512):
    idx = np.asarray(idx, dtype=np.int64)
    n_total = 0
    sum_x = np.zeros(master.shape[-1], dtype=np.float64)
    for start in range(0, len(idx), chunk):
        block = master[idx[start:start + chunk]].astype(np.float64)
        sum_x += block.sum(axis=(0, 1))
        n_total += block.shape[0] * block.shape[1]
    mean = sum_x / max(n_total, 1)
    sum_sq = np.zeros(master.shape[-1], dtype=np.float64)
    for start in range(0, len(idx), chunk):
        block = master[idx[start:start + chunk]].astype(np.float64)
        sum_sq += np.square(block - mean).sum(axis=(0, 1))
    std = np.sqrt(np.maximum(sum_sq / max(n_total, 1), 0.0))
    return (mean.astype(np.float32).reshape(1, 1, -1), std.astype(np.float32).reshape(1, 1, -1))

def load_data(path):
    global PTBXL, agg_df, df, HAS_STRAT_FOLD
    PTBXL = path
    agg_df = pd.read_csv(os.path.join(path, 'scp_statements.csv'), index_col=0)
    agg_df = agg_df[agg_df['diagnostic'] == 1].copy()
    df = pd.read_csv(os.path.join(path, 'ptbxl_database.csv'), index_col='ecg_id')
    df.scp_codes = df.scp_codes.apply(ast.literal_eval)
    HAS_STRAT_FOLD = 'strat_fold' in df.columns
    return load_full_dataset('lr', n_load=None)
