"""Adaptateurs des sauvegardes produites par les notebooks fournis."""
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .quantization_core import (aggregate_test_oof, check_splits, file_hash,
                               run_fold, write_json)


def unique_path(paths, description):
    paths = sorted(set(Path(p).resolve() for p in paths))
    if len(paths) != 1:
        raise FileNotFoundError(f'{description} : {len(paths)} candidats. '
                                f'Renseignez le chemin dans la configuration. Candidats : {paths[:15]}')
    return paths[0]


def locate(pattern, search_roots):
    return [p for root in search_roots if Path(root).exists() for p in Path(root).rglob(pattern)]


def audit_weights(search_roots=('/kaggle/working', '/kaggle/input')):
    rows = []
    for pattern in ('*.keras', '*.weights.h5', '*preprocessing.npz', 'cv_summary.json', 'suite_manifest.json'):
        for p in locate(pattern, search_roots):
            rows.append({'type': pattern, 'path': str(p), 'MB': round(p.stat().st_size / 1024**2, 3)})
    frame = pd.DataFrame(rows)
    if len(frame):
        print(frame.to_string(index=False))
    else:
        print('Aucun poids trouvé. Les sorties texte/images du .ipynb ne contiennent pas les poids.')
    return frame


def run_ptb(protocol, source_root, data_root, output_root, folds, split, variants,
            calibration_n=512, threads=2):
    import ptb_source_support as s
    if protocol not in ('intra_patient_all_records', 'inter_patient_all'):
        raise ValueError('Cet adaptateur est destiné à la dernière version PTB-XL ALL RECORDS 5-fold.')
    if split not in ('validation', 'test'):
        raise ValueError(split)
    roots = ('/kaggle/input', '/kaggle/working')
    summary_name = f'ecgformer_{protocol}_5fold_final_summary.json'
    if source_root is None:
        source_root = unique_path(locate(summary_name, roots), summary_name).parent
    source_root = Path(source_root)
    summary = json.loads((source_root / summary_name).read_text())
    if summary.get('protocol') != protocol:
        raise ValueError('Le résumé ne correspond pas au protocole demandé')
    model_dir = source_root / 'ecgformer_final_5fold_models'
    prep_dir = source_root / 'ecgformer_final_5fold_artifacts'
    # Vérification AVANT de charger les 21 429 ECG : ne pas réentraîner silencieusement.
    for fold in folds:
        for p in (model_dir / f'ecgformer_{protocol}_fold_{fold}.keras', prep_dir / f'fold_{fold}_preprocessing.npz'):
            if not p.is_file():
                raise FileNotFoundError(f'Fichier entraîné manquant : {p}')
    old_path = source_root / f'ecgformer_{protocol}_5fold_oof_predictions.npz'
    if not old_path.is_file():
        raise FileNotFoundError(f'Archive OOF requise pour vérifier les identités : {old_path}')
    if data_root is None:
        data_root = unique_path(locate('ptbxl_database.csv', roots), 'Base PTB-XL').parent
    data = s.load_data(str(data_root))
    if data['qc']['load_error'] or data['qc']['filtered_transform_invalid']:
        raise ValueError(f"Erreur de rechargement des données : {data['qc']}")
    x, y, patients = data['X'], data['Y'], data['pid']
    with np.load(old_path, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
    cohort = old['cohort_indices']
    if not np.array_equal(cohort, np.arange(len(y))):
        raise ValueError('Le jeu rechargé ne correspond pas au protocole ALL RECORDS sauvegardé')
    for a, b, name in ((data['ecg_ids'], old['ecg_ids'], 'ECG IDs'),
                       (patients, old['patient_ids'], 'patients'), (y, old['y_true'], 'labels')):
        if not np.array_equal(a, b):
            raise ValueError(f'Ordre/version du dataset incompatible : {name}')
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for fold in folds:
        print(f'\nPTB-XL {protocol} — pli {fold}, {split}', flush=True)
        tf.keras.backend.clear_session()
        model_path = model_dir / f'ecgformer_{protocol}_fold_{fold}.keras'
        prep_path = prep_dir / f'fold_{fold}_preprocessing.npz'
        with np.load(prep_path, allow_pickle=False) as z:
            parts = {'train': z['train_indices'], 'validation': z['validation_indices'], 'test': z['test_indices']}
            mean, std, thresholds = z['mean'], z['std'], z['thresholds']
        check_splits(parts, len(y), patients, inter=protocol == 'inter_patient_all')
        if not np.array_equal(np.sort(parts['test']), np.flatnonzero(old['folds'] == fold - 1)):
            raise ValueError('Partitions incompatibles avec l’archive OOF; artefacts intra/inter éventuellement écrasés')
        restored_mean, restored_std = s.fit_stats_from_indices(x, parts['train'])
        if not (np.allclose(restored_mean, mean, atol=1e-6, rtol=1e-5) and
                np.allclose(restored_std, std, atol=1e-6, rtol=1e-5)):
            raise ValueError('Normalisation sauvegardée incompatible avec le TRAIN rechargé')
        def getter_for(indices):
            def get(local):
                return [s.apply_per_lead_norm(x[indices[local]], mean, std)]
            return get
        tf.keras.mixed_precision.set_global_policy('float32')
        model = tf.keras.models.load_model(model_path, compile=False)
        if len(model.inputs) != 1 or model.output_shape[-1] != 5:
            raise ValueError('Modèle PTB-XL inattendu')
        selected = parts[split]
        validation_reference = None
        val_path = source_root/'checkpoints'/f'fold_{fold}'/'validation_predictions.npz'
        if split == 'validation' and val_path.exists():
            with np.load(val_path, allow_pickle=False) as v:
                if not np.array_equal(v['indices'], selected) or not np.array_equal(v['y'], y[selected]):
                    raise ValueError('Anciennes prédictions validation PTB incompatibles')
                validation_reference = v['probabilities']
        frame = run_fold(
            model, getter_for(parts['train']), y[parts['train']], patients[parts['train']],
            getter_for(selected), y[selected], s.CLASSES, output_root / f'fold_{fold}',
            data['ecg_ids'][selected], patients[selected], thresholds=thresholds,
            variants=variants, calibration_n=calibration_n, threads=threads,
            seed=42 + fold, saved_probabilities=(old['probabilities'][selected] if split == 'test' else validation_reference),
            saved_max_tolerance=1e-4,
            metadata={'dataset': 'PTB-XL', 'protocol': protocol, 'fold': fold, 'evaluation_split': split,
                      'checkpoint': str(model_path), 'checkpoint_sha256': file_hash(model_path),
                      'preprocessing_sha256': file_hash(prep_path),
                      'train_global_indices': parts['train'],
                      'checkpoint_historical_predictions_checked': split == 'test' or validation_reference is not None})
        frame['fold'] = fold
        all_rows.append(frame)
        pd.concat(all_rows).to_csv(output_root / 'all_folds_comparison.csv', index=False)
        # Conserver les seuils et la normalisation avec le modèle exporté.
        np.savez_compressed(output_root / f'fold_{fold}' / 'preprocessing.npz',
                            mean=mean, std=std, thresholds=thresholds, **parts)
        del model
        gc.collect()
    if split == 'test':
        aggregate_test_oof(output_root, s.CLASSES)
    return pd.concat(all_rows)


def run_mit(source_root, data_root, cache_root, output_root, folds, split, variants,
            calibration_n=512, threads=2):
    import mit_source_support as s
    if split not in ('validation', 'test'):
        raise ValueError(split)
    name = 'A3_contexte_9_battements'
    roots = ('/kaggle/input', '/kaggle/working')
    if source_root is None:
        candidates = [p for p in locate('cv_summary.json', roots) if p.parent.name == name]
        source_root = unique_path(candidates, 'Résumé MIT-BIH A3 intra').parent
    source_root = Path(source_root)  # dossier B1, pas racine de toute la suite
    summary = json.loads((source_root / 'cv_summary.json').read_text())
    if summary['protocol'] != 'intra_patient_stratified_record_5fold' or summary['experiment']['name'] != name:
        raise ValueError('Cet adaptateur accepte uniquement MIT-BIH A3 intra-patient')
    if data_root is None:
        candidates = [p.parent for p in locate('100.hea', roots) if (p.parent / '100.atr').exists()]
        data_root = unique_path(candidates, 'Données brutes MIT-BIH')
    run_values = dict(summary['run'])
    run_values.update(data_dir=str(data_root), cache_dir=str(cache_root), require_cuda=False, mixed_precision=False)
    run = s.RunConfig(**run_values)
    cfg = s.ModelConfig(**summary['experiment'])
    for fold in folds:
        for filename in ('best.weights.h5', 'split_indices.npz', 'robust_scaler.npz', 'test_predictions.npz'):
            p = source_root / f'fold_{fold}' / filename
            if not p.is_file():
                raise FileNotFoundError(f'Fichier entraîné manquant : {p}')
    # Réutilise exactement le chargement/filtrage/extraction du notebook source.
    x, raw, y, records, ordinal = s.load_records(s.MIT_RECORDS, run)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for fold in folds:
        print(f'\nMIT-BIH A3 intra — pli {fold}, {split}', flush=True)
        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy('float32')
        folder = source_root / f'fold_{fold}'
        with np.load(folder / 'split_indices.npz', allow_pickle=False) as z:
            parts = {k: z[k] for k in ('train', 'validation', 'test')}
        check_splits(parts, len(y))
        with np.load(folder / 'test_predictions.npz', allow_pickle=False) as z:
            previous = {k: z[k] for k in z.files}
        for a, b, label in ((parts['test'], previous['global_indices'], 'indices'),
                             (y[parts['test']], previous['y'], 'labels'),
                             (records[parts['test']].astype(str), previous['records'].astype(str), 'records'),
                             (ordinal[parts['test']], previous['ordinal'], 'positions')):
            if not np.array_equal(a, b):
                raise ValueError(f'Données rechargées incompatibles avec le checkpoint : {label}')
        feature_count = s.FULL_FEATURE_COUNT if cfg.use_rr_extended else s.BASE_FEATURE_COUNT
        with np.load(folder / 'robust_scaler.npz', allow_pickle=False) as z:
            center, scale = z['center'], z['scale']
        restored = s.RobustScaler(quantile_range=(10, 90)).fit(raw[parts['train'], :feature_count])
        if not (np.allclose(center, restored.center_) and np.allclose(scale, restored.scale_)):
            raise ValueError('RobustScaler ne correspond pas au TRAIN rechargé')
        size = cfg.context_size if cfg.use_context else 1
        def getter_for(indices):
            context = s.make_context_indices(records[indices], size)
            def get(local):
                global_context = indices[context[local]]
                return [x[global_context], ((raw[global_context, :feature_count] - center) / scale).astype(np.float32)]
            return get
        full_model = s.build_model(run, cfg, feature_count, len(np.unique(records[parts['train']])))
        weights = folder / 'best.weights.h5'
        full_model.load_weights(weights)
        # La branche adversariale n'est utile qu'à l'entraînement.
        logits = full_model.get_layer('class_output').output
        probabilities = tf.keras.layers.Softmax(dtype='float32', name='deployment_probabilities')(logits)
        model = tf.keras.Model(full_model.inputs, probabilities)
        selected = parts[split]
        validation_reference = None
        val_path = folder/'best_validation_predictions.npz'
        if split == 'validation' and val_path.exists():
            with np.load(val_path, allow_pickle=False) as v:
                if not np.array_equal(v['y'], y[selected]):
                    raise ValueError('Anciennes prédictions validation MIT incompatibles')
                validation_reference = v['probabilities']
        frame = run_fold(
            model, getter_for(parts['train']), y[parts['train']], records[parts['train']],
            getter_for(selected), y[selected], list(s.CLASSES), output_root / f'fold_{fold}',
            selected, records[selected], variants=variants, calibration_n=calibration_n,
            threads=threads, seed=42 + fold,
            saved_probabilities=previous['probability'] if split == 'test' else validation_reference,
            metadata={'dataset': 'MIT-BIH', 'protocol': summary['protocol'], 'variant': name,
                      'fold': fold, 'evaluation_split': split, 'checkpoint': str(weights),
                      'checkpoint_sha256': file_hash(weights), 'source_training_mixed_precision': summary['run'].get('mixed_precision'),
                      'inference_rebuilt_float32': True, 'context': 'isolé dans chaque partition, identique au notebook source',
                      'checkpoint_historical_predictions_checked': split == 'test' or validation_reference is not None,
                      'train_global_indices': parts['train']})
        frame['fold'] = fold
        all_rows.append(frame)
        pd.concat(all_rows).to_csv(output_root / 'all_folds_comparison.csv', index=False)
        np.savez_compressed(output_root / f'fold_{fold}' / 'preprocessing.npz', center=center, scale=scale, **parts)
        write_json(output_root / f'fold_{fold}' / 'architecture.json', {'run': run_values, 'model': summary['experiment']})
        del model, full_model
        gc.collect()
    if split == 'test':
        aggregate_test_oof(output_root, list(s.CLASSES))
    return pd.concat(all_rows)
