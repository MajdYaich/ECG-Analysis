"""PTQ ECGformer : export, vérification, métriques et benchmark CPU batch=1.
Calibration TRAIN uniquement. Aucun entraînement et aucun réglage sur TEST.
"""
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (f1_score, precision_recall_fscore_support,
                             average_precision_score, roc_auc_score)


def write_json(path, obj):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    Path(path).write_text(json.dumps(clean(obj), indent=2, ensure_ascii=False), encoding='utf-8')


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check_splits(parts, n, patients=None, inter=False):
    values = []
    for name in ('train', 'validation', 'test'):
        a = np.asarray(parts[name])
        if a.ndim != 1 or a.dtype.kind not in 'iu' or not len(a):
            raise ValueError(f'Indices {name} invalides')
        if a.min() < 0 or a.max() >= n or len(np.unique(a)) != len(a):
            raise ValueError(f'Indices {name} hors limites ou répétés')
        values.append(set(a.tolist()))
    if any(values[i] & values[j] for i in range(3) for j in range(i)):
        raise ValueError('Chevauchement des exemples entre partitions')
    if inter:
        if patients is None:
            raise ValueError('Identifiants patients requis en inter-patient')
        groups = [set(np.asarray(patients)[parts[k]].tolist()) for k in ('train', 'validation', 'test')]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError('Le checkpoint annoncé inter-patient a des patients partagés')


def calibration_indices(y, groups, count=512, seed=42):
    """Échantillon TRAIN naturel, avec couverture minimale classes/patients."""
    y, groups = np.asarray(y), np.asarray(groups)
    rng = np.random.default_rng(seed)
    binary = y if y.ndim == 2 else np.eye(int(y.max()) + 1, dtype=int)[y]
    selected = set()
    for k in range(binary.shape[1]):
        candidates = np.flatnonzero(binary[:, k] > 0)
        if len(candidates):
            selected.add(int(rng.choice(candidates)))
    for g in rng.permutation(np.unique(groups)):
        if len(selected) >= min(count // 2, len(y)):
            break
        selected.add(int(rng.choice(np.flatnonzero(groups == g))))
    remaining = np.setdiff1d(np.arange(len(y)), list(selected))
    needed = min(count, len(y)) - len(selected)
    if needed < 0:
        raise ValueError('Calibration trop petite pour couvrir les classes')
    selected.update(rng.choice(remaining, needed, replace=False).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def predictions(p, thresholds):
    return (p >= np.asarray(thresholds)[None, :]).astype(int) if thresholds is not None else p.argmax(axis=1)


def metrics(y, p, classes, thresholds=None, pred=None):
    y, p = np.asarray(y), np.asarray(p)
    if p.shape != (len(y), len(classes)) or not np.isfinite(p).all():
        raise ValueError('Forme ou valeurs des probabilités invalides')
    if p.min() < -1e-4 or p.max() > 1.0001:
        raise ValueError('La sortie attendue est une probabilité, pas des logits')
    if y.ndim == 1 and not np.allclose(p.sum(axis=1), 1, atol=0.03):
        raise ValueError('Somme des probabilités multiclasse invalide')
    pred = predictions(p, thresholds) if pred is None else pred
    labels = list(range(len(classes))) if y.ndim == 1 else None
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    binary = np.eye(len(classes), dtype=int)[y] if y.ndim == 1 else y
    result = {'macro_f1': float(np.mean(f1)), 'micro_f1': float(f1_score(y, pred, average='micro')), 'n': len(y)}
    aps, aucs = [], []
    for k, name in enumerate(classes):
        valid = len(np.unique(binary[:, k])) == 2
        ap = float(average_precision_score(binary[:, k], p[:, k])) if valid else float('nan')
        auc = float(roc_auc_score(binary[:, k], p[:, k])) if valid else float('nan')
        aps.append(ap); aucs.append(auc)
        result.update({f'f1_{name}': float(f1[k]), f'recall_{name}': float(recall[k]),
                       f'precision_{name}': float(precision[k]), f'support_{name}': int(support[k]),
                       f'auprc_{name}': ap, f'auroc_{name}': auc})
    result['macro_auprc'] = float(np.nanmean(aps))
    result['macro_auroc'] = float(np.nanmean(aucs))
    return result


def freeze_inference(model, output):
    # Ne pas sérialiser le graphe d'objets Keras : évite _DictWrapper sous Python 3.12.
    # Cette API interne est utilisée uniquement pour figer les variables du graphe.
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    specs = [tf.TensorSpec([1] + list(t.shape[1:]), tf.float32, name=f'x{i}')
             for i, t in enumerate(model.inputs)]
    @tf.function(input_signature=specs, autograph=False)
    def serve(*xs):
        p = model(xs[0] if len(xs) == 1 else list(xs), training=False)
        return tf.identity(tf.cast(p, tf.float32), name='probabilities')
    concrete = serve.get_concrete_function()
    frozen = convert_variables_to_constants_v2(concrete, lower_control_flow=False)
    if frozen.variables or any(t.dtype == tf.resource for t in frozen.inputs):
        raise RuntimeError('Le graphe gelé contient encore des variables/ressources')
    if len(frozen.inputs) != len(model.inputs) or len(frozen.outputs) != 1:
        raise RuntimeError('Entrées/sorties inattendues après gel du graphe')
    expected = [f'x{i}' for i in range(len(model.inputs))]
    names = [t.name.split(':')[0] for t in frozen.inputs]
    if names != expected:
        raise RuntimeError(f'Ordre des entrées gelées inattendu : {names}')
    Path(output, 'inference_frozen.pb').write_bytes(frozen.graph.as_graph_def().SerializeToString())
    write_json(Path(output, 'frozen_io.json'), {
        'input_names': [t.name for t in frozen.inputs],
        'output_names': [t.name for t in frozen.outputs],
        'export_method': 'frozen_concrete_function_without_saved_model_serialization'})
    return frozen


def keras_predict(model, get_batch, n, batch=128):
    chunks = []
    for start in range(0, n, batch):
        xs = get_batch(np.arange(start, min(start + batch, n)))
        p = model(xs[0] if len(xs) == 1 else xs, training=False)
        chunks.append(np.asarray(p, dtype=np.float32))
    return np.concatenate(chunks)


def convert(frozen, kind, representative):
    # Aucun objet trackable Keras n'est transmis au convertisseur.
    c = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if kind != 'fp32':
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    if kind == 'fp16':
        c.target_spec.supported_types = [tf.float16]
    if kind in ('int8_mixed', 'int8_strict'):
        c.representative_dataset = representative
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if kind == 'int8_mixed':
            c.target_spec.supported_ops += [tf.lite.OpsSet.TFLITE_BUILTINS]
        else:
            c.inference_input_type = tf.int8
            c.inference_output_type = tf.int8
    if kind not in ('fp32', 'fp16', 'int8_dynamic', 'int8_mixed', 'int8_strict'):
        raise ValueError(kind)
    return c.convert()


def quantize_array(x, detail):
    dtype = np.dtype(detail['dtype'])
    if dtype.kind == 'f':
        return np.asarray(x, dtype=dtype)
    q = detail['quantization_parameters']
    if len(q['scales']) != 1 or q['scales'][0] <= 0:
        raise ValueError('Quantification entrée non prise en charge')
    limits = np.iinfo(dtype)
    return np.clip(np.rint(x / q['scales'][0] + q['zero_points'][0]), limits.min, limits.max).astype(dtype)


class LiteRunner:
    def __init__(self, path, threads):
        self.interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=threads)
        self.interpreter.allocate_tensors()
        details = self.interpreter.get_input_details()
        self.inputs = {}
        for i in range(len(details)):
            expected = f'x{i}'
            matches = [d for d in details if d['name'].split(':')[0] == expected]
            if len(matches) != 1:
                raise ValueError(f'Entrée {expected} absente/ambiguë : {[d["name"] for d in details]}')
            self.inputs[expected] = matches[0]
        outputs = self.interpreter.get_output_details()
        if len(outputs) != 1:
            raise ValueError('Une seule sortie probabiliste est attendue')
        self.output = outputs[0]

    def run(self, **packed):
        if set(packed) != set(self.inputs):
            raise ValueError('Clés des entrées incorrectes')
        for name, value in packed.items():
            self.interpreter.set_tensor(self.inputs[name]['index'], value)
        self.interpreter.invoke()
        return {'probabilities': self.interpreter.get_tensor(self.output['index'])}

    def pack(self, xs):
        if set(self.inputs) != {f'x{i}' for i in range(len(xs))}:
            raise ValueError('Noms des entrées incompatibles')
        return {f'x{i}': quantize_array(x, self.inputs[f'x{i}']) for i, x in enumerate(xs)}

    def unpack(self, out):
        p = out['probabilities']
        if np.issubdtype(p.dtype, np.integer):
            q = self.output['quantization_parameters']
            if len(q['scales']) != 1:
                raise ValueError('Quantification sortie non prise en charge')
            p = (p.astype(np.float32) - q['zero_points'][0]) * q['scales'][0]
        return np.asarray(p, dtype=np.float32)

    def predict(self, getter, n):
        result = []
        for i in range(n):
            result.append(self.unpack(self.run(**self.pack(getter(np.array([i]))))))
            if (i + 1) % 2000 == 0:
                print(f'  Inférence CPU : {i + 1}/{n}', flush=True)
        return np.concatenate(result)

    def benchmark(self, getter, n, repeats=100):
        packed = [self.pack(getter(np.array([i]))) for i in range(min(n, 32))]
        for i in range(20):
            self.run(**packed[i % len(packed)])
        elapsed = []
        for i in range(repeats):
            t = time.perf_counter_ns()
            self.run(**packed[i % len(packed)])
            elapsed.append((time.perf_counter_ns() - t) / 1e6)
        return {'cpu_batch1_median_ms': float(np.median(elapsed)),
                'cpu_batch1_p95_ms': float(np.percentile(elapsed, 95))}


def run_fold(model, train_getter, y_train, train_groups, eval_getter, y_eval,
             classes, output, sample_ids, group_ids, thresholds=None,
             variants=('fp16', 'int8_dynamic', 'int8_mixed', 'int8_strict'),
             calibration_n=512, threads=2, seed=42, saved_probabilities=None,
             saved_max_tolerance=0.03, export_tolerance=1e-4, metadata=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'provenance.json', {
        **(metadata or {}), 'tensorflow': tf.__version__, 'platform': platform.platform(),
        'variants_fixed_before_evaluation': ['fp32', *variants], 'threads': threads,
        'latency_scope': 'TFLite CPU batch=1; entrée déjà prétraitée/quantifiée; appel Python inclus',
        'memory_note': 'Mémoire de pointe non mesurée; taille fichier et tensors inventoriés seulement',
        'thresholds_frozen': thresholds, 'classes': classes, 'seed': seed,
        'saved_probability_max_tolerance': saved_max_tolerance,
        'fp32_export_max_tolerance': export_tolerance,
    })
    p_base = keras_predict(model, eval_getter, len(y_eval))
    base_metrics = metrics(y_eval, p_base, classes, thresholds)
    if saved_probabilities is not None:
        old = np.asarray(saved_probabilities)
        if old.shape != p_base.shape:
            raise ValueError('Anciennes prédictions incompatibles')
        delta = np.abs(p_base - old)
        write_json(output / 'checkpoint_reproduction.json', {
            'max_abs_error': float(delta.max()), 'mean_abs_error': float(delta.mean()),
            'old_metrics': metrics(y_eval, old, classes, thresholds), 'restored_metrics': base_metrics,
        })
        if not np.isfinite(delta).all() or delta.max() > saved_max_tolerance or delta.mean() > 5e-4:
            raise ValueError('Le checkpoint/prétraitement ne reproduit pas les anciennes prédictions. Arrêt.')
    np.savez_compressed(output / 'keras_fp32_predictions.npz', y=y_eval, probabilities=p_base,
                        predictions=predictions(p_base, thresholds), ids=sample_ids, groups=group_ids)
    cal = calibration_indices(y_train, train_groups, calibration_n, seed)
    np.savez_compressed(output / 'calibration_train_local_indices.npz', indices=cal,
                        labels=np.asarray(y_train)[cal], groups=np.asarray(train_groups)[cal])
    def representative():
        for i in cal:
            # Liste dans l'ordre des entrées gelées, contrôlé explicitement ci-dessus.
            yield [np.asarray(x, dtype=np.float32) for x in train_getter(np.array([i]))]
    frozen = freeze_inference(model, output)
    # Contrôle supplémentaire : figer les variables ne doit pas changer les probabilités.
    freeze_error = 0.0
    for i in range(min(32, len(y_eval))):
        xs = eval_getter(np.array([i]))
        p_frozen = frozen(*[tf.convert_to_tensor(x, dtype=tf.float32) for x in xs])
        if isinstance(p_frozen, (tuple, list)):
            p_frozen = p_frozen[0]
        freeze_error = max(freeze_error, float(np.max(np.abs(np.asarray(p_frozen)-p_base[i:i+1]))))
    write_json(output/'frozen_graph_check.json', {'max_probability_error':freeze_error, 'n':min(32,len(y_eval))})
    if freeze_error > export_tolerance:
        raise RuntimeError(f'Le gel du graphe change les prédictions : {freeze_error}')
    rows = []
    for kind in ('fp32', *variants):
        print(f'Conversion : {kind}', flush=True)
        try:
            path = output / f'{kind}.tflite'
            path.write_bytes(convert(frozen, kind, representative))
            runner = LiteRunner(path, threads)
            inventory = [{'name': d['name'], 'dtype': np.dtype(d['dtype']).name,
                          'shape': d['shape'].tolist(),
                          'quantization_scales_count': len(d['quantization_parameters']['scales'])}
                         for d in runner.interpreter.get_tensor_details()]
            write_json(output / f'{kind}_tensors.json', inventory)
            p = runner.predict(eval_getter, len(y_eval))
            difference = float(np.max(np.abs(p - p_base)))
            if kind == 'fp32' and difference > export_tolerance:
                raise ValueError(f'Export FP32 non fidèle : erreur max={difference}')
            m = metrics(y_eval, p, classes, thresholds)
            row = {'variant': kind, 'status': 'ok', **m,
                   'delta_macro_f1_vs_keras': m['macro_f1'] - base_metrics['macro_f1'],
                   'max_probability_error_vs_keras': difference,
                   'file_bytes': path.stat().st_size, 'sha256': file_hash(path),
                   **runner.benchmark(eval_getter, len(y_eval))}
            row['within_provisional_f1_budget'] = row['delta_macro_f1_vs_keras'] >= -0.01
            row['max_recall_drop'] = max(base_metrics[f'recall_{c}'] - m[f'recall_{c}'] for c in classes)
            row['quantized_tensor_count'] = sum(d['dtype'] in ('int8', 'uint8') and d['quantization_scales_count'] > 0 for d in inventory)
            if kind.startswith('int8') and row['quantized_tensor_count'] == 0:
                raise ValueError('Aucun tenseur INT8 quantifié : ne pas annoncer une conversion INT8 réussie')
            np.savez_compressed(output / f'{kind}_predictions.npz', y=y_eval, probabilities=p,
                                predictions=predictions(p, thresholds), ids=sample_ids, groups=group_ids)
            print(f"  macro-F1={m['macro_f1']:.4f} ; delta={row['delta_macro_f1_vs_keras']:+.4f}", flush=True)
            del runner
            gc.collect()
        except Exception as exc:
            row = {'variant': kind, 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
            write_json(output / f'{kind}_error.json', row)
            print(row['error'], flush=True)
            if kind == 'fp32':
                rows.append(row)
                pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
                raise RuntimeError('Export FP32 invalide; quantification suspendue pour ce pli') from exc
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
    frame = pd.DataFrame(rows)
    ok = frame['status'].eq('ok')
    baseline = frame.loc[frame.variant.eq('fp32')].iloc[0]
    frame.loc[ok, 'file_compression_vs_tflite_fp32'] = baseline.file_bytes / frame.loc[ok, 'file_bytes']
    frame.loc[ok, 'cpu_speedup_vs_tflite_fp32'] = baseline.cpu_batch1_median_ms / frame.loc[ok, 'cpu_batch1_median_ms']
    frame.to_csv(output / 'comparison.csv', index=False)
    write_json(output / 'keras_fp32_metrics.json', base_metrics)
    return frame


def aggregate_test_oof(root, classes, expected_folds=5):
    """OOF seulement si tous les plis sont disponibles; aucun ensemble de modèles."""
    root = Path(root)
    folders = sorted(root.glob('fold_*'))
    if len(folders) != expected_folds:
        print('OOF non calculé : tous les plis de test ne sont pas disponibles.')
        return
    rows = []
    for kind in ('keras_fp32', 'fp32', 'fp16', 'int8_dynamic', 'int8_mixed', 'int8_strict'):
        files = [d / f'{kind}_predictions.npz' for d in folders]
        if not all(p.exists() for p in files):
            continue
        chunks = [np.load(p, allow_pickle=False) for p in files]
        data = {k: np.concatenate([z[k] for z in chunks]) for k in ('y', 'probabilities', 'predictions', 'ids', 'groups')}
        if len(np.unique(data['ids'])) != len(data['ids']):
            raise ValueError('Les plis OOF se chevauchent')
        row = {'variant': kind, **metrics(data['y'], data['probabilities'], classes, pred=data['predictions'])}
        rows.append(row)
        np.savez_compressed(root / f'{kind}_oof.npz', **data)
        for z in chunks:
            z.close()
    frame = pd.DataFrame(rows)
    if len(frame):
        base = frame.loc[frame.variant.eq('keras_fp32'), 'macro_f1'].iloc[0]
        frame['delta_macro_f1_vs_keras'] = frame.macro_f1 - base
        frame.to_csv(root / 'oof_comparison.csv', index=False)
        print(frame[['variant', 'macro_f1', 'delta_macro_f1_vs_keras']].to_string(index=False))
