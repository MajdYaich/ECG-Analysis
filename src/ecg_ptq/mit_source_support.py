import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import wfdb
from scipy.signal import butter, sosfiltfilt
from scipy.stats import t as student_t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import RobustScaler
from tensorflow import keras
from tensorflow.keras import layers, regularizers


CLASSES = ("N", "S", "V", "F")
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

DE_CHAZAL_DS1 = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)
DE_CHAZAL_DS2 = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)
MIT_RECORDS = tuple(sorted(DE_CHAZAL_DS1 + DE_CHAZAL_DS2))

BASE_FEATURE_COUNT = 20
FULL_FEATURE_COUNT = 32


@dataclass(frozen=True)
class ModelConfig:
    name: str
    use_rr_extended: bool = False
    use_context: bool = False
    use_patient_adversarial: bool = False
    use_multiscale_cnn: bool = False
    use_hierarchical_head: bool = False
    loss_name: str = "ce"  # ce | logit_adjusted
    logit_tau: float = 0.5
    context_size: int = 9
    adversarial_strength: float = 0.35
    adversarial_loss_weight: float = 0.15


@dataclass
class RunConfig:
    data_dir: str
    output_dir: str
    cache_dir: str
    n_splits: int = 5
    validation_fraction_within_trainval: float = 0.125
    seed: int = 42
    epochs: int = 30
    patience: int = 7
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.30
    pre_samples: int = 90
    post_samples: int = 97
    patch_size: int = 7
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    ff_dim: int = 128
    logit_tau: float = 0.5
    train_eval_max: int = 6000
    bootstrap_repeats: int = 500
    max_beats_per_record: int | None = None
    require_cuda: bool = False
    mixed_precision: bool = False
    smoke: bool = False

    @property
    def input_len(self) -> int:
        return self.pre_samples + self.post_samples


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def configure_tensorflow(run: RunConfig) -> Dict[str, object]:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    if run.require_cuda and not gpus:
        raise RuntimeError(
            "CUDA est requis mais TensorFlow ne détecte aucun GPU. Utilisez l'interpréteur "
            "WSL2 ~/ecgformer-cuda/.venv-cuda/bin/python-cuda."
        )
    keras.mixed_precision.set_global_policy("mixed_float16" if run.mixed_precision and gpus else "float32")
    info = {
        "tensorflow": tf.__version__,
        "built_with_cuda": bool(tf.test.is_built_with_cuda()),
        "gpus": [str(gpu) for gpu in gpus],
        "mixed_precision_policy": keras.mixed_precision.global_policy().name,
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def _bandpass(signal: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(4, [0.5, 40.0], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal, axis=0).astype(np.float32)


def _robust_normalize_beat(beat: np.ndarray) -> np.ndarray:
    median = np.median(beat, axis=0, keepdims=True)
    mad = np.median(np.abs(beat - median), axis=0, keepdims=True)
    return ((beat - median) / np.maximum(1.4826 * mad, 1e-3)).astype(np.float32)


def _rr_interval(samples: np.ndarray, left: int, right: int, fs: float, fallback: float) -> float:
    if left < 0 or right >= len(samples):
        return fallback
    return float((samples[right] - samples[left]) / fs)


def _features_for_beat(
    beat: np.ndarray,
    beat_samples: np.ndarray,
    position: int,
    fs: float,
) -> np.ndarray:
    all_rrs = np.diff(beat_samples) / fs
    record_rr = float(np.median(all_rrs)) if len(all_rrs) else 0.8
    prev_rr = _rr_interval(beat_samples, position - 1, position, fs, record_rr)
    next_rr = _rr_interval(beat_samples, position, position + 1, fs, record_rr)
    left = max(0, position - 10)
    preceding_rrs = np.diff(beat_samples[left : position + 1]) / fs
    local_rr = float(np.median(preceding_rrs)) if len(preceding_rrs) else record_rr

    base_timing = [
        prev_rr,
        next_rr,
        local_rr,
        record_rr,
        prev_rr / max(local_rr, 1e-3),
        next_rr / max(local_rr, 1e-3),
        local_rr / max(record_rr, 1e-3),
        (60.0 / max(local_rr, 1e-3)) / max(60.0 / max(record_rr, 1e-3), 1e-3),
    ]

    morphology: List[float] = []
    for lead in range(beat.shape[1]):
        values = beat[:, lead]
        center = values[max(0, len(values) // 2 - 18) : min(len(values), len(values) // 2 + 19)]
        morphology.extend(
            [
                float(np.ptp(values)),
                float(np.std(values)),
                float(np.mean(np.abs(values))),
                float(np.sqrt(np.mean(np.square(values)))),
                float(np.max(np.abs(np.diff(center)))) if len(center) > 1 else 0.0,
                float(np.sum(np.abs(center))),
            ]
        )

    prev_norm = [
        _rr_interval(beat_samples, position - k, position - k + 1, fs, record_rr)
        / max(record_rr, 1e-3)
        for k in range(1, 5)
    ]
    next_norm = [
        _rr_interval(beat_samples, position + k - 1, position + k, fs, record_rr)
        / max(record_rr, 1e-3)
        for k in range(1, 5)
    ]
    local_left, local_right = max(0, position - 4), min(len(beat_samples), position + 5)
    symmetric_rrs = np.diff(beat_samples[local_left:local_right]) / fs
    local_mean = float(np.mean(symmetric_rrs)) if len(symmetric_rrs) else record_rr
    local_std = float(np.std(symmetric_rrs)) if len(symmetric_rrs) else 0.0
    extended = prev_norm + next_norm + [
        local_mean / max(record_rr, 1e-3),
        local_std / max(record_rr, 1e-3),
        local_std / max(local_mean, 1e-3),
        prev_rr / max(record_rr, 1e-3),
    ]
    features = np.asarray(base_timing + morphology + extended, dtype=np.float32)
    if len(features) != FULL_FEATURE_COUNT:
        raise AssertionError(f"Vecteur attendu={FULL_FEATURE_COUNT}, obtenu={len(features)}")
    return features


def load_record(record: str, run: RunConfig):
    path = str(Path(run.data_dir) / record)
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    signal = np.asarray(rec.p_signal, dtype=np.float32)
    if signal.ndim == 1:
        signal = signal[:, None]
    signal = np.repeat(signal, 2, axis=1) if signal.shape[1] == 1 else signal[:, :2]
    signal = _bandpass(signal, rec.fs)

    mapped = [(int(sample), AAMI_MAP.get(symbol)) for sample, symbol in zip(ann.sample, ann.symbol)]
    beat_samples = np.asarray([sample for sample, name in mapped if name is not None], dtype=np.int64)
    positions = {int(sample): idx for idx, sample in enumerate(beat_samples)}
    rows = [(sample, name) for sample, name in mapped if name in CLASS_TO_ID]
    if run.max_beats_per_record is not None and len(rows) > run.max_beats_per_record:
        maximum = int(run.max_beats_per_record)
        rng = np.random.default_rng(run.seed + int(record) * 4099)
        selected: set[int] = set()
        minimum_per_present_class = max(5, maximum // (2 * len(CLASSES)))
        for class_name in CLASSES:
            candidates = np.asarray(
                [index for index, (_, name) in enumerate(rows) if name == class_name], dtype=int,
            )
            if len(candidates):
                chosen = rng.choice(
                    candidates,
                    size=min(len(candidates), minimum_per_present_class),
                    replace=False,
                )
                selected.update(map(int, chosen))
        if len(selected) > maximum:
            selected = set(rng.choice(sorted(selected), size=maximum, replace=False).tolist())
        remaining = np.asarray([index for index in range(len(rows)) if index not in selected], dtype=int)
        if len(selected) < maximum and len(remaining):
            fill = rng.choice(remaining, size=min(maximum - len(selected), len(remaining)), replace=False)
            selected.update(map(int, fill))
        rows = [rows[index] for index in sorted(selected)]

    beats, features, labels, ordinal = [], [], [], []
    for sample, name in rows:
        start, stop = sample - run.pre_samples, sample + run.post_samples
        if start < 0 or stop > len(signal):
            continue
        raw = signal[start:stop]
        beats.append(_robust_normalize_beat(raw))
        features.append(_features_for_beat(raw, beat_samples, positions[sample], rec.fs))
        labels.append(CLASS_TO_ID[name])
        ordinal.append(positions[sample])
    n = len(labels)
    return (
        np.asarray(beats, dtype=np.float32),
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        np.asarray([record] * n),
        np.asarray(ordinal, dtype=np.int32),
    )


def load_records(records: Sequence[str], run: RunConfig):
    cache_dir = Path(run.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"intra_v2_w{run.input_len}_f{FULL_FEATURE_COUNT}_max{run.max_beats_per_record or 'all'}"
    chunks = []
    for number, record in enumerate(records, 1):
        cache_path = cache_dir / f"{record}_{tag}.npz"
        if cache_path.exists():
            values = np.load(cache_path)
            chunk = tuple(values[key] for key in ("x", "features", "y", "records", "ordinal"))
        else:
            chunk = load_record(record, run)
            np.savez_compressed(
                cache_path,
                x=chunk[0],
                features=chunk[1],
                y=chunk[2],
                records=chunk[3],
                ordinal=chunk[4],
            )
        chunks.append(chunk)
        print(f"[{number:02d}/{len(records):02d}] record {record}: {len(chunk[2]):5d} battements")
    return tuple(np.concatenate([chunk[index] for chunk in chunks], axis=0) for index in range(5))


def class_counts(y: np.ndarray) -> Dict[str, int]:
    counts = np.bincount(y, minlength=len(CLASSES))
    return {name: int(counts[index]) for index, name in enumerate(CLASSES)}


def create_outer_fold_assignment(
    y: np.ndarray,
    records: np.ndarray,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    """Stratifie chaque classe à l'intérieur de chaque enregistrement."""
    if n_splits != 5:
        raise ValueError("Cette étude est définie pour exactement 5 plis.")
    assignment = np.full(len(y), -1, dtype=np.int8)
    for record in sorted(np.unique(records)):
        record_number = int(str(record))
        for class_id in range(len(CLASSES)):
            indices = np.flatnonzero((records == record) & (y == class_id))
            if not len(indices):
                continue
            rng = np.random.default_rng(seed + 1009 * record_number + 97 * class_id)
            shuffled = indices.copy()
            rng.shuffle(shuffled)
            offset = int(rng.integers(0, n_splits))
            for position, index in enumerate(shuffled):
                assignment[index] = (position + offset) % n_splits
    if np.any(assignment < 0):
        raise AssertionError("Certains battements n'ont pas reçu de pli externe.")
    return assignment


def create_inner_validation_indices(
    trainval_indices: np.ndarray,
    y: np.ndarray,
    records: np.ndarray,
    fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crée une validation intra-patient, stratifiée par record et par classe."""
    selected_validation: List[int] = []
    trainval_mask = np.zeros(len(y), dtype=bool)
    trainval_mask[trainval_indices] = True
    for record in sorted(np.unique(records[trainval_indices])):
        record_number = int(str(record))
        for class_id in range(len(CLASSES)):
            candidates = np.flatnonzero(trainval_mask & (records == record) & (y == class_id))
            if len(candidates) < 2:
                continue
            rng = np.random.default_rng(seed + 2017 * record_number + 131 * class_id)
            shuffled = candidates.copy()
            rng.shuffle(shuffled)
            count = min(len(candidates) - 1, max(1, int(round(len(candidates) * fraction))))
            selected_validation.extend(shuffled[:count].tolist())
    validation = np.asarray(sorted(selected_validation), dtype=np.int64)
    validation_mask = np.zeros(len(y), dtype=bool)
    validation_mask[validation] = True
    train = trainval_indices[~validation_mask[trainval_indices]]
    if not len(train) or not len(validation):
        raise AssertionError("Split interne vide.")
    return train.astype(np.int64), validation.astype(np.int64)


def make_fold_splits(
    y: np.ndarray,
    records: np.ndarray,
    run: RunConfig,
) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
    outer = create_outer_fold_assignment(y, records, run.n_splits, run.seed)
    folds = []
    all_indices = np.arange(len(y), dtype=np.int64)
    for fold in range(run.n_splits):
        test = all_indices[outer == fold]
        trainval = all_indices[outer != fold]
        train, validation = create_inner_validation_indices(
            trainval,
            y,
            records,
            run.validation_fraction_within_trainval,
            run.seed + 100_000 * (fold + 1),
        )
        if set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test):
            raise AssertionError(f"Chevauchement d'indices dans le pli {fold + 1}.")
        if len(set(train) | set(validation) | set(test)) != len(y):
            raise AssertionError(f"Partition incomplète dans le pli {fold + 1}.")
        for name, indices in (("train", train), ("validation", validation), ("test", test)):
            missing = set(range(len(CLASSES))) - set(np.unique(y[indices]).tolist())
            if missing:
                raise AssertionError(f"Classes absentes dans {name}, pli {fold + 1}: {missing}")
        folds.append({"train": train, "validation": validation, "test": test})
    test_visits = np.zeros(len(y), dtype=np.int8)
    for split in folds:
        test_visits[split["test"]] += 1
    if not np.all(test_visits == 1):
        raise AssertionError("Chaque battement doit être test exactement une fois.")
    return outer, folds


@keras.utils.register_keras_serializable(package="ECGformerIntraCV")
class AddPositionEmbedding(layers.Layer):
    def build(self, input_shape):
        length, width = int(input_shape[1]), int(input_shape[2])
        self.position = self.add_weight(
            name="position",
            shape=(1, length, width),
            initializer="random_normal",
            trainable=True,
        )

    def call(self, inputs):
        return inputs + tf.cast(self.position, inputs.dtype)


@keras.utils.register_keras_serializable(package="ECGformerIntraCV")
class AttentionPooling1D(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score = layers.Dense(1)

    def call(self, inputs):
        weights = tf.nn.softmax(self.score(inputs), axis=1)
        return tf.reduce_sum(weights * inputs, axis=1)


@keras.utils.register_keras_serializable(package="ECGformerIntraCV")
class CenterSlice(layers.Layer):
    def call(self, inputs):
        return inputs[:, tf.shape(inputs)[1] // 2]


@tf.custom_gradient
def _gradient_reverse(x, strength):
    def grad(dy):
        return -strength * dy, tf.zeros_like(strength)

    return tf.identity(x), grad


@keras.utils.register_keras_serializable(package="ECGformerIntraCV")
class GradientReversal(layers.Layer):
    def __init__(self, strength: float = 0.35, **kwargs):
        super().__init__(**kwargs)
        self.strength = float(strength)

    def call(self, inputs):
        return _gradient_reverse(inputs, tf.cast(self.strength, inputs.dtype))

    def get_config(self):
        return {**super().get_config(), "strength": self.strength}


@keras.utils.register_keras_serializable(package="ECGformerIntraCV")
class HierarchicalLogProbabilities(layers.Layer):
    def call(self, inputs):
        normal_logit, abnormal_logits = inputs
        normal_logit = tf.cast(normal_logit, tf.float32)
        abnormal_logits = tf.cast(abnormal_logits, tf.float32)
        p_normal = tf.nn.sigmoid(normal_logit)
        p_abnormal = 1.0 - p_normal
        p_sub = tf.nn.softmax(abnormal_logits, axis=-1)
        probability = tf.concat([p_normal, p_abnormal * p_sub], axis=-1)
        return tf.math.log(tf.clip_by_value(probability, 1e-7, 1.0))


def transformer_block(
    x, width: int, heads: int, ff_dim: int, dropout: float, reg, prefix: str,
):
    normalized = layers.LayerNormalization(name=f"{prefix}_prenorm_attention")(x)
    attention = layers.MultiHeadAttention(
        num_heads=heads,
        key_dim=width // heads,
        dropout=dropout,
        kernel_regularizer=reg,
        name=f"{prefix}_attention",
    )(normalized, normalized)
    x = layers.Add(name=f"{prefix}_attention_residual")(
        [x, layers.Dropout(dropout)(attention)]
    )
    normalized = layers.LayerNormalization(name=f"{prefix}_prenorm_ffn")(x)
    ff = layers.Dense(ff_dim, activation="gelu", kernel_regularizer=reg)(normalized)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(width, kernel_regularizer=reg)(ff)
    return layers.Add(name=f"{prefix}_ffn_residual")([x, layers.Dropout(dropout)(ff)])


def build_beat_encoder(run: RunConfig, model_cfg: ModelConfig) -> keras.Model:
    beat_input = keras.Input((run.input_len, 2), name="beat")
    reg = regularizers.l2(run.weight_decay)
    pad_total = (-run.input_len) % run.patch_size
    x = beat_input
    if pad_total:
        x = layers.ZeroPadding1D((pad_total // 2, pad_total - pad_total // 2))(x)
    x = layers.Conv1D(
        run.d_model,
        run.patch_size,
        strides=run.patch_size,
        padding="valid",
        kernel_regularizer=reg,
        name="patch_embedding",
    )(x)
    x = AddPositionEmbedding(name="patch_position_embedding")(x)
    x = layers.Dropout(run.dropout)(x)
    for block in range(run.n_layers):
        x = transformer_block(
            x, run.d_model, run.n_heads, run.ff_dim, run.dropout, reg, f"beat_block_{block}",
        )
    x = layers.LayerNormalization(name="beat_encoder_norm")(x)
    x = AttentionPooling1D(name="beat_attention_pool")(x)
    x = layers.Dense(64, activation="gelu", kernel_regularizer=reg, name="beat_projection")(x)

    if model_cfg.use_multiscale_cnn:
        branches = []
        for kernel in (3, 7, 15):
            branch = layers.Conv1D(
                16,
                kernel,
                padding="same",
                activation="gelu",
                kernel_regularizer=reg,
                name=f"morph_conv_k{kernel}",
            )(beat_input)
            branch = layers.GlobalAveragePooling1D(name=f"morph_gap_k{kernel}")(branch)
            branches.append(branch)
        morphology = layers.Concatenate(name="morph_multiscale_concat")(branches)
        morphology = layers.Dense(32, activation="gelu", kernel_regularizer=reg)(morphology)
        x = layers.Concatenate(name="beat_transformer_cnn_fusion")([x, morphology])
        x = layers.Dense(64, activation="gelu", kernel_regularizer=reg)(x)
    return keras.Model(beat_input, x, name="v15g_beat_encoder")


def build_context_waveform_encoder(run: RunConfig) -> keras.Model:
    beat = keras.Input((run.input_len, 2))
    reg = regularizers.l2(run.weight_decay)
    x = layers.Conv1D(16, 9, strides=2, padding="same", activation="gelu", kernel_regularizer=reg)(beat)
    x = layers.Conv1D(24, 7, strides=2, padding="same", activation="gelu", kernel_regularizer=reg)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="gelu", kernel_regularizer=reg)(x)
    return keras.Model(beat, x, name="context_waveform_encoder")


def build_model(
    run: RunConfig,
    model_cfg: ModelConfig,
    n_features: int,
    n_patients: int,
) -> keras.Model:
    context_size = model_cfg.context_size if model_cfg.use_context else 1
    ecg_sequence = keras.Input((context_size, run.input_len, 2), name="ecg_sequence")
    feature_sequence = keras.Input((context_size, n_features), name="feature_sequence")
    reg = regularizers.l2(run.weight_decay)

    center_beat = CenterSlice(name="center_beat")(ecg_sequence)
    center_features = CenterSlice(name="center_features")(feature_sequence)
    beat_encoder = build_beat_encoder(run, model_cfg)
    central_embedding = beat_encoder(center_beat)
    feature_embedding = layers.Dense(32, activation="gelu", kernel_regularizer=reg)(center_features)
    feature_embedding = layers.Dropout(run.dropout)(feature_embedding)
    feature_embedding = layers.Dense(32, activation="gelu", kernel_regularizer=reg)(feature_embedding)
    fused_parts = [central_embedding, feature_embedding]

    if model_cfg.use_context:
        waveform_encoder = build_context_waveform_encoder(run)
        waveform_context = layers.TimeDistributed(
            waveform_encoder, name="context_waveform_td",
        )(ecg_sequence)
        feature_context = layers.TimeDistributed(
            layers.Dense(32, activation="gelu", kernel_regularizer=reg),
            name="context_feature_td",
        )(feature_sequence)
        context = layers.Concatenate(name="context_modalities")([waveform_context, feature_context])
        context = layers.Dense(64, activation="gelu", kernel_regularizer=reg)(context)
        context = AddPositionEmbedding(name="context_position_embedding")(context)
        context = transformer_block(context, 64, 4, 128, run.dropout, reg, "rhythm_context")
        context = layers.LayerNormalization(name="context_output_norm")(context)
        context = AttentionPooling1D(name="context_attention_pool")(context)
        fused_parts.append(context)

    fused = layers.Concatenate(name="final_fusion")(fused_parts)
    fused = layers.Dense(64, activation="gelu", kernel_regularizer=reg)(fused)
    fused = layers.Dropout(run.dropout)(fused)
    fused = layers.Dense(32, activation="gelu", kernel_regularizer=reg, name="shared_embedding")(fused)

    if model_cfg.use_hierarchical_head:
        normal_logit = layers.Dense(1, dtype="float32", name="normal_logit")(fused)
        abnormal_logits = layers.Dense(3, dtype="float32", name="abnormal_logits")(fused)
        class_output = HierarchicalLogProbabilities(name="class_output")(
            [normal_logit, abnormal_logits]
        )
    else:
        class_output = layers.Dense(len(CLASSES), dtype="float32", name="class_output")(fused)

    if model_cfg.use_patient_adversarial:
        reversed_embedding = GradientReversal(
            model_cfg.adversarial_strength, name="gradient_reversal",
        )(fused)
        patient = layers.Dense(32, activation="gelu", kernel_regularizer=reg)(reversed_embedding)
        patient_output = layers.Dense(n_patients, dtype="float32", name="patient_output")(patient)
        return keras.Model(
            [ecg_sequence, feature_sequence], [class_output, patient_output],
            name=f"ECGformer_{model_cfg.name}",
        )
    return keras.Model(
        [ecg_sequence, feature_sequence], class_output, name=f"ECGformer_{model_cfg.name}",
    )


def make_class_loss(model_cfg: ModelConfig, priors: np.ndarray):
    if model_cfg.loss_name == "ce":
        return keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    if model_cfg.loss_name != "logit_adjusted":
        raise ValueError("loss_name doit être 'ce' ou 'logit_adjusted'.")
    adjustment = tf.constant(
        model_cfg.logit_tau * np.log(np.maximum(priors, 1e-8)), dtype=tf.float32,
    )

    def logit_adjusted_loss(y_true, logits):
        labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        values = tf.cast(logits, tf.float32) + adjustment
        return tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=values)

    return logit_adjusted_loss


def compile_model(model, run: RunConfig, model_cfg: ModelConfig, priors: np.ndarray) -> None:
    optimizer = keras.optimizers.AdamW(
        learning_rate=run.learning_rate,
        weight_decay=run.weight_decay,
        clipnorm=1.0,
    )
    class_loss = make_class_loss(model_cfg, priors)
    if model_cfg.use_patient_adversarial:
        model.compile(
            optimizer=optimizer,
            loss=[class_loss, keras.losses.SparseCategoricalCrossentropy(from_logits=True)],
            loss_weights=[1.0, model_cfg.adversarial_loss_weight],
        )
    else:
        model.compile(optimizer=optimizer, loss=class_loss)


def progressive_configs() -> List[ModelConfig]:
    a0 = ModelConfig("A0_v15g_baseline_ce")
    a1 = replace(a0, name="A1_logit_tau05", loss_name="logit_adjusted")
    a2 = replace(a1, name="A2_rr_enrichis", use_rr_extended=True)
    a3 = replace(a2, name="A3_contexte_9_battements", use_context=True)
    a4 = replace(a3, name="A4_adversarial_patient", use_patient_adversarial=True)
    a5 = replace(a4, name="A5_cnn_multiresolution", use_multiscale_cnn=True)
    a6 = replace(a5, name="A6_modele_complet", use_hierarchical_head=True)
    return [a0, a1, a2, a3, a4, a5, a6]


def leave_one_out_configs() -> List[ModelConfig]:
    full = progressive_configs()[-1]
    return [
        replace(full, name="B0_modele_complet"),
        replace(full, name="B1_sans_rr_enrichis", use_rr_extended=False),
        replace(full, name="B2_sans_contexte", use_context=False),
        replace(full, name="B3_sans_adversarial", use_patient_adversarial=False),
        replace(full, name="B4_sans_cnn", use_multiscale_cnn=False),
        replace(full, name="B5_sans_hierarchique", use_hierarchical_head=False),
        replace(full, name="B6_sans_logit_adjustment", loss_name="ce"),
    ]


def select_experiments(phase: str, requested: str | None) -> List[ModelConfig]:
    progressive = progressive_configs()
    leave_one_out = leave_one_out_configs()
    if phase == "smoke":
        experiments = [progressive[0]]
    elif phase == "progressive":
        experiments = progressive
    elif phase == "leave_one_out":
        experiments = leave_one_out
    elif phase == "all":
        experiments = progressive + leave_one_out[1:]
    else:
        raise ValueError(f"Phase inconnue : {phase}")
    if requested:
        names = {name.strip() for name in requested.split(",") if name.strip()}
        selected = [cfg for cfg in experiments if cfg.name in names]
        missing = names - {cfg.name for cfg in selected}
        if missing:
            raise ValueError(f"Expériences inconnues pour cette phase : {sorted(missing)}")
        experiments = selected
    return experiments


def make_context_indices(records: np.ndarray, context_size: int) -> np.ndarray:
    n = len(records)
    if context_size == 1:
        return np.arange(n, dtype=np.int32)[:, None]
    if context_size % 2 != 1:
        raise ValueError("La taille du contexte doit être impaire.")
    half = context_size // 2
    result = np.empty((n, context_size), dtype=np.int32)
    start = 0
    while start < n:
        record = records[start]
        stop = start + 1
        while stop < n and records[stop] == record:
            stop += 1
        local = np.arange(start, stop)
        offsets = np.arange(-half, half + 1)
        result[start:stop] = np.clip(local[:, None] + offsets[None, :], start, stop - 1)
        start = stop
    return result


class TrainingBatches(keras.utils.PyDataset):
    def __init__(
        self,
        x,
        features,
        y,
        records,
        context_indices,
        batch_size: int,
        seed: int,
        patient_map: Dict[str, int],
        adversarial: bool,
        training: bool,
    ):
        super().__init__()
        self.x, self.features, self.y, self.records = x, features, y, records
        self.context_indices = context_indices
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)
        self.patient_map = patient_map
        self.adversarial = adversarial
        self.training = training
        self.order = np.arange(len(y), dtype=np.int32)
        if training:
            self.rng.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.order) / self.batch_size))

    def __getitem__(self, batch_index):
        center = self.order[batch_index * self.batch_size : (batch_index + 1) * self.batch_size]
        context = self.context_indices[center]
        inputs = {
            "ecg_sequence": self.x[context],
            "feature_sequence": self.features[context],
        }
        labels = self.y[center]
        if not self.adversarial:
            return inputs, labels
        patient_labels = np.asarray(
            [self.patient_map[str(record)] for record in self.records[center]], dtype=np.int32,
        )
        return inputs, (labels, patient_labels)

    def on_epoch_end(self):
        if self.training:
            self.rng.shuffle(self.order)


def _class_logits(output):
    if isinstance(output, (list, tuple)):
        return output[0]
    if isinstance(output, dict):
        return output["class_output"]
    return output


def predict_probabilities(
    model,
    x,
    features,
    context_indices,
    batch_size: int,
    indices=None,
) -> np.ndarray:
    centers = np.arange(len(x), dtype=np.int64) if indices is None else np.asarray(indices)
    probabilities = []
    for start in range(0, len(centers), batch_size):
        batch = centers[start : start + batch_size]
        context = context_indices[batch]
        output = model(
            {
                "ecg_sequence": x[context],
                "feature_sequence": features[context],
            },
            training=False,
        )
        logits = _class_logits(output)
        probabilities.append(tf.nn.softmax(tf.cast(logits, tf.float32), axis=-1).numpy())
    return np.concatenate(probabilities, axis=0)
