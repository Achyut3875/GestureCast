"""
GestureCast Local Webcam Word BiGRU Trainer.

Reads 30x159 holistic landmark sequences recorded from the user's browser under
`backend/recorded_words/<word>/*.npy`, applies `shoulder_v1` normalization +
on-the-fly training augmentation, trains a lightweight Bidirectional GRU, and
writes the live model artifacts to `backend/models/` and plots to `backend/reports/`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RECORDED_DIR = BASE_DIR / "recorded_words"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_PATH = MODELS_DIR / "gesturecast_words.keras"
ENCODER_PATH = MODELS_DIR / "words_label_encoder.pkl"
CONFIG_PATH = MODELS_DIR / "words_config.json"
CURVES_PATH = REPORTS_DIR / "words_training_curves.png"
CM_PATH = REPORTS_DIR / "words_confusion_matrix.png"

SEQ_LEN = 30
NUM_FEATURES = 159
POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]


def sanitize_word_name(word: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\- ]+", "", word.strip().lower())
    clean = re.sub(r"\s+", "_", clean)
    return clean[:40]


def apply_shoulder_normalization(seq: np.ndarray) -> np.ndarray:
    """
    Cross-MediaPipe safe shoulder_v1 normalization:
    - Centers all non-zero X,Y of LH (0..62), RH (63..125), Pose (126..158)
      on the 2D shoulder midpoint (pose[11], pose[12]) and scales by 2D shoulder width.
    - Normalizes each hand's Z relative to its own wrist Z and zeroes Pose Z.
    - If shoulders briefly dip out of frame on a single frame, reuses the last valid
      shoulder reference (or frame center fallback) so frames are never lost.
    """
    out = np.zeros_like(seq, dtype=np.float32)
    last_origin = np.array([0.5, 0.55], dtype=np.float32)
    last_scale = 0.32

    for t in range(seq.shape[0]):
        frame = seq[t]
        l_sh = frame[129:131]  # pose[11] x, y
        r_sh = frame[132:134]  # pose[12] x, y
        if not np.allclose(l_sh, 0.0) and not np.allclose(r_sh, 0.0):
            origin_xy = 0.5 * (l_sh + r_sh)
            scale = float(np.linalg.norm(l_sh - r_sh))
            if scale >= 0.04:
                last_origin = origin_xy
                last_scale = scale
            else:
                origin_xy = last_origin
                scale = last_scale
        else:
            origin_xy = last_origin
            scale = last_scale

        # Hands: normalize X,Y by shoulder frame; Z relative to own wrist Z
        for start, end in ((0, 63), (63, 126)):
            block = frame[start:end].reshape(21, 3)
            present = np.any(np.abs(block[:, :2]) > 1e-6, axis=1)
            if np.any(present):
                norm_block = np.zeros_like(block)
                norm_block[present, :2] = (block[present, :2] - origin_xy) / scale
                wrist_z = float(block[0, 2])
                norm_block[present, 2] = np.clip(
                    (block[present, 2] - wrist_z) / scale, -1.5, 1.5
                )
                out[t, start:end] = norm_block.reshape(-1)

        # Pose: normalize X,Y by shoulder frame; Pose Z = 0.0
        pose_block = frame[126:159].reshape(-1, 3)
        present_p = np.any(np.abs(pose_block[:, :2]) > 1e-6, axis=1)
        if np.any(present_p):
            norm_pose = np.zeros_like(pose_block)
            norm_pose[present_p, :2] = (pose_block[present_p, :2] - origin_xy) / scale
            norm_pose[:, 2] = 0.0
            out[t, 126:159] = norm_pose.reshape(-1)

    return out


def _augment_training_data(
    X_train: np.ndarray, y_train: np.ndarray, copies: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    aug_X = [X_train]
    aug_y = [y_train]

    for _ in range(copies):
        batch = X_train.copy()
        non_zero = np.abs(batch) > 1e-6
        scales = rng.uniform(0.88, 1.12, size=(len(batch), 1, 1)).astype(np.float32)
        noise = rng.normal(0.0, 0.014, size=batch.shape).astype(np.float32)
        batch = np.where(non_zero, batch * scales + noise, 0.0)

        # Slight temporal shift (-3..+3 frames) + speed jitter
        for i in range(len(batch)):
            shift = int(rng.integers(-3, 4))
            if shift > 0:
                batch[i, shift:] = batch[i, :-shift]
                batch[i, :shift] = batch[i, shift : shift + 1]
            elif shift < 0:
                batch[i, :shift] = batch[i, -shift:]
                batch[i, shift:] = batch[i, shift - 1 : shift]

        aug_X.append(batch)
        aug_y.append(y_train)

    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def train_local_word_model(min_clips_per_word: int = 3) -> dict[str, Any]:
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    import tensorflow as tf
    from tensorflow.keras import layers, models

    if not RECORDED_DIR.exists():
        raise ValueError("No recorded signs found yet. Record at least 2 words first.")

    X_list: list[np.ndarray] = []
    y_list: list[str] = []
    word_counts: dict[str, int] = {}

    for word_dir in sorted(RECORDED_DIR.iterdir()):
        if not word_dir.is_dir():
            continue
        npy_files = sorted(word_dir.glob("*.npy"))
        if len(npy_files) < min_clips_per_word:
            continue

        valid_for_word = 0
        for npy_path in npy_files:
            try:
                raw = np.load(npy_path).astype(np.float32)
                if raw.shape != (SEQ_LEN, NUM_FEATURES):
                    continue
                normed = apply_shoulder_normalization(raw)
                if np.any(np.abs(normed) > 1e-6):
                    X_list.append(normed)
                    y_list.append(word_dir.name)
                    valid_for_word += 1
            except Exception:
                continue
        if valid_for_word > 0:
            word_counts[word_dir.name] = valid_for_word

    if len(word_counts) < 2:
        raise ValueError(
            f"Need at least 2 words with {min_clips_per_word}+ recorded clips each "
            f"(currently ready: {list(word_counts.keys())})."
        )

    X = np.asarray(X_list, dtype=np.float32)
    y_raw = np.asarray(y_list)

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    class_names = [str(c) for c in encoder.classes_]
    num_classes = len(class_names)

    # Stratified split ensuring every class has at least 1 validation clip
    min_count = min(word_counts.values())
    test_size = 0.2 if min_count >= 5 else max(num_classes / len(X), 0.25)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    X_train_aug, y_train_aug = _augment_training_data(X_train, y_train, copies=5)

    tf.keras.utils.set_random_seed(42)
    model = models.Sequential(
        [
            layers.Input(shape=(SEQ_LEN, NUM_FEATURES)),
            layers.Bidirectional(layers.GRU(96, return_sequences=True)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Bidirectional(layers.GRU(48)),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            layers.Dense(48, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="gesturecast_local_bigru",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1.5e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
            verbose=0,
        ),
    ]

    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=16,
        callbacks=callbacks,
        verbose=0,
    )

    val_probs = model.predict(X_val, verbose=0)
    y_pred = np.argmax(val_probs, axis=1)
    val_acc = float(accuracy_score(y_val, y_pred))

    print(f"\n[Local BiGRU] Trained on {len(X)} clips across {num_classes} words | Val Acc: {val_acc * 100:.2f}%")
    print(classification_report(y_val, y_pred, target_names=class_names, zero_division=0))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model.save(MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    try:
        from export_onnx import export_keras_to_onnx

        export_keras_to_onnx(MODEL_PATH, MODELS_DIR / "gesturecast_words.onnx", verify=False)
    except Exception as onnx_exc:
        print(f"[Local BiGRU] Skipped ONNX auto-export: {onnx_exc}")
    CONFIG_PATH.write_text(
        json.dumps(
            {
                "seq_len": SEQ_LEN,
                "num_features": NUM_FEATURES,
                "pose_indices": POSE_INDICES,
                "num_classes": num_classes,
                "normalization": "shoulder_v1",
                "source": "local_webcam",
                "total_clips": int(len(X)),
                "val_accuracy": round(val_acc, 6),
                "classes": class_names,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save fresh training curves & confusion matrix plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    ax1.plot(history.history["accuracy"], label="Train Acc", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Acc", linewidth=2)
    ax1.set_title("Model Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history.history["loss"], label="Train Loss", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Val Loss", linewidth=2)
    ax2.set_title("Model Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.suptitle(
        f"GestureCast Personal ISL BiGRU ({num_classes} Words · {val_acc * 100:.1f}% Val Acc)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(CURVES_PATH)
    plt.close(fig)

    cm = confusion_matrix(y_val, y_pred)
    size = max(7, min(14, num_classes * 0.65))
    plt.figure(figsize=(size, size * 0.85), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"GestureCast Validation Confusion Matrix ({num_classes} Words)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(CM_PATH)
    plt.close()

    return {
        "status": "ok",
        "num_classes": num_classes,
        "total_clips": int(len(X)),
        "val_accuracy": round(val_acc, 4),
        "classes": class_names,
        "word_counts": word_counts,
    }


if __name__ == "__main__":
    result = train_local_word_model()
    print(json.dumps(result, indent=2))
