"""
Phase 4 — Train the ML Classifier
Trains a Random Forest on collected data, evaluates it,
and saves the model + label encoder to disk.

Also trains a lightweight LSTM if TensorFlow is available.

Usage:
  python phase4_train_model.py
  python phase4_train_model.py --csv data/drum_dataset.csv
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

FEATURE_COLS = [
    "hand_label", "tip_id",
    "pos_x_norm", "pos_y_norm",
    "vel_x", "vel_y",
    "acc_x", "acc_y",
    "speed", "angle",
]

# Sequence length for LSTM (frames)
SEQ_LEN = 10


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data(csv_path: str):
    df = pd.read_csv(csv_path)
    print(f"\nLoaded {len(df)} samples from {csv_path}")
    print(df["label"].value_counts().to_string())

    X = df[FEATURE_COLS].values.astype(np.float32)
    y_raw = df["label"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    return X, y, le


# ── Random Forest ─────────────────────────────────────────────────────────────
def train_random_forest(X_train, X_test, y_train, y_test, le):
    print("\n─── Random Forest ───")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    acc = rf.score(X_test, y_test)
    print(f"Test accuracy: {acc:.3f}")

    cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")
    print(f"5-fold CV:     {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    y_pred = rf.predict(X_test)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=le.classes_)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Random Forest — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "rf_confusion_matrix.png", dpi=120)
    plt.close()
    print(f"Confusion matrix saved → {MODELS_DIR}/rf_confusion_matrix.png")

    # Feature importance
    importances = rf.feature_importances_
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(FEATURE_COLS, importances, color="#378ADD")
    ax.set_xlabel("Importance")
    ax.set_title("Feature importances")
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "rf_feature_importance.png", dpi=120)
    plt.close()

    return rf


# ── LSTM (optional upgrade) ───────────────────────────────────────────────────
def build_sequences(X, y, seq_len):
    """Slide a window over the feature array to create sequences."""
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i: i + seq_len])
        ys.append(y[i + seq_len - 1])
    return np.array(Xs), np.array(ys)


def train_lstm(X, y, le, n_features):
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, callbacks
    except ImportError:
        print("\nTensorFlow not available — skipping LSTM.")
        return None

    print("\n─── LSTM ───")

    Xs, ys = build_sequences(X, y, SEQ_LEN)
    X_tr, X_te, y_tr, y_te = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=42)

    n_classes = len(le.classes_)

    model = tf.keras.Sequential([
        layers.Input(shape=(SEQ_LEN, n_features)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    cb = [
        callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(patience=5, factor=0.5),
    ]

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_te, y_te),
        epochs=80,
        batch_size=32,
        callbacks=cb,
        verbose=0,
    )

    _, acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"LSTM test accuracy: {acc:.3f}")

    # Training curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history.history["accuracy"],     label="train", color="#378ADD")
    ax.plot(history.history["val_accuracy"], label="val",   color="#D85A30")
    ax.set_title("LSTM training curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "lstm_training_curve.png", dpi=120)
    plt.close()

    return model


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/drum_dataset.csv")
    args = parser.parse_args()

    X, y, le = load_data(args.csv)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    # ── Random Forest (primary model) ─────────────────────────────────────────
    rf = train_random_forest(X_train, X_test, y_train, y_test, le)
    joblib.dump(rf,     MODELS_DIR / "random_forest.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(le,     MODELS_DIR / "label_encoder.joblib")
    print(f"\nRandom Forest saved → {MODELS_DIR}/random_forest.joblib")

    # ── LSTM (optional) ───────────────────────────────────────────────────────
    lstm = train_lstm(X_scaled, y, le, n_features=len(FEATURE_COLS))
    if lstm:
        lstm.save(MODELS_DIR / "lstm_model.keras")
        print(f"LSTM saved        → {MODELS_DIR}/lstm_model.keras")

    print("\nTraining complete!\n")


if __name__ == "__main__":
    main()
