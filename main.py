"""
Air Drum — Main Application
Combines all phases into a real-time air drumming experience.

Requirements:
  1. Run phase3_data_collection.py and collect training data
  2. Run phase4_train_model.py to train the classifier
  3. (Optional) Run phase5_sound_engine.py to generate placeholder sounds
  4. Run this file!

Controls:
  Q     — quit
  D     — toggle debug overlay (velocities, predictions, confidence)
  Z     — toggle drum zones visibility
  R     — reload model (hot-swap after retraining)
"""

import cv2
import numpy as np
import joblib
import time
from pathlib import Path

import pygame
pygame.init()

from phase2_hand_tracking import HandTracker, INDEX_TIP, MIDDLE_TIP
from phase5_sound_engine  import SoundEngine, DrumRenderer, generate_placeholder_sounds

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_DIR   = Path("models")
SOUNDS_DIR   = Path("sounds")
FEATURE_COLS = [
    "hand_label", "tip_id",
    "pos_x_norm", "pos_y_norm",
    "vel_x", "vel_y",
    "acc_x", "acc_y",
    "speed", "angle",
]

# A downward hit must exceed this pixel/frame velocity to trigger
MIN_HIT_VELOCITY_Y  = 6
# Minimum ML confidence to accept a prediction
MIN_CONFIDENCE      = 0.55
# Cooldown between hits per fingertip (seconds)
HIT_COOLDOWN        = 0.12


# ── Model loader ─────────────────────────────────────────────────────────────
def load_model():
    rf_path = MODELS_DIR / "random_forest.joblib"
    sc_path = MODELS_DIR / "scaler.joblib"
    le_path = MODELS_DIR / "label_encoder.joblib"

    if not all(p.exists() for p in [rf_path, sc_path, le_path]):
        return None, None, None

    rf     = joblib.load(rf_path)
    scaler = joblib.load(sc_path)
    le     = joblib.load(le_path)
    print("Model loaded successfully.")
    return rf, scaler, le


def predict(rf, scaler, le, hand_data, tip_id, frame_w, frame_h):
    """Returns (predicted_label, confidence) or (None, 0)."""
    if rf is None:
        return None, 0.0

    m = hand_data["motion"].get(tip_id)
    if m is None:
        return None, 0.0

    px, py = m["pos"]
    vx, vy = m["vel"]
    ax, ay = m["acc"]
    hand_lr = 0 if hand_data["label"] == "Left" else 1

    feats = np.array([[
        hand_lr, tip_id,
        px / frame_w, py / frame_h,
        vx, vy, ax, ay,
        m["speed"], hand_data["angle"],
    ]], dtype=np.float32)

    feats_scaled = scaler.transform(feats)
    proba  = rf.predict_proba(feats_scaled)[0]
    idx    = int(np.argmax(proba))
    conf   = float(proba[idx])
    label  = le.classes_[idx]
    return label, conf


# ── Debug overlay ─────────────────────────────────────────────────────────────
def draw_debug(frame, hands, predictions):
    for hand in hands:
        for tip_id in [INDEX_TIP, MIDDLE_TIP]:
            m = hand["motion"].get(tip_id)
            if not m:
                continue
            px, py = m["pos"]
            vx, vy = m["vel"]
            lbl, conf = predictions.get((hand["hand_idx"], tip_id), ("?", 0))
            text = f"vy={vy:+.0f} | {lbl} {conf:.0%}"
            cv2.putText(frame, text, (px + 14, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 100), 1)


# ── Hit log overlay ───────────────────────────────────────────────────────────
class HitLog:
    def __init__(self, max_entries=8):
        self.entries = []   # [(time, label)]
        self.max     = max_entries

    def add(self, label):
        self.entries.append((time.time(), label))
        if len(self.entries) > self.max:
            self.entries.pop(0)

    def draw(self, frame):
        h, w = frame.shape[:2]
        now  = time.time()
        y    = h - 40
        for t, lbl in reversed(self.entries):
            age   = now - t
            alpha = max(0, 1.0 - age / 2.0)
            if alpha <= 0:
                continue
            color = tuple(int(c * alpha) for c in (200, 255, 200))
            cv2.putText(frame, lbl.upper(), (w - 130, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            y -= 22


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    # Ensure sounds exist
    if not any(SOUNDS_DIR.glob("*.wav")):
        print("No sounds found — generating placeholder beeps...")
        generate_placeholder_sounds()

    cap      = cv2.VideoCapture(0)
    tracker  = HandTracker()
    renderer = DrumRenderer()
    sound_engine = SoundEngine()
    hit_log  = HitLog()

    rf, scaler, le = load_model()
    if rf is None:
        print("\nWARNING: No trained model found. Running in zone-only mode.")
        print("  → Run phase3_data_collection.py then phase4_train_model.py first.\n")

    show_debug = False
    show_zones = True
    last_hit_time: dict[tuple, float] = {}   # (hand_idx, tip_id) → timestamp

    print("Air Drum running | Q = quit | D = debug | Z = zones | R = reload model")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        annotated, hands = tracker.process(frame)

        if show_zones:
            annotated = renderer.draw(annotated)

        predictions = {}

        for hand in hands:
            for tip_id in [INDEX_TIP, MIDDLE_TIP]:
                m = hand["motion"].get(tip_id)
                if not m:
                    continue

                vy  = m["vel"][1]
                pos = m["pos"]

                # ── Predict ───────────────────────────────────────────────
                lbl, conf = predict(rf, scaler, le, hand, tip_id, w, h)
                predictions[(hand["hand_idx"], tip_id)] = (lbl, conf)

                # ── Hit detection ─────────────────────────────────────────
                # Downward stroke + model agrees it's a hit (not idle)
                is_downstroke = vy >= MIN_HIT_VELOCITY_Y
                is_hit        = (rf is None) or (lbl != "idle" and conf >= MIN_CONFIDENCE)
                key           = (hand["hand_idx"], tip_id)
                cooldown_ok   = (time.time() - last_hit_time.get(key, 0)) >= HIT_COOLDOWN

                if is_downstroke and is_hit and cooldown_ok:
                    # Check which zone the fingertip is in
                    zone = renderer.hit_zone(pos, w, h)
                    drum = lbl if (rf is not None and lbl != "idle") else (zone.name if zone else None)

                    if drum:
                        sound_engine.play(drum)
                        renderer.flash(drum)
                        hit_log.add(drum)
                        last_hit_time[key] = time.time()

        if show_debug:
            draw_debug(annotated, hands, predictions)

        hit_log.draw(annotated)

        # Status bar
        model_status = "RF model" if rf else "zone-only"
        cv2.putText(annotated, f"Air Drum | {model_status} | D=debug Z=zones",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

        cv2.imshow("Air Drum", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            show_debug = not show_debug
        elif key == ord("z"):
            show_zones = not show_zones
        elif key == ord("r"):
            rf, scaler, le = load_model()

    tracker.release()
    sound_engine.close()
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == "__main__":
    main()
