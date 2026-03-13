"""
Phase 3 — Data Collection & Labeling
Records hand motion features while you mime drumming.

Controls (hold the key while making the gesture):
  1 — snare
  2 — hi-hat
  3 — kick  (use foot or exaggerated wrist drop)
  4 — crash
  5 — tom
  0 — idle  (no hit — important negative class!)
  S — save CSV and quit
  Q — quit without saving

Tips:
  - Do 3–5 reps of each hit per session
  - Vary speed and height for robustness
  - Record at least ~200 samples per class
"""

import cv2
import csv
import time
import numpy as np
from pathlib import Path
from phase2_hand_tracking import HandTracker, INDEX_TIP, MIDDLE_TIP

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_CSV = Path("data/drum_dataset.csv")
OUTPUT_CSV.parent.mkdir(exist_ok=True)

LABEL_MAP = {
    ord("1"): "snare",
    ord("2"): "hi_hat",
    ord("3"): "kick",
    ord("4"): "crash",
    ord("5"): "tom",
    ord("0"): "idle",
}

COLORS = {
    "snare":  (80,  180, 255),
    "hi_hat": (80,  255, 180),
    "kick":   (255, 130,  80),
    "crash":  (200,  80, 255),
    "tom":    (255, 220,  80),
    "idle":   (160, 160, 160),
}

FEATURE_COLS = [
    "timestamp",
    "hand_label",        # Left / Right  (encoded as 0/1)
    "tip_id",            # 8 = index, 12 = middle
    "pos_x_norm",        # 0–1 normalised screen position
    "pos_y_norm",
    "vel_x",
    "vel_y",
    "acc_x",
    "acc_y",
    "speed",
    "angle",
    "label",
]


def extract_features(hand_data, tip_id, frame_w, frame_h):
    """Convert HandTracker output → flat feature row (without label)."""
    m = hand_data["motion"].get(tip_id)
    if m is None:
        return None

    px, py = m["pos"]
    vx, vy = m["vel"]
    ax, ay = m["acc"]
    speed  = m["speed"]
    angle  = hand_data["angle"]
    hand_lr = 0 if hand_data["label"] == "Left" else 1

    return [
        time.time(),
        hand_lr,
        tip_id,
        round(px / frame_w, 4),
        round(py / frame_h, 4),
        round(vx, 3),
        round(vy, 3),
        round(ax, 3),
        round(ay, 3),
        round(speed, 3),
        round(angle, 3),
    ]


def draw_hud(frame, current_label, counts):
    h, w = frame.shape[:2]

    # Current label pill
    color = COLORS.get(current_label or "idle", (160, 160, 160))
    text  = f"Recording: {current_label or 'NONE'}"
    cv2.rectangle(frame, (8, 8), (300, 44), (30, 30, 30), -1)
    cv2.putText(frame, text, (14, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # Sample counts per class
    y = 70
    cv2.putText(frame, "Samples:", (8, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    y += 20
    for lbl, cnt in counts.items():
        bar_w = min(int(cnt * 0.5), 200)
        c = COLORS[lbl]
        cv2.rectangle(frame, (8, y), (8 + bar_w, y + 14), c, -1)
        cv2.putText(frame, f"{lbl}: {cnt}", (214, y + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)
        y += 20

    # Key guide
    guide = "[1]snare [2]hi-hat [3]kick [4]crash [5]tom [0]idle  [S]save [Q]quit"
    cv2.putText(frame, guide, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)


def main():
    cap     = cv2.VideoCapture(0)
    tracker = HandTracker()

    rows: list[list] = []
    counts = {lbl: 0 for lbl in ["snare", "hi_hat", "kick", "crash", "tom", "idle"]}
    current_label = None

    print("Phase 3 — Data Collection | Keys: 1–5 = drum class, 0 = idle, S = save, Q = quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        annotated, hands = tracker.process(frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            break
        elif key in LABEL_MAP:
            current_label = LABEL_MAP[key]

        # Record features for every detected fingertip while a key is held
        if current_label and hands:
            for hand in hands:
                for tip_id in [INDEX_TIP, MIDDLE_TIP]:
                    feats = extract_features(hand, tip_id, w, h)
                    if feats:
                        rows.append(feats + [current_label])
                        counts[current_label] = counts.get(current_label, 0) + 1

        draw_hud(annotated, current_label, counts)
        cv2.imshow("Phase 3 — Data Collection", annotated)

    # ── Save ──────────────────────────────────────────────────────────────────
    if rows and key == ord("s"):
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(FEATURE_COLS)
            writer.writerows(rows)

        total = sum(counts.values())
        print(f"\nSaved {total} samples to {OUTPUT_CSV}")
        for lbl, cnt in counts.items():
            print(f"  {lbl:<10}: {cnt}")
    else:
        print("Quit without saving.")

    tracker.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
