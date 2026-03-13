"""
Phase 2 — Real-time hand tracking with MediaPipe
Detects hand landmarks and computes fingertip velocity/acceleration.
Run this to verify tracking before data collection.

Controls:
  Q — quit
"""

import cv2
import mediapipe as mp
import numpy as np

# ── MediaPipe setup ────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

# Landmark indices we care about
FINGERTIPS   = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips
INDEX_TIP    = 8
MIDDLE_TIP   = 12
WRIST        = 0


class HandTracker:
    def __init__(self, max_hands=2, min_detection=0.7, min_tracking=0.6):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection,
            min_tracking_confidence=min_tracking,
        )
        # Store previous fingertip positions for velocity calculation
        # Structure: {hand_idx: {landmark_id: (x, y)}}
        self._prev_positions = {}
        self._prev_velocities = {}

    def process(self, frame_bgr):
        """
        Process a BGR frame. Returns:
          - annotated frame (BGR)
          - list of HandData dicts (one per detected hand)
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True
        frame_out = frame_bgr.copy()

        hand_data_list = []

        if not results.multi_hand_landmarks:
            self._prev_positions.clear()
            self._prev_velocities.clear()
            return frame_out, hand_data_list

        for idx, (hand_lms, handedness) in enumerate(
            zip(results.multi_hand_landmarks, results.multi_handedness)
        ):
            # Draw skeleton
            mp_draw.draw_landmarks(
                frame_out,
                hand_lms,
                mp_hands.HAND_CONNECTIONS,
                mp_style.get_default_hand_landmarks_style(),
                mp_style.get_default_hand_connections_style(),
            )

            label = handedness.classification[0].label  # "Left" / "Right"

            # Pixel coordinates for each landmark
            coords = {}
            for lm_id, lm in enumerate(hand_lms.landmark):
                coords[lm_id] = (int(lm.x * w), int(lm.y * h))

            # Compute velocity & acceleration for index + middle fingertips
            motion = {}
            for tip_id in [INDEX_TIP, MIDDLE_TIP]:
                cx, cy = coords[tip_id]
                key = (idx, tip_id)

                prev_pos = self._prev_positions.get(key, (cx, cy))
                vx = cx - prev_pos[0]
                vy = cy - prev_pos[1]  # positive = moving DOWN on screen

                prev_vel = self._prev_velocities.get(key, (0, 0))
                ax = vx - prev_vel[0]
                ay = vy - prev_vel[1]

                motion[tip_id] = {
                    "pos": (cx, cy),
                    "vel": (vx, vy),
                    "acc": (ax, ay),
                    "speed": float(np.hypot(vx, vy)),
                }

                self._prev_positions[key]  = (cx, cy)
                self._prev_velocities[key] = (vx, vy)

            # Wrist angle (hand tilt) — vector from wrist to middle finger base
            wrist  = coords[WRIST]
            mf_base = coords[9]
            angle = float(np.degrees(
                np.arctan2(mf_base[1] - wrist[1], mf_base[0] - wrist[0])
            ))

            hand_data = {
                "hand_idx":  idx,
                "label":     label,
                "coords":    coords,
                "motion":    motion,
                "angle":     angle,
                "wrist":     wrist,
            }
            hand_data_list.append(hand_data)

            # ── HUD overlay ────────────────────────────────────────────────
            for tip_id in [INDEX_TIP, MIDDLE_TIP]:
                tip_name = "idx" if tip_id == INDEX_TIP else "mid"
                m = motion[tip_id]
                px, py = m["pos"]
                vy = m["vel"][1]

                color = (0, 200, 80) if vy > 3 else (200, 80, 0)
                cv2.circle(frame_out, (px, py), 10, color, -1)

                cv2.putText(
                    frame_out,
                    f"{tip_name} vy={vy:+.0f}",
                    (px + 12, py),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                )

            cv2.putText(
                frame_out,
                f"{label} hand | angle={angle:.0f}deg",
                (wrist[0] - 40, wrist[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1,
            )

        return frame_out, hand_data_list

    def release(self):
        self.hands.close()


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    cap     = cv2.VideoCapture(0)
    tracker = HandTracker()

    print("Phase 2 — Hand Tracking | Press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera read failed.")
            break

        frame = cv2.flip(frame, 1)   # mirror for natural feel
        annotated, hands = tracker.process(frame)

        # Status bar
        cv2.putText(
            annotated,
            f"Hands detected: {len(hands)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1,
        )

        cv2.imshow("Phase 2 — Hand Tracking", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tracker.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
