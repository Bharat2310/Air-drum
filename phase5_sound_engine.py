"""
Phase 5 — Sound Engine & Drum Zone Renderer
Defines virtual drum pad zones drawn on the camera frame
and triggers pygame sounds when hits are detected.

Place your drum samples in the sounds/ folder:
  sounds/snare.wav
  sounds/hi_hat.wav
  sounds/kick.wav
  sounds/crash.wav
  sounds/tom.wav

Free samples: freesound.org or use the generate_placeholder_sounds()
helper below (generates simple beeps for testing).
"""

import cv2
import numpy as np
import pygame
from pathlib import Path
from dataclasses import dataclass

# ── Drum zone definitions ─────────────────────────────────────────────────────
# Positions are (x1_frac, y1_frac, x2_frac, y2_frac) — fractions of frame size
# so they adapt to any resolution.

@dataclass
class DrumZone:
    name:   str
    x1f:    float
    y1f:    float
    x2f:    float
    y2f:    float
    color:  tuple      # BGR
    sound_path: str

DRUM_ZONES = [
    DrumZone("hi_hat", 0.65, 0.15, 0.90, 0.42, (80,  255, 180), "sounds/hi_hat.wav"),
    DrumZone("crash",  0.05, 0.10, 0.30, 0.35, (200,  80, 255), "sounds/crash.wav"),
    DrumZone("snare",  0.30, 0.40, 0.55, 0.70, (80,  180, 255), "sounds/snare.wav"),
    DrumZone("tom",    0.60, 0.38, 0.85, 0.65, (255, 220,  80), "sounds/tom.wav"),
    DrumZone("kick",   0.20, 0.68, 0.70, 0.92, (255, 130,  80), "sounds/kick.wav"),
]


class SoundEngine:
    def __init__(self, sounds_dir: str = "sounds"):
        pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=256)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(16)

        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._last_hit: dict[str, float] = {}  # debounce
        self._DEBOUNCE_MS = 80

        for zone in DRUM_ZONES:
            path = Path(zone.sound_path)
            if path.exists():
                try:
                    self._sounds[zone.name] = pygame.mixer.Sound(str(path))
                    print(f"  ✓ Loaded {path}")
                except Exception as e:
                    print(f"  ✗ Failed to load {path}: {e}")
            else:
                print(f"  ! Missing {path} — run generate_placeholder_sounds() first")

    def play(self, drum_name: str):
        """Play a drum sound with debounce to avoid rapid re-triggers."""
        now = pygame.time.get_ticks()
        last = self._last_hit.get(drum_name, 0)
        if now - last < self._DEBOUNCE_MS:
            return
        self._last_hit[drum_name] = now

        sound = self._sounds.get(drum_name)
        if sound:
            channel = pygame.mixer.find_channel(force=True)
            channel.play(sound)

    def close(self):
        pygame.mixer.quit()


class DrumRenderer:
    """Draws drum zones on a frame and checks if a point is inside."""

    def __init__(self, zones=DRUM_ZONES):
        self.zones = zones
        self._active: dict[str, int] = {}   # zone_name → flash countdown (frames)

    def pixel_rect(self, zone: DrumZone, w: int, h: int):
        return (
            int(zone.x1f * w), int(zone.y1f * h),
            int(zone.x2f * w), int(zone.y2f * h),
        )

    def hit_zone(self, point_xy: tuple, w: int, h: int):
        """Returns the DrumZone the point falls inside, or None."""
        px, py = point_xy
        for zone in self.zones:
            x1, y1, x2, y2 = self.pixel_rect(zone, w, h)
            if x1 <= px <= x2 and y1 <= py <= y2:
                return zone
        return None

    def flash(self, zone_name: str, frames: int = 6):
        """Trigger a visual flash on a zone."""
        self._active[zone_name] = frames

    def draw(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        overlay = frame.copy()

        for zone in self.zones:
            x1, y1, x2, y2 = self.pixel_rect(zone, w, h)
            is_active = self._active.get(zone.name, 0) > 0

            # Fill
            alpha  = 0.45 if is_active else 0.12
            color  = zone.color if not is_active else (255, 255, 255)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

            # Blend
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

            # Border
            thickness = 2 if is_active else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), zone.color, thickness)

            # Label
            cv2.putText(
                frame, zone.name.upper(),
                (x1 + 6, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, zone.color, 1,
            )

            # Tick down flash counter
            if is_active:
                self._active[zone.name] -= 1

        return frame


# ── Placeholder sound generator (beeps for testing) ───────────────────────────
def generate_placeholder_sounds(sounds_dir="sounds"):
    """Generate simple sine-wave beep WAV files for testing without real samples."""
    import wave, struct, math
    Path(sounds_dir).mkdir(exist_ok=True)

    # (name, freq_hz, duration_s, amplitude)
    specs = [
        ("snare",  250, 0.12, 0.6),
        ("hi_hat", 800, 0.07, 0.4),
        ("kick",   80,  0.20, 0.8),
        ("crash",  400, 0.30, 0.5),
        ("tom",    160, 0.15, 0.7),
    ]

    RATE = 44100
    for name, freq, dur, amp in specs:
        path = Path(sounds_dir) / f"{name}.wav"
        n_frames = int(RATE * dur)

        with wave.open(str(path), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(RATE)

            frames = []
            for i in range(n_frames):
                t = i / RATE
                fade = max(0.0, 1.0 - t / dur)     # linear fade out
                val = amp * fade * math.sin(2 * math.pi * freq * t)
                frames.append(struct.pack("<h", int(val * 32767)))

            wf.writeframes(b"".join(frames))

        print(f"  Generated {path}")


if __name__ == "__main__":
    print("Generating placeholder sounds...")
    generate_placeholder_sounds()
    print("Done. Place real .wav samples in sounds/ for best results.\n")
