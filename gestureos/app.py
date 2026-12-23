"""Run the live hand tracking preview."""

from __future__ import annotations

import time

import cv2

from gestureos.camera import Camera
from gestureos.recognition.finger_detector import detect_fingers
from gestureos.tracking import HandTracker


def main() -> None:
    """Capture frames, track hands, and show landmarks with live FPS."""
    try:
        with Camera() as camera, HandTracker() as tracker:
            previous = time.perf_counter()
            smoothed_fps = 0.0
            while True:
                frame = camera.read()
                hands = tracker.process(frame)
                tracker.draw(frame)
                now = time.perf_counter()
                instant_fps = 1.0 / max(now - previous, 1e-9)
                smoothed_fps = instant_fps if smoothed_fps == 0 else 0.88 * smoothed_fps + 0.12 * instant_fps
                previous = now
                cv2.rectangle(frame, (12, 12), (190, 58), (22, 27, 34), -1)
                cv2.putText(frame, f"GESTUREOS  |  {smoothed_fps:.0f} FPS", (23, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.57, (110, 235, 175), 2, cv2.LINE_AA)
                for index, hand in enumerate(hands):
                    result = detect_fingers(hand.landmarks, hand.handedness)
                    top = 76 + index * 116
                    cv2.rectangle(frame, (12, top), (310, top + 104), (22, 27, 34), -1)
                    cv2.putText(frame, f"{result.handedness} hand  |  {result.raised_count}/5 UP",
                                (22, top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                                (110, 235, 175), 2, cv2.LINE_AA)
                    summary = "  ".join(f"{name[:1]}:{state}" for name, state in result.states.items())
                    cv2.putText(frame, summary, (22, top + 59), cv2.FONT_HERSHEY_SIMPLEX,
                                0.48, (235, 240, 245), 1, cv2.LINE_AA)
                    cv2.putText(frame, "Thumb  Index  Middle  Ring  Pinky", (22, top + 84),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 170, 180), 1, cv2.LINE_AA)
                cv2.imshow("GestureOS - Hand Tracking", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except (RuntimeError, OSError) as error:
        print(f"GestureOS: {error}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
