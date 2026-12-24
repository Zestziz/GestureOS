"""Run the live hand tracking preview."""

from __future__ import annotations

import time

import cv2

from gestureos.camera import Camera
from gestureos.recognition.finger_detector import detect_fingers
from gestureos.recognition.gesture_recognizer import GestureRecognizer
from gestureos.tracking import HandTracker


def main() -> None:
    """Capture frames, track hands, and show landmarks with live FPS."""
    try:
        with Camera() as camera, HandTracker() as tracker:
            gesture_recognizer = GestureRecognizer(window=5, votes_required=3)
            previous = time.perf_counter()
            smoothed_fps = 0.0
            while True:
                frame = camera.read()
                hands = tracker.process(frame)
                tracker.draw(frame, hands)
                now = time.perf_counter()
                instant_fps = 1.0 / max(now - previous, 1e-9)
                smoothed_fps = instant_fps if smoothed_fps == 0 else 0.88 * smoothed_fps + 0.12 * instant_fps
                previous = now
                panel_width = min(356, frame.shape[1] - 24)
                panel_x = frame.shape[1] - panel_width - 12
                header = frame[12:58, panel_x:panel_x + panel_width]
                if header.size:
                    tint = header.copy()
                    cv2.rectangle(tint, (0, 0), (panel_width - 1, 45), (23, 30, 39), -1)
                    cv2.addWeighted(tint, 0.84, header, 0.16, 0, header)
                    cv2.putText(frame, f"GESTUREOS     {smoothed_fps:.0f} FPS",
                                (panel_x + 15, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                                (125, 240, 190), 2, cv2.LINE_AA)
                for index, hand in enumerate(hands):
                    result = detect_fingers(hand.landmarks, hand.handedness)
                    gesture = gesture_recognizer.recognize(hand.landmarks, hand.handedness, result)
                    top = 70 + index * 106
                    x1, x2 = panel_x, panel_x + panel_width
                    card = frame[top:top + 94, x1:x2]
                    if card.size:
                        tint = card.copy()
                        cv2.rectangle(tint, (0, 0), (panel_width - 1, 93), (23, 30, 39), -1)
                        cv2.addWeighted(tint, 0.82, card, 0.18, 0, card)
                        cv2.rectangle(frame, (x1, top), (x2 - 1, top + 93),
                                      (70, 82, 94), 1, cv2.LINE_AA)
                    title = f"{result.handedness.upper()}  |  {gesture.name}"
                    cv2.putText(frame, title, (x1 + 13, top + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (125, 240, 190), 2, cv2.LINE_AA)
                    cv2.putText(frame, f"{result.raised_count}/5 raised  |  {gesture.confidence:.0%}",
                                (x1 + 13, top + 46), cv2.FONT_HERSHEY_SIMPLEX,
                                0.42, (210, 220, 230), 1, cv2.LINE_AA)
                    for finger_index, (name, state) in enumerate(result.states.items()):
                        color = (125, 240, 190) if state == "UP" else (160, 170, 184)
                        cv2.putText(frame, f"{name[:1]} {state}",
                                    (x1 + 13 + finger_index * 67, top + 78),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)
                cv2.imshow("GestureOS - Hand Tracking", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except (RuntimeError, OSError) as error:
        print(f"GestureOS: {error}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
