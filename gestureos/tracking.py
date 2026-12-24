"""MediaPipe hand detection and landmark extraction."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class Hand:
    """One detected hand with 21 normalized (x, y, z) landmarks."""

    landmarks: tuple[tuple[float, float, float], ...]
    handedness: str


class HandTracker:
    """Detect up to two hands using MediaPipe's legacy Hands solution."""

    def __init__(self, max_hands: int = 2, detection_confidence: float = 0.45,
                 tracking_confidence: float = 0.45) -> None:
        if not 1 <= max_hands <= 2:
            raise ValueError("max_hands must be 1 or 2.")
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            model_complexity=0,
        )
        self._drawing = mp.solutions.drawing_utils
        self._connections = mp.solutions.hands.HAND_CONNECTIONS
        self._last_result = None
        self._smoothed: dict[str, tuple[tuple[float, float, float], ...]] = {}
        self._missing_frames: dict[str, int] = {}

    def process(self, frame: np.ndarray) -> list[Hand]:
        """Find hands in a BGR frame and return their 21 landmarks each."""
        # Run inference on a smaller copy for faster detection; coordinates stay normalized.
        height, width = frame.shape[:2]
        inference_frame = cv2.resize(frame, (width // 2, height // 2),
                                     interpolation=cv2.INTER_AREA)
        rgb_frame = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        result = self._hands.process(rgb_frame)
        self._last_result = result
        found: list[Hand] = []
        if not result.multi_hand_landmarks:
            self._age_missing(set())
            return found
        labels = result.multi_handedness or []
        visible: set[str] = set()
        for index, points in enumerate(result.multi_hand_landmarks):
            label = labels[index].classification[0].label if index < len(labels) else "Unknown"
            visible.add(label)
            raw = tuple((point.x, point.y, point.z) for point in points.landmark)
            previous = self._smoothed.get(label)
            if previous is not None and self._missing_frames.get(label, 0) < 3:
                movement = sum(
                    ((point[0] - old[0]) ** 2 + (point[1] - old[1]) ** 2) ** 0.5
                    for point, old in zip(raw, previous)
                ) / len(raw)
                alpha = min(0.90, max(0.20, 0.20 + movement * 8.0))
                coordinates = tuple(
                    tuple(old + alpha * (new - old) for old, new in zip(prior, current))
                    for prior, current in zip(previous, raw)
                )
            else:
                coordinates = raw
            self._smoothed[label] = coordinates
            self._missing_frames[label] = 0
            found.append(Hand(coordinates, label))
        self._age_missing(visible)
        return found

    def _age_missing(self, visible: set[str]) -> None:
        """Forget stale smoothing history after a short detector dropout."""
        for label in tuple(self._smoothed):
            if label not in visible:
                self._missing_frames[label] = self._missing_frames.get(label, 0) + 1
                if self._missing_frames[label] > 8:
                    self._smoothed.pop(label, None)
                    self._missing_frames.pop(label, None)

    def draw(self, frame: np.ndarray, hands: list[Hand] | None = None) -> np.ndarray:
        """Draw the smoothed hand skeleton and handedness labels."""
        result = self._last_result
        if result and result.multi_hand_landmarks:
            height, width = frame.shape[:2]
            palette = ((255, 190, 40), (50, 220, 255))
            labels = result.multi_handedness or []
            for index, points in enumerate(result.multi_hand_landmarks):
                color = palette[index % len(palette)]
                if hands is not None and index < len(hands):
                    pixels = [(int(point[0] * width), int(point[1] * height))
                              for point in hands[index].landmarks]
                    label = hands[index].handedness
                else:
                    pixels = [(int(p.x * width), int(p.y * height)) for p in points.landmark]
                    label = labels[index].classification[0].label if index < len(labels) else "Hand"
                for start, end in self._connections:
                    cv2.line(frame, pixels[start], pixels[end], (20, 25, 30), 6, cv2.LINE_AA)
                    cv2.line(frame, pixels[start], pixels[end], color, 3, cv2.LINE_AA)
                for x, y in pixels:
                    cv2.circle(frame, (x, y), 6, (15, 20, 25), -1, cv2.LINE_AA)
                    cv2.circle(frame, (x, y), 4, (245, 250, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (x, y), 2, color, -1, cv2.LINE_AA)
                xs, ys = zip(*pixels)
                origin = (max(10, min(xs)), max(28, min(ys) - 12))
                cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                            (15, 20, 25), 4, cv2.LINE_AA)
                cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                            color, 2, cv2.LINE_AA)
        return frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
