"""Rule-based, per-hand recognition for the initial GestureOS gestures."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from math import acos, degrees, isfinite, sqrt
from typing import Mapping, Sequence

from gestureos.recognition.finger_detector import FingerResult, detect_fingers

SUPPORTED_GESTURES = (
    "OPEN_PALM", "FIST", "POINT", "PEACE_SIGN", "THUMBS_UP",
    "THUMBS_DOWN", "PINCH", "THREE_FINGERS", "UNKNOWN",
)
Point = Sequence[float]


@dataclass(frozen=True)
class GestureResult:
    """Gesture label with hand identity, confidence and useful measurements."""

    name: str
    handedness: str
    confidence: float
    metadata: Mapping[str, object]


def _distance(a: Point, b: Point) -> float:
    return sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _valid(points: Sequence[Point]) -> bool:
    return len(points) == 21 and all(
        len(point) >= 3 and all(isfinite(float(value)) for value in point[:3])
        for point in points
    )


def recognize_gesture(
    landmarks: Sequence[Point],
    handedness: str = "Unknown",
    finger_result: FingerResult | None = None,
) -> GestureResult:
    """Recognize one supported gesture, returning UNKNOWN when uncertain.

    Finger patterns classify palm, fist, point, peace and three-finger poses.
    Pinch uses scale-normalized tip distance. Thumb up/down uses the thumb's
    projection along the palm's wrist-to-middle-finger axis, making it
    independent of left/right hand and image mirroring.
    """
    unknown = lambda **info: GestureResult("UNKNOWN", handedness, 0.0, info)
    if not _valid(landmarks):
        return unknown(reason="invalid_landmarks")
    points = [tuple(float(value) for value in point[:3]) for point in landmarks]
    fingers = finger_result or detect_fingers(points, handedness)
    states = fingers.states
    raised = {name for name, state in states.items() if state == "UP"}
    palm_size = _distance(points[0], points[9])
    if palm_size < 1e-6:
        return unknown(reason="degenerate_palm")

    pinch_ratio = _distance(points[4], points[8]) / palm_size
    metadata: dict[str, object] = {
        "finger_states": dict(states),
        "raised_fingers": fingers.raised_count,
        "pinch_ratio": round(pinch_ratio, 3),
    }
    curled_fingers = _four_fingers_curled(points, palm_size)
    metadata["curled_fingers"] = curled_fingers
    thumb_vertical_alignment = _thumb_vertical_alignment(points)
    metadata["thumb_vertical_alignment"] = round(thumb_vertical_alignment, 3)
    # Prioritize an actual thumb-index contact over extension pattern.
    if pinch_ratio < 0.34:
        return GestureResult("PINCH", handedness, min(0.99, 0.90 + (0.34 - pinch_ratio)), metadata)

    # Fist geometry is more reliable than the thumb state: the thumb commonly
    # rests across the curled fingers and may be reported as extended.
    thumb_is_vertical = abs(thumb_vertical_alignment) >= 0.60
    if curled_fingers and not thumb_is_vertical:
        return GestureResult("FIST", handedness, 0.94, metadata)

    if raised == {"Thumb", "Index", "Middle", "Ring", "Pinky"}:
        return GestureResult("OPEN_PALM", handedness, 0.96, metadata)
    # Thumb posture varies naturally for pointing and counting poses. Match the
    # three non-thumb fingers exactly instead of rejecting those common forms.
    if raised <= {"Index", "Thumb"} and "Index" in raised:
        return GestureResult("POINT", handedness, 0.90, metadata)
    if raised <= {"Index", "Middle", "Thumb"} and {"Index", "Middle"} <= raised:
        return GestureResult("PEACE_SIGN", handedness, 0.92, metadata)
    if raised <= {"Index", "Middle", "Ring", "Thumb"} \
            and {"Index", "Middle", "Ring"} <= raised:
        return GestureResult("THREE_FINGERS", handedness, 0.90, metadata)

    other_fingers_down = not (raised - {"Thumb"})
    thumb_angle = _joint_angle(points[2], points[3], points[4])
    if other_fingers_down and thumb_angle is not None and thumb_angle >= 132:
        # Prefer the image's vertical axis for the semantic up/down direction.
        # Fall back to the palm axis if the thumb is nearly horizontal onscreen.
        if _distance(points[4], points[2]) < 1e-6:
            return unknown(reason="ambiguous_thumb_axis", **metadata)
        vertical_alignment = thumb_vertical_alignment
        if vertical_alignment >= 0.60:
            return GestureResult("THUMBS_UP", handedness,
                                 min(0.94, 0.70 + vertical_alignment * 0.25), metadata)
        if vertical_alignment <= -0.60:
            return GestureResult("THUMBS_DOWN", handedness,
                                 min(0.94, 0.70 - vertical_alignment * 0.25), metadata)

    if not raised:
        return GestureResult("FIST", handedness, 0.94, metadata)

    return unknown(reason="unsupported_or_ambiguous_pose", **metadata)


def _joint_angle(a: Point, joint: Point, c: Point) -> float | None:
    """Return 3D joint angle for extension checks."""
    first = [float(x) - float(y) for x, y in zip(a, joint)]
    second = [float(x) - float(y) for x, y in zip(c, joint)]
    first_len = sqrt(sum(value * value for value in first))
    second_len = sqrt(sum(value * value for value in second))
    if min(first_len, second_len) < 1e-6:
        return None
    cosine = sum(x * y for x, y in zip(first, second)) / (first_len * second_len)
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def _four_fingers_curled(points: Sequence[Point], palm_size: float) -> bool:
    """Detect a fist from four fingertip curls, robust to thumb placement."""
    wrist = points[0]
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12),
                               (13, 14, 15, 16), (17, 18, 19, 20)):
        angle = _joint_angle(points[mcp], points[pip], points[dip])
        reach = _distance(points[tip], wrist) / palm_size
        if angle is None or angle > 155 or reach > 1.65:
            return False
    return True


def _thumb_vertical_alignment(points: Sequence[Point]) -> float:
    """Return signed thumb direction against screen vertical (up is positive)."""
    thumb_len = _distance(points[2], points[4])
    if thumb_len < 1e-6:
        return 0.0
    return (float(points[2][1]) - float(points[4][1])) / thumb_len


class GestureRecognizer:
    """Small per-hand temporal vote that reduces one-frame gesture flicker."""

    def __init__(self, window: int = 3, votes_required: int = 2) -> None:
        if window < 1 or not 1 <= votes_required <= window:
            raise ValueError("votes_required must be between 1 and window.")
        self._window = window
        self._votes_required = votes_required
        self._history: dict[str, deque[GestureResult]] = {}

    def recognize(self, landmarks: Sequence[Point], handedness: str = "Unknown",
                  finger_result: FingerResult | None = None) -> GestureResult:
        """Return a temporally stabilized result for one hand."""
        current = recognize_gesture(landmarks, handedness, finger_result)
        history = self._history.setdefault(handedness, deque(maxlen=self._window))
        history.append(current)
        counts: dict[str, int] = {}
        for result in history:
            counts[result.name] = counts.get(result.name, 0) + 1
        winner, votes = max(counts.items(), key=lambda item: item[1])
        if votes < self._votes_required:
            return GestureResult("UNKNOWN", handedness, 0.0,
                                 {"reason": "stabilizing", "candidate": current.name,
                                  "votes": votes, "window": self._window})
        latest = next(item for item in reversed(history) if item.name == winner)
        return GestureResult(latest.name, handedness, latest.confidence,
                             {**latest.metadata, "stability_votes": votes,
                              "stability_window": self._window})
