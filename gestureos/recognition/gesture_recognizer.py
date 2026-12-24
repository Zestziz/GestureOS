"""Rule-based, per-hand recognition for the initial GestureOS gestures."""

from __future__ import annotations

from dataclasses import dataclass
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
    # Prioritize an actual thumb-index contact over extension pattern.
    if pinch_ratio < 0.34:
        return GestureResult("PINCH", handedness, min(0.99, 0.90 + (0.34 - pinch_ratio)), metadata)

    if raised == {"Thumb", "Index", "Middle", "Ring", "Pinky"}:
        return GestureResult("OPEN_PALM", handedness, 0.96, metadata)
    if raised == {"Index"}:
        return GestureResult("POINT", handedness, 0.90, metadata)
    if raised == {"Index", "Middle"}:
        return GestureResult("PEACE_SIGN", handedness, 0.92, metadata)
    if raised == {"Index", "Middle", "Ring"}:
        return GestureResult("THREE_FINGERS", handedness, 0.90, metadata)

    other_fingers_down = not (raised - {"Thumb"})
    thumb_angle = _joint_angle(points[2], points[3], points[4])
    if other_fingers_down and thumb_angle is not None and thumb_angle >= 145:
        # Palm axis is wrist -> middle MCP. Project thumb direction onto it;
        # positive points toward the fingertips, negative toward the wrist.
        axis = [points[9][i] - points[0][i] for i in range(3)]
        thumb = [points[4][i] - points[2][i] for i in range(3)]
        axis_len = sqrt(sum(value * value for value in axis))
        thumb_len = sqrt(sum(value * value for value in thumb))
        if axis_len < 1e-6 or thumb_len < 1e-6:
            return unknown(reason="ambiguous_thumb_axis", **metadata)
        alignment = sum(a * b for a, b in zip(axis, thumb)) / (axis_len * thumb_len)
        metadata["thumb_axis_alignment"] = round(alignment, 3)
        if alignment >= 0.55 and "Thumb" in raised:
            return GestureResult("THUMBS_UP", handedness, min(0.94, 0.70 + alignment * 0.25), metadata)
        if alignment <= -0.55:
            return GestureResult("THUMBS_DOWN", handedness, min(0.94, 0.70 - alignment * 0.25), metadata)
        if abs(alignment) < 0.55:
            return unknown(reason="thumb_not_aligned", **metadata)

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
