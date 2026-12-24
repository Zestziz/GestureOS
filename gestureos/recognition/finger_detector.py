"""Classify individual finger extension from hand landmark geometry."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees, isfinite, sqrt
from typing import Mapping, Sequence

FingerState = str
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


@dataclass(frozen=True)
class FingerResult:
    """Finger states and raised-finger count for one detected hand."""

    handedness: str
    states: Mapping[str, FingerState]
    raised_count: int


Point = Sequence[float]


def _distance(a: Point, b: Point) -> float:
    return sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _joint_angle(a: Point, joint: Point, c: Point) -> float | None:
    """Return the 3D angle at joint in degrees, or None for degenerate points."""
    first = [float(x) - float(y) for x, y in zip(a, joint)]
    second = [float(x) - float(y) for x, y in zip(c, joint)]
    lengths = (_distance(a, joint), _distance(c, joint))
    if min(lengths) < 1e-6:
        return None
    cosine = sum(x * y for x, y in zip(first, second)) / (lengths[0] * lengths[1])
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def _valid(landmarks: Sequence[Point]) -> bool:
    return len(landmarks) == 21 and all(
        len(point) >= 3 and all(isfinite(float(value)) for value in point[:3])
        for point in landmarks
    )


def detect_fingers(landmarks: Sequence[Point], handedness: str = "Unknown") -> FingerResult:
    """Classify five fingers using 3D joint angles and wrist-relative reach.

    Invalid or ambiguous landmark sets safely return all fingers DOWN. Landmark
    indices follow the MediaPipe Hands convention; handedness is preserved as
    supplied, so the function is independent of camera mirroring and UI.
    """
    if not _valid(landmarks):
        return FingerResult(handedness, {name: "DOWN" for name in FINGERS}, 0)

    points = [tuple(float(value) for value in point[:3]) for point in landmarks]
    wrist = points[0]
    states: dict[str, FingerState] = {}
    # MCP, PIP, DIP, TIP indices for index through pinky.
    for name, mcp, pip, dip, tip in zip(FINGERS[1:], (5, 9, 13, 17),
                                        (6, 10, 14, 18), (7, 11, 15, 19),
                                        (8, 12, 16, 20)):
        pip_angle = _joint_angle(points[mcp], points[pip], points[dip])
        dip_angle = _joint_angle(points[pip], points[dip], points[tip])
        # Compare fingertip reach with its MCP (finger base), not the PIP.
        # A curled fist may still put the tip farther from the wrist than PIP.
        reaches = _distance(points[tip], wrist) > _distance(points[mcp], wrist) * 1.12
        states[name] = "UP" if pip_angle is not None and dip_angle is not None \
            and pip_angle >= 140 and dip_angle >= 135 and reaches else "DOWN"

    # Thumb extension is assessed at IP and by reach from its MCP, independent
    # of whether it points left or right in the image.
    thumb_angle = _joint_angle(points[2], points[3], points[4])
    thumb_up = (thumb_angle is not None and thumb_angle >= 140
                and _distance(points[4], wrist) > _distance(points[2], wrist) * 1.08)
    states["Thumb"] = "UP" if thumb_up else "DOWN"
    ordered = {name: states[name] for name in FINGERS}
    return FingerResult(handedness, ordered, sum(state == "UP" for state in ordered.values()))
