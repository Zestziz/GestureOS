"""Synthetic geometry checks for finger state detection."""

import math
import unittest

from gestureos.recognition.finger_detector import FINGERS, detect_fingers


def make_hand(raised: set[str]) -> list[tuple[float, float, float]]:
    points = [(0.0, 0.0, 0.0)] * 21
    points[0] = (0.0, 0.0, 0.0)
    for name, x, ids in zip(FINGERS[1:], (-1.5, -0.5, 0.5, 1.5),
                            ((5, 6, 7, 8), (9, 10, 11, 12),
                             (13, 14, 15, 16), (17, 18, 19, 20))):
        mcp, pip, dip, tip = ids
        points[mcp] = (x, 1, 0)
        if name in raised:
            points[pip], points[dip], points[tip] = (x, 2, 0), (x, 3, 0), (x, 4, 0)
        else:
            points[pip], points[dip], points[tip] = (x, 2, 0), (x + 0.5, 1.8, 0), (x + 1, 1.6, 0)
    points[1], points[2] = (-0.5, 0.5, 0), (-1, 0.7, 0)
    if "Thumb" in raised:
        points[3], points[4] = (-2, 0.7, 0), (-3, 0.7, 0)
    else:
        points[3], points[4] = (-1, 0.2, 0), (-0.8, -0.1, 0)
    return points


def rotate(points: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Rigid 3D rotation keeps distances and joint angles unchanged."""
    ax, ay, az = 0.8, -0.4, 1.1
    output = []
    for x, y, z in points:
        # Rotation around Z then Y then X.
        x, y = x * math.cos(az) - y * math.sin(az), x * math.sin(az) + y * math.cos(az)
        x, z = x * math.cos(ay) + z * math.sin(ay), -x * math.sin(ay) + z * math.cos(ay)
        y, z = y * math.cos(ax) - z * math.sin(ax), y * math.sin(ax) + z * math.cos(ax)
        output.append((x, y, z))
    return output


class FingerDetectorTests(unittest.TestCase):
    def test_each_finger_independently(self) -> None:
        for finger in FINGERS:
            with self.subTest(finger=finger):
                result = detect_fingers(make_hand({finger}))
                self.assertEqual(result.states[finger], "UP")
                self.assertEqual(result.raised_count, 1)

    def test_common_raised_counts_and_both_hands(self) -> None:
        for handedness in ("Left", "Right"):
            for count in range(1, 6):
                with self.subTest(hand=handedness, count=count):
                    result = detect_fingers(make_hand(set(FINGERS[:count])), handedness)
                    self.assertEqual(result.raised_count, count)
                    self.assertEqual(result.handedness, handedness)

    def test_orientation_invariant_geometry(self) -> None:
        result = detect_fingers(rotate(make_hand({"Thumb", "Middle", "Pinky"})))
        self.assertEqual(result.raised_count, 3)

    def test_missing_or_invalid_landmarks_fail_closed(self) -> None:
        for points in ([], [(float("nan"), 0, 0)] * 21):
            result = detect_fingers(points)
            self.assertEqual(result.raised_count, 0)
            self.assertTrue(all(state == "DOWN" for state in result.states.values()))


if __name__ == "__main__":
    unittest.main()
