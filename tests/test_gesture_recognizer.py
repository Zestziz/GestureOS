"""Rule-based gesture recognizer coverage using synthetic landmarks."""

import math
import unittest

from gestureos.recognition.finger_detector import FINGERS, FingerResult
from gestureos.recognition.gesture_recognizer import GestureRecognizer, recognize_gesture


def pose(thumb_tip: tuple[float, float, float] = (-0.5, 1.6, 0.0),
         pinch: bool = False) -> list[tuple[float, float, float]]:
    points = [(0.0, 0.0, 0.0)] * 21
    points[0] = (0.0, 0.0, 0.0)
    points[2] = (-0.5, 0.5, 0.0)
    points[4] = (-0.58, 0.42, 0.0) if pinch else thumb_tip
    points[3] = (-0.54, 0.46, 0.0) if pinch else (
        (points[2][0] + thumb_tip[0]) / 2,
        (points[2][1] + thumb_tip[1]) / 2,
        (points[2][2] + thumb_tip[2]) / 2,
    )
    points[8] = (-0.6, 0.4, 0.0) if pinch else (0.5, 1.8, 0.0)
    points[9] = (0.0, 1.0, 0.0)
    return points


def result(raised: set[str], hand: str = "Left") -> FingerResult:
    return FingerResult(hand, {name: "UP" if name in raised else "DOWN" for name in FINGERS}, len(raised))


def curled_hand(thumb_tip: tuple[float, float, float]) -> list[tuple[float, float, float]]:
    points = pose(thumb_tip)
    for x, ids in zip((-1.2, -0.4, 0.4, 1.2),
                      ((5, 6, 7, 8), (9, 10, 11, 12),
                       (13, 14, 15, 16), (17, 18, 19, 20))):
        mcp, pip, dip, tip = ids
        points[mcp] = (x, 1.0, 0.0)
        points[pip] = (x, 2.0, 0.0)
        points[dip] = (x + 0.6, 1.8, 0.0)
        points[tip] = (x + 0.7, 1.4, 0.0)
    points[9] = (0.0, 1.0, 0.0)
    return points


def rotate_and_scale(points: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    output = []
    angle = 1.1
    for x, y, z in points:
        x, y = x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle)
        output.append((x * 2.5, y * 2.5, z * 2.5))
    return output


class GestureRecognizerTests(unittest.TestCase):
    def test_all_eight_gestures(self) -> None:
        cases = (
            (pose(), set(FINGERS), "OPEN_PALM"),
            (pose((-0.3, 0.4, 0)), set(), "FIST"),
            (pose(), {"Index"}, "POINT"),
            (pose(), {"Index", "Middle"}, "PEACE_SIGN"),
            (pose((-0.5, -1.0, 0)), {"Thumb"}, "THUMBS_UP"),
            (pose((-0.5, 1.6, 0)), {"Thumb"}, "THUMBS_DOWN"),
            (pose((-0.5, 1.6, 0)), set(), "THUMBS_DOWN"),
            (pose(pinch=True), {"Thumb", "Index"}, "PINCH"),
            (pose(), {"Index", "Middle", "Ring"}, "THREE_FINGERS"),
        )
        for landmarks, fingers, expected in cases:
            with self.subTest(gesture=expected):
                found = recognize_gesture(landmarks, "Right", result(fingers, "Right"))
                self.assertEqual(found.name, expected)
                self.assertEqual(found.handedness, "Right")
                self.assertGreater(found.confidence, 0.0)

    def test_transitions_are_independent(self) -> None:
        sequence = [set(), {"Index"}, {"Index", "Middle"}, set(FINGERS)]
        expected = ["FIST", "POINT", "PEACE_SIGN", "OPEN_PALM"]
        actual = [recognize_gesture(pose((-0.3, 0.4, 0)) if not states else pose(),
                                    "Left", result(states)).name for states in sequence]
        self.assertEqual(actual, expected)

    def test_pointing_and_counting_with_thumb_open(self) -> None:
        patterns = (
            ({"Thumb", "Index"}, "POINT"),
            ({"Thumb", "Index", "Middle"}, "PEACE_SIGN"),
            ({"Thumb", "Index", "Middle", "Ring"}, "THREE_FINGERS"),
        )
        for fingers, expected in patterns:
            self.assertEqual(recognize_gesture(pose(), "Right", result(fingers)).name, expected)

    def test_thumb_directions_override_curled_fist_shape(self) -> None:
        up = recognize_gesture(curled_hand((-0.5, -0.8, 0)), "Left", result({"Thumb"}))
        down = recognize_gesture(curled_hand((-0.5, 1.8, 0)), "Left", result(set()))
        fist = recognize_gesture(curled_hand((-0.2, 0.5, 0)), "Left", result(set()))
        self.assertEqual([up.name, down.name, fist.name],
                         ["THUMBS_UP", "THUMBS_DOWN", "FIST"])

    def test_temporal_vote_stabilizes_without_cross_hand_leak(self) -> None:
        recognizer = GestureRecognizer(window=3, votes_required=2)
        points = pose()
        first = recognizer.recognize(points, "Left", result({"Index"}, "Left"))
        second = recognizer.recognize(points, "Left", result({"Index"}, "Left"))
        right = recognizer.recognize(points, "Right", result({"Index", "Middle"}, "Right"))
        self.assertEqual(first.name, "UNKNOWN")
        self.assertEqual(second.name, "POINT")
        self.assertEqual(right.name, "UNKNOWN")

    def test_hands_scale_and_rotation(self) -> None:
        for hand in ("Left", "Right"):
            transformed = rotate_and_scale(pose())
            found = recognize_gesture(transformed, hand, result({"Index"}, hand))
            self.assertEqual((found.name, found.handedness), ("POINT", hand))

    def test_horizontal_mirror_preserves_classification(self) -> None:
        mirrored = [(-x, y, z) for x, y, z in pose()]
        found = recognize_gesture(mirrored, "Left", result({"Index", "Middle"}))
        self.assertEqual(found.name, "PEACE_SIGN")

    def test_ambiguous_unsupported_and_invalid_are_unknown(self) -> None:
        ambiguous = recognize_gesture(pose((-1.5, 0.5, 0)), "Left", result({"Thumb"}))
        unsupported = recognize_gesture(pose(), "Left", result({"Index", "Ring"}))
        invalid = recognize_gesture([], "Unknown")
        self.assertEqual([ambiguous.name, unsupported.name, invalid.name],
                         ["UNKNOWN", "UNKNOWN", "UNKNOWN"])


if __name__ == "__main__":
    unittest.main()
