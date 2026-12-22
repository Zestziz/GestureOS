"""Camera capture and resource lifecycle management."""

from __future__ import annotations

import cv2
import numpy as np


class Camera:
    """Context-managed OpenCV camera that yields BGR frames."""

    def __init__(self, device_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        """Open the camera or raise an error with the device index."""
        capture = cv2.VideoCapture(self.device_index, cv2.CAP_MSMF)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open camera device {self.device_index}.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture = capture

    def read(self) -> np.ndarray:
        """Read one BGR frame, raising if the camera is unavailable."""
        if self._capture is None:
            raise RuntimeError("Camera is not open.")
        success, frame = self._capture.read()
        if not success or frame is None:
            raise RuntimeError("Failed to read a frame from the camera.")
        return frame

    def close(self) -> None:
        """Release the camera safely; repeated calls are harmless."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()
