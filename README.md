# GestureOS

Foundation for real-time webcam hand tracking, finger state detection, and
rule-based gesture recognition.
Camera capture is isolated in `gestureos.camera`; MediaPipe detection and
landmark extraction live in `gestureos.tracking`; independent finger geometry
lives in `gestureos.recognition.finger_detector`; gesture rules live in
`gestureos.recognition.gesture_recognizer`.

## Run

Use Python 3.12 and a webcam. In PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m gestureos.app
```

Press `q` or Escape to quit. If `py -3.12` is unavailable, install Python 3.12
first. The preview shows each hand's handedness, recognized gesture and
confidence, five finger states, and raised finger count.

## Quick checks

Run geometry and gesture tests with `python -m unittest discover -s tests -v`. They cover
individual fingers, counts from one through five for both handedness labels,
rigid 3D rotation, and invalid landmarks. For a webcam check, run the app, show
one and then two hands, and try fingers curled and extended. Recognition uses
3D joint angles and wrist-relative reach, so it handles rotated hands better
than screen-axis checks. Very side-on views, heavy occlusion, motion blur, and
landmarks close to the extension thresholds can still make a finger ambiguous;
ambiguous or malformed input is classified DOWN.

Gesture rules use exact finger-state patterns for OPEN_PALM, FIST, POINT,
PEACE_SIGN, and THREE_FINGERS; normalized thumb-index tip distance for PINCH;
and thumb direction projected onto the palm axis for THUMBS_UP/DOWN. Unsupported
combinations, sideways thumbs, or invalid landmarks return UNKNOWN. Strong
occlusion, extreme side views, and hand poses between geometric thresholds can
still be ambiguous. Try each supported pose in view of the camera, transition
between poses, and repeat with either hand at different distances.
