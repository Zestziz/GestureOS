# GestureOS

Foundation for real-time webcam hand tracking and finger state detection.
Camera capture is isolated in `gestureos.camera`; MediaPipe detection and
landmark extraction live in `gestureos.tracking`; independent finger geometry
lives in `gestureos.recognition.finger_detector`.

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
first. The preview shows each hand's handedness, five finger states, and raised
finger count.

## Quick checks

Run geometry tests with `python -m unittest discover -s tests -v`. They cover
individual fingers, counts from one through five for both handedness labels,
rigid 3D rotation, and invalid landmarks. For a webcam check, run the app, show
one and then two hands, and try fingers curled and extended. Recognition uses
3D joint angles and wrist-relative reach, so it handles rotated hands better
than screen-axis checks. Very side-on views, heavy occlusion, motion blur, and
landmarks close to the extension thresholds can still make a finger ambiguous;
ambiguous or malformed input is classified DOWN.
