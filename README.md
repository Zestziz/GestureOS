# GestureOS

Foundation for real-time webcam hand tracking. Camera capture is isolated in
`gestureos.camera`; MediaPipe detection and landmark extraction live in
`gestureos.tracking`; `gestureos.app` composes them into a preview. Each detected
hand exposes 21 normalized `(x, y, z)` points and a handedness label.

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
first. This foundation does not include desktop controls or a separate GUI.

## Quick checks

Confirm imports with `python -c "from gestureos.camera import Camera; from gestureos.tracking import HandTracker; print('imports ok')"`.
Then run the app with the webcam available: show one hand and then two hands,
confirm landmarks and FPS appear, and quit with `q`. Camera errors are reported
and camera/tracker resources are released when the application exits.
