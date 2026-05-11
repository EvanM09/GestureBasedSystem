# GestureBasedSystem

Touch-free gesture recognition prototype for an HCI class final project.

## What It Does
- Opens a webcam feed
- Detects one hand with MediaPipe
- Recognizes a small set of gestures with rule-based logic
- Supports a `Navigation` mode for cursor movement, clicking, scrolling, and cancel actions
- Supports an `Accessibility` mode for dictation, Narrator, and preview control
- Supports a `Desktop` mode for app switching, window snapping, and show desktop
- Includes live pointer calibration for different camera positions and movement ranges
- Can save profile settings such as timing, smoothing, scroll sensitivity, and calibration
- Uses a short hold threshold to reduce accidental activation
- Can summarize CSV telemetry logs for evaluation
- Includes a keyboard-driven `--demo` fallback for presentation safety

## Project Layout
- `GestureSystem.py` keeps the original launch command working.
- `gesture_system/cli.py` parses command-line options and starts the app.
- `gesture_system/app.py` owns webcam capture, MediaPipe setup, frame processing, and overlay drawing.
- `gesture_system/recognizer.py` recognizes raw gestures and stabilizes predictions.
- `gesture_system/commands.py` maps stable gestures to mode-specific commands.
- `gesture_system/controls.py` handles pointer and scroll behavior.
- `gesture_system/system.py` sends Windows mouse and keyboard actions.
- `gesture_system/config.py` stores tuning, calibration, and profile helpers.
- `gesture_system/debug.py` summarizes CSV telemetry logs.
- `gesture_system/demo.py` runs the keyboard-only fallback.
- `gesture_system/constants.py` and `gesture_system/models.py` hold shared action maps and dataclasses.

## Supported Gestures
- `OPEN_PALM` -> Ready / no action
- `FIST` -> Back / Escape in Navigation mode, pause or resume actions in Accessibility mode
- `POINT` -> Cursor movement in Navigation mode, Windows dictation in Accessibility mode
- `PINCH` -> Left click in Navigation mode
- `TWO_FINGER_PINCH` -> Right click in Navigation mode
- `PEACE` -> Scroll mode in Navigation mode, hide or show preview in Accessibility mode
- `THUMBS_UP` -> Select / Enter in Navigation mode, Windows Narrator in Accessibility mode

In Navigation mode, hold `POINT` to move the cursor. Touch thumb to index finger for `PINCH` left click, or do the same pinch with the index and middle fingertips held together for `TWO_FINGER_PINCH` right click. Hold `PEACE` to enter scroll mode, then move the hand above or below the entry point to scroll up or down.

In Desktop mode:
- `PINCH` -> app switch
- `PEACE` -> snap active window left
- `THUMBS_UP` -> snap active window right
- `FIST` -> show desktop

## Install
```bash
pip install -r requirements.txt
```

If your MediaPipe install is the newer Tasks-based build, place a `hand_landmarker.task`
model file in the project root, `models/`, or `assets/`. You can also pass it directly:
```bash
python GestureSystem.py --model path\to\hand_landmarker.task
```

## Run
Camera mode:
```bash
python GestureSystem.py
```

Package entry point:
```bash
python -m gesture_system
```

Safe simulation mode:
```bash
python GestureSystem.py --no-actions
```

Dim-room tracking mode:
```bash
python GestureSystem.py --min-detection-confidence 0.4 --min-tracking-confidence 0.45 --low-light-threshold 120
```

Simulation mode with evaluation logging:
```bash
python GestureSystem.py --no-actions --debug-log logs\gesture-session.csv
```

Summarize an evaluation log:
```bash
python GestureSystem.py --summarize-log logs\gesture-session.csv
```

Run with saved profile settings:
```bash
python GestureSystem.py --profile gesture_profile.json
```

Save current tuning and any calibration changes:
```bash
python GestureSystem.py --save-profile
```

You can also manage profiles inside camera mode. Open the `Controls` panel and click `Load Profile` to apply the saved profile, `Save Profile` to write the current tuning and calibration, or `Reset Defaults` to restore default tuning, clear calibration, and save those defaults. Keyboard shortcuts: `l` loads the saved profile, `s` saves the current profile, and `d` resets defaults.

Demo mode:
```bash
python GestureSystem.py --demo
```

## Calibration
Press `c` in camera mode to start pointer calibration. Move your pointing finger around the comfortable area you want to use for cursor control, then press `c` again to save the range for the current session.

While calibration is active, pointer movement and gesture actions are paused so calibration samples are not interrupted by accidental clicks or scrolls.

Add `--save-profile` if you want that calibration written to `gesture_profile.json`. Use `--clear-calibration` to ignore a saved calibration for one run, or `--reset-profile` to ignore all saved profile settings.

## Controls
- Click the `Controls` button in the camera overlay to show or hide a full controls and gesture reference.
- Click the window close button or press `q` to quit camera mode
- `r` clears the current gesture history
- `1` switches to Navigation mode
- `2` switches to Accessibility mode
- `3` switches to Desktop mode
- `c` starts or saves pointer calibration
- `v` hides or shows the preview
- `x` pauses or resumes Windows action execution
- `l` loads the saved profile into the running app
- `s` saves the current tuning and calibration profile
- `d` resets tuning and calibration to defaults and saves that default profile
- `f` toggles fullscreen preview
