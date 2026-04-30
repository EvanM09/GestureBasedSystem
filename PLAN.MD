# Gesture Based System Plan

## Project Goal
Build an accessibility-focused computer control system that lets a user navigate a PC as hands-free as possible through a webcam. The near-term goal is a reliable gesture-driven MVP. The stretch goal is a fuller camera-based accessibility layer that combines gestures with speech and optional head or eye movement.

## What We Already Have
- A working Python prototype in `GestureSystem.py`
- Webcam hand tracking through MediaPipe
- Rule-based recognition for `OPEN_PALM`, `FIST`, `POINT`, `PEACE`, and `THUMBS_UP`
- Two command modes: `navigation` and `accessibility`
- A hold-to-activate threshold to reduce accidental triggers
- Per-action cooldowns and tracking-loss state reset
- Cursor movement with smoothing and a clutch-like release when not pointing
- Left click through pinch and scrolling through peace-sign scroll mode
- Live pointer calibration for camera position and comfortable hand movement range
- Saved profile settings for timing, smoothing, scroll sensitivity, and pointer calibration
- A desktop workflow mode for app switching, window snapping, and show desktop
- Adaptive low-light preprocessing and tunable MediaPipe confidence thresholds
- Visual feedback, command history, and a hidden-preview toggle
- Optional CSV telemetry logging plus automatic summary metrics for gesture/action evaluation
- Windows hotkeys for dictation and Narrator
- A `--demo` fallback for presentations

## Current Gap Analysis
The prototype is a good proof of concept, but it is not yet a strong hands-free computer navigation system.

### Strengths
- The UI already gives the user feedback about tracking, gesture state, and pending actions.
- The hold threshold and stabilizer are good safety features.
- The gesture set is intentionally small, which matches the stakeholder feedback about reducing fatigue.

### Biggest Gaps
- Pointer navigation is present, but still needs real-user tuning across camera setups
- Clicking and scrolling are present, but right-click and drag workflows are still missing
- Calibration exists for pointer range, but still needs real-user tuning and profile presets
- No head or eye tracking yet
- Saved user preferences exist, but there is not yet a full settings UI
- Typing is only indirectly supported through the Windows dictation hotkey

## Product Direction
We should not try to build every idea at once. The best path is:

1. Make hand gestures reliable and low-fatigue first.
2. Add true pointer navigation and core desktop controls next.
3. Add speech and optional face-based controls after the hand MVP is stable.

This keeps the project achievable while still moving toward the hands-free vision.

## Recommended MVP
The MVP should support these tasks well:
- Move focus or cursor
- Left click / confirm
- Back / cancel
- Scroll up / scroll down
- Start speech-to-text
- Toggle preview and pause actions for safety

### Recommended Gesture Set
Use a small set of easy gestures with clear meanings:
- `OPEN_PALM`: neutral / tracking ready
- `POINT`: move cursor or move selection
- `THUMBS_UP`: confirm / click
- `FIST`: cancel / pause / clutch
- `PEACE`: secondary action such as scroll mode or previous item

Avoid adding many more static gestures unless testing shows they are reliable and comfortable.

## Build Roadmap

### Phase 1: Stabilize the Existing Prototype
Goal: make the current gesture recognizer more dependable.

Tasks:
- Move gesture thresholds and timing values into a config section or file
- Add per-action cooldowns so one gesture cannot fire repeatedly by accident
- Reset command state cleanly when tracking is lost
- Improve handedness handling and noisy-frame recovery
- Add a debug mode that logs raw gesture, stable gesture, confidence, and fired action

Success criteria:
- False activations are rare
- Gesture hold feels responsive but safe
- The same gesture works consistently across short sessions

### Phase 2: Add Real Desktop Navigation
Goal: make the system useful for actual computer control.

Tasks:
- Add cursor movement based on hand position in the frame
- Add screen-space smoothing and dead zones to reduce jitter
- Add left click, right click, and scroll actions
- Add a clutch or pause gesture so the user can reposition their hand without moving the cursor
- Add optional edge zones or dwell interaction for users who cannot hold precise gestures

Success criteria:
- The user can point, click, and scroll without touching the mouse
- Cursor motion is smooth and predictable
- The clutch behavior prevents fatigue and accidental movement

### Phase 3: Add Accessibility Workflows
Goal: support real hands-free usage beyond pointer movement.

Tasks:
- Keep Windows dictation as a first-class action
- Add a small speech command layer for common actions if time allows
- Add shortcut actions for app switching, show desktop, volume, and window snapping
- Add a simple on-screen command panel with large readable labels

Success criteria:
- The user can browse, select, and enter text with minimal keyboard use
- Important commands are easy to learn and easy to recover from

### Phase 4: Optional Head / Eye Control
Goal: increase hands-free capability without overcomplicating the base system.

Tasks:
- Add face landmark tracking as a separate module
- Use head pose or nose position as an optional cursor mode
- Treat eye-blink or dwell as a possible click trigger only if it is reliable
- Keep this optional so the hand-based system remains usable on its own

Success criteria:
- Head control helps users who want less hand movement
- It does not destabilize the main gesture pipeline

## Suggested Architecture Refactor
As the project grows, split the current single-file prototype into modules:

- `camera.py`: webcam setup and frame capture
- `tracking.py`: hand and optional face landmark tracking
- `gestures.py`: gesture recognition and stabilization
- `intent_router.py`: mode logic, cooldowns, and state machine
- `actions.py`: OS control layer
- `overlay.py`: on-screen UI
- `config.py`: thresholds, gesture mapping, and user preferences

This will make testing and iteration much easier.

## Immediate Next Coding Tasks
These should be done next, in order:

1. Add drag and a more reliable right-click workflow without overloading `OPEN_PALM`.
2. Test and tune calibration with multiple users, camera heights, and lighting setups.
3. Add a simple evaluation checklist and repeatable task script.
4. Consider a small settings panel for profile tuning instead of CLI-only settings.
5. Add optional speech commands after the hand-control MVP feels stable.

## Testing Plan
We should test in realistic conditions, not only at a desk in perfect lighting.

Test for:
- Bright and dim lighting
- Different camera distances
- Left and right hands
- Background clutter
- Long sessions to check fatigue
- False activations while resting

Metrics to record:
- Gesture recognition accuracy
- False positive rate
- Command latency
- Time to complete a simple navigation task
- User comfort after several minutes

## Final Project Message
The strongest version of this project is not "many flashy gestures." It is a small, reliable, low-fatigue control system that lets a user browse, select, scroll, and dictate with confidence through the camera alone.
