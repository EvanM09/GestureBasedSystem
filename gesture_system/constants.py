from __future__ import annotations

from pathlib import Path

GESTURE_ACTIONS = {
    "OPEN_PALM": "Open hand",
    "FIST": "Stop",
    "POINT": "Move cursor",
    "PINCH": "Left click",
    "TWO_FINGER_PINCH": "Right click",
    "PEACE": "Scroll",
    "THUMBS_UP": "Confirm / Enter",
    "UNKNOWN": "Waiting for a clear gesture",
}

DEFAULT_MODEL_CANDIDATES = (
    "hand_landmarker.task",
    "models/hand_landmarker.task",
    "assets/hand_landmarker.task",
)

DEFAULT_PROFILE_PATH = Path("gesture_profile.json")
PROFILE_VERSION = 1

MODE_ACTIONS = {
    "navigation": {
        "PEACE": ("SCROLL_MODE", "Scroll mode"),
        "PINCH": ("LEFT_CLICK", "Left click"),
        "TWO_FINGER_PINCH": ("RIGHT_CLICK", "Right click"),
        "THUMBS_UP": ("CONFIRM", "Confirm / Enter"),
        "FIST": ("CANCEL", "Back / Escape"),
    },
    "accessibility": {
        "POINT": ("DICTATION", "Start dictation"),
        "PEACE": ("TOGGLE_PREVIEW", "Hide / show preview"),
        "THUMBS_UP": ("NARRATOR", "Toggle Narrator"),
        "FIST": ("TOGGLE_ACTIONS", "Pause / resume actions"),
    },
    "desktop": {
        "PINCH": ("APP_SWITCH", "Switch apps"),
        "PEACE": ("SNAP_LEFT", "Snap window left"),
        "THUMBS_UP": ("SNAP_RIGHT", "Snap window right"),
        "FIST": ("SHOW_DESKTOP", "Show desktop"),
    },
}

MODE_SELECT_ACTIONS = {
    "POINT": ("SET_MODE_NAVIGATION", "Switch to Navigation"),
    "PEACE": ("SET_MODE_ACCESSIBILITY", "Switch to Accessibility"),
    "THUMBS_UP": ("SET_MODE_DESKTOP", "Switch to Desktop"),
    "FIST": ("CANCEL_MODE_SELECT", "Cancel mode select"),
}

MODE_ACTION_TARGETS = {
    "SET_MODE_NAVIGATION": "navigation",
    "SET_MODE_ACCESSIBILITY": "accessibility",
    "SET_MODE_DESKTOP": "desktop",
}

MODE_ACTION_SOURCE_GESTURES = {
    action_id: gesture
    for gesture, (action_id, _label) in MODE_SELECT_ACTIONS.items()
    if action_id in MODE_ACTION_TARGETS
}

SYSTEM_ACTION_LABELS = {
    "NEXT_ITEM": "Next item",
    "PREVIOUS_ITEM": "Previous item",
    "LEFT_CLICK": "Left click",
    "RIGHT_CLICK": "Right click",
    "SCROLL_MODE": "Scroll mode",
    "CONFIRM": "Confirm / Enter",
    "CANCEL": "Back / Escape",
    "DICTATION": "Windows dictation",
    "NARRATOR": "Windows Narrator",
    "APP_SWITCH": "Switch apps",
    "SHOW_DESKTOP": "Show desktop",
    "SNAP_LEFT": "Snap window left",
    "SNAP_RIGHT": "Snap window right",
}

ACTION_COOLDOWNS = {
    "NEXT_ITEM": 0.65,
    "LEFT_CLICK": 0.85,
    "RIGHT_CLICK": 0.95,
    "SCROLL_MODE": 0.0,
    "CONFIRM": 0.85,
    "CANCEL": 1.0,
    "DICTATION": 2.0,
    "NARRATOR": 2.5,
    "TOGGLE_PREVIEW": 1.25,
    "TOGGLE_ACTIONS": 1.25,
    "APP_SWITCH": 0.85,
    "SHOW_DESKTOP": 1.0,
    "SNAP_LEFT": 0.85,
    "SNAP_RIGHT": 0.85,
}
