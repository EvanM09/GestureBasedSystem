from __future__ import annotations

from .constants import GESTURE_ACTIONS, MODE_ACTIONS

def run_demo_mode() -> None:
    print("Gesture Based System Demo Mode")
    print("This fallback is useful if your webcam or packages are unavailable before class.")
    print()
    print("Available demo gestures:")
    for gesture_name, action_name in GESTURE_ACTIONS.items():
        if gesture_name == "UNKNOWN":
            continue
        print(f"  {gesture_name:10s} -> {action_name}")

    print()
    print("Type 1, 2, or 3 to switch Navigation, Accessibility, or Desktop mode.")
    print("Type a gesture name to simulate it, or type QUIT to exit.")
    mode = "navigation"

    while True:
        raw_text = input("> ").strip().upper()
        if raw_text in {"QUIT", "Q", "EXIT"}:
            break
        if raw_text in {"1", "NAV", "NAVIGATION"}:
            mode = "navigation"
            print("Mode: Navigation")
            continue
        if raw_text in {"2", "ACCESS", "ACCESSIBILITY"}:
            mode = "accessibility"
            print("Mode: Accessibility")
            continue
        if raw_text in {"3", "DESKTOP"}:
            mode = "desktop"
            print("Mode: Desktop")
            continue

        if raw_text not in GESTURE_ACTIONS or raw_text == "UNKNOWN":
            print("Unknown gesture. Try OPEN_PALM, FIST, POINT, PINCH, TWO_FINGER_PINCH, PEACE, or THUMBS_UP.")
            continue

        print(f"Detected gesture: {raw_text}")
        action_info = MODE_ACTIONS[mode].get(raw_text)
        if mode == "navigation" and raw_text == "POINT":
            print("Mapped action:    Move cursor")
        elif action_info is not None:
            print(f"Mapped action:    {action_info[1]}")
        else:
            print("Mapped action:    Ready / no action")
        print()
