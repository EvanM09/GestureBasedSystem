from __future__ import annotations

import ctypes
import sys
import time

from .constants import SYSTEM_ACTION_LABELS

class SystemController:
    KEYEVENTF_KEYUP = 0x0002
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_WHEEL = 0x0800
    WHEEL_DELTA = 120
    SM_CXSCREEN = 0
    SM_CYSCREEN = 1
    VK_MENU = 0x12
    VK_CONTROL = 0x11
    VK_ESCAPE = 0x1B
    VK_D = 0x44
    VK_TAB = 0x09
    VK_H = 0x48
    VK_LEFT = 0x25
    VK_LWIN = 0x5B
    VK_RETURN = 0x0D
    VK_RIGHT = 0x27

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.is_windows = sys.platform.startswith("win")
        self.user32 = ctypes.windll.user32 if self.is_windows else None

    def execute(self, action_id: str) -> str:
        label = SYSTEM_ACTION_LABELS.get(action_id, action_id)

        if not self.enabled:
            return f"Simulation only: {label}"

        if not self.is_windows:
            return f"Unavailable outside Windows: {label}"

        actions = {
            "NEXT_ITEM": lambda: self._tap_key(self.VK_RIGHT),
            "LEFT_CLICK": self._click_left,
            "RIGHT_CLICK": self._click_right,
            "CONFIRM": lambda: self._tap_key(self.VK_RETURN),
            "CANCEL": self._go_back,
            "DICTATION": lambda: self._hotkey(self.VK_LWIN, self.VK_H),
            "NARRATOR": lambda: self._hotkey(self.VK_CONTROL, self.VK_LWIN, self.VK_RETURN),
            "APP_SWITCH": lambda: self._hotkey(self.VK_MENU, self.VK_TAB),
            "SHOW_DESKTOP": lambda: self._hotkey(self.VK_LWIN, self.VK_D),
            "SNAP_LEFT": lambda: self._hotkey(self.VK_LWIN, self.VK_LEFT),
            "SNAP_RIGHT": lambda: self._hotkey(self.VK_LWIN, self.VK_RIGHT),
        }

        if action_id not in actions:
            return f"No system handler for: {label}"

        try:
            actions[action_id]()
            return f"Executed: {label}"
        except Exception as error:
            return f"Failed to execute {label}: {error}"

    def get_screen_size(self) -> tuple[int, int]:
        if not self.is_windows:
            return (1920, 1080)

        return (
            int(self.user32.GetSystemMetrics(self.SM_CXSCREEN)),
            int(self.user32.GetSystemMetrics(self.SM_CYSCREEN)),
        )

    def get_cursor_position(self) -> tuple[int, int]:
        if not self.is_windows:
            screen_width, screen_height = self.get_screen_size()
            return (screen_width // 2, screen_height // 2)

        class CursorPoint(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        point = CursorPoint()
        if self.user32.GetCursorPos(ctypes.byref(point)):
            return (int(point.x), int(point.y))

        screen_width, screen_height = self.get_screen_size()
        return (screen_width // 2, screen_height // 2)

    def move_cursor(self, x: int, y: int) -> bool:
        if not self.enabled or not self.is_windows:
            return False

        return bool(self.user32.SetCursorPos(int(x), int(y)))

    def scroll(self, wheel_clicks: int) -> bool:
        if not self.enabled or not self.is_windows or wheel_clicks == 0:
            return False

        self.user32.mouse_event(self.MOUSEEVENTF_WHEEL, 0, 0, int(wheel_clicks * self.WHEEL_DELTA), 0)
        return True

    def _click_left(self) -> None:
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.02)
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def _click_right(self) -> None:
        self.user32.mouse_event(self.MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        time.sleep(0.02)
        self.user32.mouse_event(self.MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)

    def _tap_key(self, virtual_key: int) -> None:
        self.user32.keybd_event(virtual_key, 0, 0, 0)
        time.sleep(0.03)
        self.user32.keybd_event(virtual_key, 0, self.KEYEVENTF_KEYUP, 0)

    def _hotkey(self, *virtual_keys: int) -> None:
        for key in virtual_keys:
            self.user32.keybd_event(key, 0, 0, 0)
            time.sleep(0.02)

        for key in reversed(virtual_keys):
            self.user32.keybd_event(key, 0, self.KEYEVENTF_KEYUP, 0)
            time.sleep(0.02)

    def _go_back(self) -> None:
        self._hotkey(self.VK_MENU, self.VK_LEFT)
