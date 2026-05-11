from __future__ import annotations

from typing import Optional

from .constants import (
    MODE_ACTIONS,
    MODE_ACTION_TARGETS,
    MODE_SELECT_ACTIONS,
)
from .models import CommandEvent

class GestureCommandRouter:
    def __init__(
        self,
        mode: str = "navigation",
        activation_frames: int = 15,
        cooldown_seconds: float = 1.0,
        action_cooldowns: Optional[dict[str, float]] = None,
    ) -> None:
        self.mode = mode
        self.activation_frames = activation_frames
        self.cooldown_seconds = cooldown_seconds
        self.action_cooldowns = action_cooldowns or {}
        self.current_gesture = "UNKNOWN"
        self.frames_held = 0
        self.triggered_for_hold = False
        self.last_executed_at: dict[str, float] = {}
        self.mode_select_active = False
        self.mode_select_started_at = 0.0
        self.mode_select_frames = max(self.activation_frames * 2, self.activation_frames + 8)
        self.mode_select_timeout_seconds = 6.0
        self.suppressed_gesture: Optional[str] = None

    def set_mode(self, mode: str, suppressed_gesture: Optional[str] = None) -> None:
        if mode not in MODE_ACTIONS:
            raise ValueError(f"Unsupported mode: {mode}")

        self.mode = mode
        self.reset_hold(clear_suppression=False)
        self.suppressed_gesture = suppressed_gesture

    def reset_hold(self, clear_suppression: bool = True) -> None:
        self.current_gesture = "UNKNOWN"
        self.frames_held = 0
        self.triggered_for_hold = False
        self.mode_select_active = False
        self.mode_select_started_at = 0.0
        if clear_suppression:
            self.suppressed_gesture = None

    def update(self, stable_gesture: str, now: float) -> CommandEvent:
        if self.suppressed_gesture is not None:
            if stable_gesture == self.suppressed_gesture:
                self.current_gesture = stable_gesture
                self.frames_held = 0
                self.triggered_for_hold = False
                return CommandEvent(
                    action_id=None,
                    label="Release gesture to arm mode actions",
                    progress=1.0,
                    executed=False,
                    blocked_reason="Release gesture",
                )

            self.suppressed_gesture = None
            self.current_gesture = "UNKNOWN"
            self.frames_held = 0
            self.triggered_for_hold = False

        if stable_gesture != self.current_gesture:
            self.current_gesture = stable_gesture
            self.frames_held = 0
            self.triggered_for_hold = False

        if self.mode_select_active:
            return self._update_mode_select(stable_gesture, now)

        action_info = MODE_ACTIONS[self.mode].get(stable_gesture)
        if action_info is None:
            if stable_gesture == "OPEN_PALM":
                return self._update_mode_select_arming(now)

            if self.mode == "navigation" and stable_gesture == "POINT":
                return CommandEvent(None, "Pointer control active", 0.0, False)

            return CommandEvent(None, "Show a mapped gesture", 0.0, False)

        action_id, label = action_info
        if action_id == "SCROLL_MODE":
            return CommandEvent(action_id, label, 0.0, False)

        cooldown = self.action_cooldowns.get(action_id, self.cooldown_seconds)

        if self.triggered_for_hold:
            remaining = max(0.0, cooldown - (now - self.last_executed_at.get(action_id, 0.0)))
            if remaining > 0:
                return CommandEvent(
                    action_id=action_id,
                    label=label,
                    progress=1.0,
                    executed=False,
                    cooldown_remaining=remaining,
                    blocked_reason="Cooling down",
                )

            return CommandEvent(
                action_id=action_id,
                label=label,
                progress=1.0,
                executed=False,
                blocked_reason="Release gesture to re-arm",
            )

        self.frames_held += 1
        progress = min(self.frames_held / self.activation_frames, 1.0)
        executed = self.frames_held >= self.activation_frames

        if not executed:
            return CommandEvent(action_id, label, progress, False)

        last_executed = self.last_executed_at.get(action_id, 0.0)
        remaining = max(0.0, cooldown - (now - last_executed))
        self.triggered_for_hold = True

        if remaining > 0:
            return CommandEvent(
                action_id=action_id,
                label=label,
                progress=1.0,
                executed=False,
                cooldown_remaining=remaining,
                blocked_reason="Cooling down",
            )

        self.last_executed_at[action_id] = now
        return CommandEvent(action_id, label, progress, True)

    def _update_mode_select_arming(self, now: float) -> CommandEvent:
        if self.triggered_for_hold:
            return CommandEvent(
                action_id="MODE_SELECT",
                label="Mode select: point navigation / peace accessibility / thumbs desktop",
                progress=1.0,
                executed=False,
            )

        self.frames_held += 1
        progress = min(self.frames_held / self.mode_select_frames, 1.0)
        if self.frames_held < self.mode_select_frames:
            return CommandEvent(
                action_id="MODE_SELECT",
                label="Hold open palm for mode select",
                progress=progress,
                executed=False,
            )

        self.mode_select_active = True
        self.mode_select_started_at = now
        self.triggered_for_hold = True
        return CommandEvent(
            action_id="MODE_SELECT",
            label="Mode select: point navigation / peace accessibility / thumbs desktop",
            progress=1.0,
            executed=False,
        )

    def _update_mode_select(self, stable_gesture: str, now: float) -> CommandEvent:
        if now - self.mode_select_started_at > self.mode_select_timeout_seconds:
            self.reset_hold()
            return CommandEvent(
                action_id=None,
                label="Mode select timed out",
                progress=0.0,
                executed=False,
                blocked_reason="Timed out",
            )

        action_info = MODE_SELECT_ACTIONS.get(stable_gesture)
        if action_info is None:
            return CommandEvent(
                action_id="MODE_SELECT",
                label="Choose mode: point navigation / peace accessibility / thumbs desktop",
                progress=1.0 if stable_gesture == "OPEN_PALM" else 0.0,
                executed=False,
            )

        action_id, label = action_info
        if self.triggered_for_hold:
            return CommandEvent(
                action_id=action_id,
                label=label,
                progress=1.0,
                executed=False,
                blocked_reason="Release gesture to re-arm",
            )

        self.frames_held += 1
        progress = min(self.frames_held / self.activation_frames, 1.0)
        if self.frames_held < self.activation_frames:
            return CommandEvent(action_id, label, progress, False)

        self.triggered_for_hold = True
        if action_id == "CANCEL_MODE_SELECT":
            self.mode_select_active = False
            self.mode_select_started_at = 0.0

        return CommandEvent(action_id, label, progress, True)
