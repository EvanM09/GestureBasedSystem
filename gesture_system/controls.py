from __future__ import annotations

from typing import Optional

from .config import PointerCalibration
from .models import PointerState, ScrollState
from .system import SystemController

class PointerController:
    def __init__(
        self,
        system_controller: SystemController,
        smoothing: float = 0.78,
        frame_margin: float = 0.18,
        calibration: PointerCalibration = PointerCalibration(),
        enabled: bool = True,
    ) -> None:
        self.system_controller = system_controller
        self.enabled = enabled
        self.smoothing = min(max(smoothing, 0.55), 1.0)
        self.frame_margin = min(max(frame_margin, 0.0), 0.45)
        self.calibration = calibration.normalized()
        self.screen_width, self.screen_height = self.system_controller.get_screen_size()
        self.smoothed_position: Optional[tuple[float, float]] = None
        self.last_landmark: Optional[tuple[float, float]] = None
        self.filtered_landmark: Optional[tuple[float, float]] = None

    def reset(self) -> None:
        self.smoothed_position = None
        self.last_landmark = None
        self.filtered_landmark = None

    def release(self) -> None:
        self.last_landmark = None
        self.filtered_landmark = None

    def set_calibration(self, calibration: PointerCalibration) -> None:
        self.calibration = calibration.normalized()
        self.reset()

    def clear_calibration(self) -> None:
        self.calibration = PointerCalibration()
        self.reset()

    def update(self, landmark_x: float, landmark_y: float, frame_width: int, frame_height: int) -> PointerState:
        if not self.enabled:
            return PointerState(enabled=False, active=False, label="Disabled")

        current_landmark = self._normalize_landmark(landmark_x, landmark_y)
        if self.filtered_landmark is None:
            self.filtered_landmark = current_landmark
        else:
            filter_alpha = 0.42
            filtered_x = self.filtered_landmark[0] + ((current_landmark[0] - self.filtered_landmark[0]) * filter_alpha)
            filtered_y = self.filtered_landmark[1] + ((current_landmark[1] - self.filtered_landmark[1]) * filter_alpha)
            self.filtered_landmark = (filtered_x, filtered_y)

        if self.smoothed_position is None:
            cursor_x, cursor_y = self.system_controller.get_cursor_position()
            self.smoothed_position = (float(cursor_x), float(cursor_y))

        if self.last_landmark is None:
            self.last_landmark = self.filtered_landmark
        else:
            delta_x = self.filtered_landmark[0] - self.last_landmark[0]
            delta_y = self.filtered_landmark[1] - self.last_landmark[1]
            delta_magnitude = (delta_x * delta_x + delta_y * delta_y) ** 0.5
            deadzone = 0.0035
            if delta_magnitude <= deadzone:
                delta_x = 0.0
                delta_y = 0.0
            else:
                adjusted_scale = (delta_magnitude - deadzone) / delta_magnitude
                delta_x *= adjusted_scale
                delta_y *= adjusted_scale

            acceleration = 1.0 + min(1.35, delta_magnitude * 18.0)
            gain_x = max(1.0, (self.screen_width - 1) * 1.7 * acceleration)
            gain_y = max(1.0, (self.screen_height - 1) * 1.7 * acceleration)
            target_x = self.smoothed_position[0] + (delta_x * gain_x)
            target_y = self.smoothed_position[1] + (delta_y * gain_y)
            smooth_x = self.smoothed_position[0] + ((target_x - self.smoothed_position[0]) * self.smoothing)
            smooth_y = self.smoothed_position[1] + ((target_y - self.smoothed_position[1]) * self.smoothing)
            clamped_x = min(max(smooth_x, 0.0), max(1, self.screen_width - 1))
            clamped_y = min(max(smooth_y, 0.0), max(1, self.screen_height - 1))
            self.smoothed_position = (clamped_x, clamped_y)

            self.last_landmark = self.filtered_landmark

        screen_x = int(self.smoothed_position[0])
        screen_y = int(self.smoothed_position[1])
        self.system_controller.move_cursor(screen_x, screen_y)

        if not self.system_controller.enabled:
            label = "Paused"
        elif not self.system_controller.is_windows:
            label = "Unavailable"
        else:
            label = "Aiming"

        return PointerState(
            enabled=True,
            active=True,
            label=label,
            screen_position=(screen_x, screen_y),
            source_position=(int(landmark_x * frame_width), int(landmark_y * frame_height)),
        )

    def idle_state(self) -> PointerState:
        if not self.enabled:
            return PointerState(enabled=False, active=False, label="Disabled")

        if not self.system_controller.enabled:
            return PointerState(enabled=True, active=False, label="Paused")

        if not self.system_controller.is_windows:
            return PointerState(enabled=True, active=False, label="Unavailable")

        return PointerState(enabled=True, active=False, label="Idle")

    def hold_state(self, label: str = "Lifted") -> PointerState:
        if not self.enabled:
            return PointerState(enabled=False, active=False, label="Disabled")

        if self.smoothed_position is None:
            return self.idle_state()

        screen_x = int(self.smoothed_position[0])
        screen_y = int(self.smoothed_position[1])
        return PointerState(
            enabled=True,
            active=False,
            label=label,
            screen_position=(screen_x, screen_y),
        )

    def _normalize_axis(self, raw_value: float) -> float:
        usable_range = max(0.01, 1.0 - (self.frame_margin * 2))
        normalized = (raw_value - self.frame_margin) / usable_range
        normalized = min(max(normalized, 0.0), 1.0)
        return normalized

    def _normalize_landmark(self, landmark_x: float, landmark_y: float) -> tuple[float, float]:
        if self.calibration.enabled:
            calibration = self.calibration
            range_x = max(0.05, calibration.max_x - calibration.min_x)
            range_y = max(0.05, calibration.max_y - calibration.min_y)
            normalized_x = (landmark_x - calibration.min_x) / range_x
            normalized_y = (landmark_y - calibration.min_y) / range_y
            return (
                min(max(normalized_x, 0.0), 1.0),
                min(max(normalized_y, 0.0), 1.0),
            )

        return (self._normalize_axis(landmark_x), self._normalize_axis(landmark_y))


class ScrollController:
    def __init__(
        self,
        system_controller: SystemController,
        enabled: bool = True,
        deadzone: float = 0.075,
        max_deflection: float = 0.32,
        interval_seconds: float = 0.11,
        max_wheel_clicks: int = 5,
    ) -> None:
        self.system_controller = system_controller
        self.enabled = enabled
        self.deadzone = min(max(deadzone, 0.02), 0.2)
        self.max_deflection = max(max_deflection, self.deadzone + 0.05)
        self.interval_seconds = max(0.04, interval_seconds)
        self.max_wheel_clicks = max(1, max_wheel_clicks)
        self.anchor_y: Optional[float] = None
        self.last_scroll_at = 0.0

    def reset(self) -> None:
        self.anchor_y = None
        self.last_scroll_at = 0.0

    def release(self) -> None:
        self.anchor_y = None

    def update(
        self,
        landmark_x: float,
        landmark_y: float,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> ScrollState:
        if not self.enabled:
            return ScrollState(enabled=False, active=False, label="Disabled")

        if self.anchor_y is None:
            self.anchor_y = min(max(landmark_y, 0.0), 1.0)

        source_position = (int(landmark_x * frame_width), int(landmark_y * frame_height))
        anchor_position = (source_position[0], int(self.anchor_y * frame_height))

        if not self.system_controller.enabled:
            return ScrollState(
                enabled=True,
                active=True,
                label="Paused",
                source_position=source_position,
                anchor_position=anchor_position,
            )

        if not self.system_controller.is_windows:
            return ScrollState(
                enabled=True,
                active=True,
                label="Unavailable",
                source_position=source_position,
                anchor_position=anchor_position,
            )

        offset = self.anchor_y - landmark_y
        if abs(offset) <= self.deadzone:
            return ScrollState(
                enabled=True,
                active=True,
                label="Hold steady",
                intensity=0.0,
                source_position=source_position,
                anchor_position=anchor_position,
            )

        direction = "up" if offset > 0 else "down"
        intensity = min(1.0, (abs(offset) - self.deadzone) / (self.max_deflection - self.deadzone))
        wheel_clicks = max(1, round(1 + (intensity * (self.max_wheel_clicks - 1))))
        signed_clicks = wheel_clicks if direction == "up" else -wheel_clicks

        if now - self.last_scroll_at >= self.interval_seconds:
            self.system_controller.scroll(signed_clicks)
            self.last_scroll_at = now

        return ScrollState(
            enabled=True,
            active=True,
            label=f"Scroll {direction}",
            direction=direction,
            intensity=intensity,
            source_position=source_position,
            anchor_position=anchor_position,
        )

    def idle_state(self) -> ScrollState:
        if not self.enabled:
            return ScrollState(enabled=False, active=False, label="Disabled")

        if not self.system_controller.enabled:
            return ScrollState(enabled=True, active=False, label="Paused")

        if not self.system_controller.is_windows:
            return ScrollState(enabled=True, active=False, label="Unavailable")

        return ScrollState(enabled=True, active=False, label="Idle")
