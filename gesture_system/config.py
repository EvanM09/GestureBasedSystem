from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from .constants import DEFAULT_PROFILE_PATH, PROFILE_VERSION

LOGGER = logging.getLogger("GestureSystem")

@dataclass(frozen=True)
class PointerCalibration:
    enabled: bool = False
    min_x: float = 0.1
    max_x: float = 0.9
    min_y: float = 0.1
    max_y: float = 0.9

    def normalized(self) -> "PointerCalibration":
        min_x = min(max(self.min_x, 0.0), 0.95)
        max_x = min(max(self.max_x, min_x + 0.05), 1.0)
        min_y = min(max(self.min_y, 0.0), 0.95)
        max_y = min(max(self.max_y, min_y + 0.05), 1.0)
        return PointerCalibration(
            enabled=self.enabled,
            min_x=min_x,
            max_x=max_x,
            min_y=min_y,
            max_y=max_y,
        )


@dataclass(frozen=True)
class AppConfig:
    activation_frames: int = 15
    stable_window_size: int = 7
    stable_count: int = 4
    command_cooldown_seconds: float = 1.0
    tracking_loss_reset_frames: int = 18
    min_detection_confidence: float = 0.45
    min_tracking_confidence: float = 0.5
    min_presence_confidence: float = 0.45
    low_light_enhancement: bool = True
    low_light_threshold: float = 105.0
    low_light_gamma: float = 1.35
    pointer_smoothing: float = 0.78
    pointer_margin: float = 0.1
    pointer_enabled: bool = True
    pointer_calibration: PointerCalibration = PointerCalibration()
    scroll_deadzone: float = 0.075
    scroll_max_deflection: float = 0.32
    scroll_interval_seconds: float = 0.11
    scroll_max_wheel_clicks: int = 5
    debug_logging: bool = False
    debug_log_path: Optional[Path] = None
    debug_log_interval_frames: int = 3


PROFILE_SETTING_KEYS = {
    "activation_frames",
    "stable_window_size",
    "stable_count",
    "command_cooldown_seconds",
    "tracking_loss_reset_frames",
    "min_detection_confidence",
    "min_tracking_confidence",
    "min_presence_confidence",
    "low_light_enhancement",
    "low_light_threshold",
    "low_light_gamma",
    "pointer_smoothing",
    "pointer_margin",
    "pointer_enabled",
    "pointer_calibration",
    "scroll_deadzone",
    "scroll_max_deflection",
    "scroll_interval_seconds",
    "scroll_max_wheel_clicks",
}


def load_profile_settings(profile_path: Path) -> dict:
    if not profile_path.exists():
        return {}

    try:
        with profile_path.open("r", encoding="utf-8") as profile_file:
            payload = json.load(profile_file)
    except (OSError, json.JSONDecodeError) as error:
        LOGGER.warning("Could not load profile %s: %s", profile_path, error)
        return {}

    if not isinstance(payload, dict):
        return {}

    settings = payload.get("settings", payload)
    if not isinstance(settings, dict):
        return {}

    cleaned = {key: value for key, value in settings.items() if key in PROFILE_SETTING_KEYS}
    if "pointer_calibration" in cleaned:
        cleaned["pointer_calibration"] = parse_pointer_calibration(cleaned["pointer_calibration"])

    return cleaned


def parse_pointer_calibration(value) -> PointerCalibration:
    if isinstance(value, PointerCalibration):
        return value.normalized()

    if not isinstance(value, dict):
        return PointerCalibration()

    try:
        return PointerCalibration(
            enabled=bool(value.get("enabled", False)),
            min_x=float(value.get("min_x", 0.1)),
            max_x=float(value.get("max_x", 0.9)),
            min_y=float(value.get("min_y", 0.1)),
            max_y=float(value.get("max_y", 0.9)),
        ).normalized()
    except (TypeError, ValueError):
        return PointerCalibration()


def build_profile_payload(config: AppConfig) -> dict:
    settings = asdict(config)
    settings.pop("debug_logging", None)
    settings.pop("debug_log_path", None)
    settings.pop("debug_log_interval_frames", None)
    return {
        "version": PROFILE_VERSION,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": settings,
    }


def save_profile_settings(profile_path: Path, config: AppConfig) -> None:
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with profile_path.open("w", encoding="utf-8") as profile_file:
        json.dump(build_profile_payload(config), profile_file, indent=2)
        profile_file.write("\n")
