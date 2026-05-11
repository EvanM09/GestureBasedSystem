from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

from .app import CameraGestureApp
from .config import (
    AppConfig,
    PointerCalibration,
    DEFAULT_PROFILE_PATH,
    load_profile_settings,
    parse_pointer_calibration,
    save_profile_settings,
)
from .debug import summarize_debug_log
from .demo import run_demo_mode

def build_parser(profile_defaults: Optional[dict] = None) -> argparse.ArgumentParser:
    defaults = profile_defaults or {}
    base_config = AppConfig()

    def config_default(name: str):
        return defaults.get(name, getattr(base_config, name))

    parser = argparse.ArgumentParser(description="Gesture-based HCI final project prototype.")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH, help="Profile JSON used for saved tuning and calibration.")
    parser.add_argument("--save-profile", action="store_true", help="Save current settings and any new calibration to the profile file.")
    parser.add_argument("--reset-profile", action="store_true", help="Ignore saved profile settings for this run.")
    parser.add_argument("--summarize-log", type=Path, help="Print summary metrics for a CSV file created by --debug-log, then exit.")
    parser.add_argument("--demo", action="store_true", help="Run the keyboard demo instead of webcam mode.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index to open in camera mode.")
    parser.add_argument("--width", type=int, default=1280, help="Camera capture width.")
    parser.add_argument("--height", type=int, default=720, help="Camera capture height.")
    parser.add_argument("--model", help="Path to hand_landmarker.task for MediaPipe Tasks-based installs.")
    parser.add_argument("--no-actions", action="store_true", help="Disable Windows command execution and stay in simulation mode.")
    parser.add_argument("--pointer", action="store_true", dest="pointer_enabled", default=argparse.SUPPRESS, help="Enable cursor movement in navigation mode.")
    parser.add_argument("--no-pointer", action="store_false", dest="pointer_enabled", default=argparse.SUPPRESS, help="Disable cursor movement even in navigation mode.")
    parser.add_argument("--debug", action="store_true", help="Log gesture state changes and fired actions.")
    parser.add_argument("--debug-log", type=Path, help="Write sampled gesture/action telemetry to a CSV file.")
    parser.add_argument("--debug-log-interval", type=int, default=3, help="Write one debug CSV row every N frames, plus every executed action.")
    parser.add_argument("--activation-frames", type=int, default=config_default("activation_frames"), help="Frames required to hold a gesture before firing an action.")
    parser.add_argument("--stable-window", type=int, default=config_default("stable_window_size"), help="Window size used for gesture stabilization.")
    parser.add_argument("--stable-count", type=int, default=config_default("stable_count"), help="How many matching frames are required before a stable gesture is accepted.")
    parser.add_argument("--cooldown", type=float, default=config_default("command_cooldown_seconds"), help="Default cooldown between repeated command executions.")
    parser.add_argument("--tracking-reset-frames", type=int, default=config_default("tracking_loss_reset_frames"), help="How many lost frames trigger a full gesture state reset.")
    parser.add_argument("--min-detection-confidence", type=float, default=config_default("min_detection_confidence"), help="MediaPipe hand detection confidence threshold.")
    parser.add_argument("--min-tracking-confidence", type=float, default=config_default("min_tracking_confidence"), help="MediaPipe hand tracking confidence threshold.")
    parser.add_argument("--min-presence-confidence", type=float, default=config_default("min_presence_confidence"), help="MediaPipe Tasks hand presence confidence threshold.")
    parser.add_argument("--low-light-enhancement", action="store_true", dest="low_light_enhancement", default=argparse.SUPPRESS, help="Enable adaptive low-light preprocessing for tracking.")
    parser.add_argument("--no-low-light-enhancement", action="store_false", dest="low_light_enhancement", default=argparse.SUPPRESS, help="Disable adaptive low-light preprocessing for tracking.")
    parser.add_argument("--low-light-threshold", type=float, default=config_default("low_light_threshold"), help="Mean frame brightness below which low-light preprocessing turns on.")
    parser.add_argument("--low-light-gamma", type=float, default=config_default("low_light_gamma"), help="Brightness boost strength used by low-light preprocessing.")
    parser.add_argument("--pointer-smoothing", type=float, default=config_default("pointer_smoothing"), help="Pointer response factor between 0.55 and 1.0. Lower is steadier; higher feels faster.")
    parser.add_argument("--pointer-margin", type=float, default=config_default("pointer_margin"), help="Camera-frame margin reserved as a dead zone for cursor mapping.")
    parser.add_argument("--clear-calibration", action="store_true", help="Ignore saved pointer calibration for this run.")
    parser.add_argument("--scroll-deadzone", type=float, default=config_default("scroll_deadzone"), help="Vertical hand movement ignored before scroll starts.")
    parser.add_argument("--scroll-max-deflection", type=float, default=config_default("scroll_max_deflection"), help="Vertical hand movement treated as full scroll speed.")
    parser.add_argument("--scroll-interval", type=float, default=config_default("scroll_interval_seconds"), help="Seconds between repeated scroll wheel events.")
    parser.add_argument("--scroll-max-clicks", type=int, default=config_default("scroll_max_wheel_clicks"), help="Maximum wheel clicks per scroll tick.")
    parser.set_defaults(
        pointer_enabled=config_default("pointer_enabled"),
        low_light_enhancement=config_default("low_light_enhancement"),
    )
    return parser


def main() -> None:
    bootstrap_parser = argparse.ArgumentParser(add_help=False)
    bootstrap_parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE_PATH)
    bootstrap_parser.add_argument("--reset-profile", action="store_true")
    bootstrap_args, _ = bootstrap_parser.parse_known_args()

    profile_path = bootstrap_args.profile.expanduser()
    profile_defaults = {}
    if not bootstrap_args.reset_profile:
        profile_defaults = load_profile_settings(profile_path)

    args = build_parser(profile_defaults).parse_args()
    profile_path = args.profile.expanduser()

    if args.summarize_log:
        try:
            summarize_debug_log(args.summarize_log.expanduser())
        except RuntimeError as error:
            print(error)
        return

    if args.demo:
        run_demo_mode()
        return

    if args.debug:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")

    pointer_calibration = PointerCalibration()
    if not args.reset_profile and not args.clear_calibration:
        pointer_calibration = parse_pointer_calibration(profile_defaults.get("pointer_calibration"))

    config = AppConfig(
        activation_frames=max(2, args.activation_frames),
        stable_window_size=max(3, args.stable_window),
        stable_count=max(2, min(args.stable_count, args.stable_window)),
        command_cooldown_seconds=max(0.1, args.cooldown),
        tracking_loss_reset_frames=max(2, args.tracking_reset_frames),
        min_detection_confidence=min(max(args.min_detection_confidence, 0.1), 0.9),
        min_tracking_confidence=min(max(args.min_tracking_confidence, 0.1), 0.9),
        min_presence_confidence=min(max(args.min_presence_confidence, 0.1), 0.9),
        low_light_enhancement=bool(args.low_light_enhancement),
        low_light_threshold=min(max(args.low_light_threshold, 0.0), 255.0),
        low_light_gamma=min(max(args.low_light_gamma, 0.5), 3.0),
        pointer_smoothing=args.pointer_smoothing,
        pointer_margin=args.pointer_margin,
        pointer_enabled=bool(args.pointer_enabled),
        pointer_calibration=pointer_calibration,
        scroll_deadzone=min(max(args.scroll_deadzone, 0.02), 0.2),
        scroll_max_deflection=min(max(args.scroll_max_deflection, 0.08), 0.8),
        scroll_interval_seconds=max(args.scroll_interval, 0.04),
        scroll_max_wheel_clicks=max(1, args.scroll_max_clicks),
        debug_logging=args.debug,
        debug_log_path=args.debug_log.expanduser() if args.debug_log else None,
        debug_log_interval_frames=max(1, args.debug_log_interval),
    )

    if args.save_profile:
        try:
            save_profile_settings(profile_path, config)
        except OSError as error:
            print(f"Could not save profile before launch: {error}")

    try:
        app = CameraGestureApp(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            model_path=args.model,
            actions_enabled=not args.no_actions,
            config=config,
            profile_path=profile_path,
            save_profile=args.save_profile,
        )
        app.run()
    except RuntimeError as error:
        print(error)
        print("Tip: install the required packages or rerun with --demo for a presentation-safe backup.")
