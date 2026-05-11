from __future__ import annotations

import csv
import logging
import os
from collections import deque
from dataclasses import replace
from pathlib import Path
import time
from typing import Deque, Optional, TextIO

import numpy as np

# MediaPipe can emit native C++ warnings for internal calculators even when
# tracking is working normally. Keep those quiet unless the user overrides it.
os.environ.setdefault("GLOG_minloglevel", "2")

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core.base_options import BaseOptions as MpBaseOptions
except ImportError:
    mp_vision = None
    MpBaseOptions = None

from .commands import GestureCommandRouter
from .config import AppConfig, PointerCalibration, load_profile_settings, save_profile_settings
from .constants import (
    ACTION_COOLDOWNS,
    DEFAULT_MODEL_CANDIDATES,
    GESTURE_ACTIONS,
    MODE_ACTIONS,
    MODE_ACTION_SOURCE_GESTURES,
    MODE_ACTION_TARGETS,
)
from .controls import PointerController, ScrollController
from .models import CommandEvent, GesturePrediction, OverlayButton, PointerState, ScrollState
from .recognizer import GestureRecognizer, GestureStabilizer
from .system import SystemController

LOGGER = logging.getLogger("GestureSystem")

class CameraGestureApp:
    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        model_path: Optional[str] = None,
        actions_enabled: bool = True,
        config: Optional[AppConfig] = None,
        profile_path: Optional[Path] = None,
        save_profile: bool = False,
    ) -> None:
        if cv2 is None or mp is None:
            raise RuntimeError(
                "Camera mode requires both opencv-python and mediapipe. "
                "Install them first or run with --demo."
            )

        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.config = config or AppConfig()
        self.profile_path = profile_path
        self.save_profile = save_profile
        self.recognizer = GestureRecognizer()
        self.stabilizer = GestureStabilizer(
            window_size=self.config.stable_window_size,
            stable_count=self.config.stable_count,
        )
        self.history: Deque[str] = deque(maxlen=6)
        self.command_history: Deque[str] = deque(maxlen=5)
        self.frame_timestamp_ms = 0
        self.backend = ""
        self.preview_visible = True
        self.system_controller = SystemController(enabled=actions_enabled)
        self.pointer_controller = PointerController(
            system_controller=self.system_controller,
            smoothing=self.config.pointer_smoothing,
            frame_margin=self.config.pointer_margin,
            calibration=self.config.pointer_calibration,
            enabled=self.config.pointer_enabled,
        )
        self.scroll_controller = ScrollController(
            system_controller=self.system_controller,
            enabled=self.config.pointer_enabled,
            deadzone=self.config.scroll_deadzone,
            max_deflection=self.config.scroll_max_deflection,
            interval_seconds=self.config.scroll_interval_seconds,
            max_wheel_clicks=self.config.scroll_max_wheel_clicks,
        )
        self.command_router = GestureCommandRouter(
            mode="navigation",
            activation_frames=self.config.activation_frames,
            cooldown_seconds=self.config.command_cooldown_seconds,
            action_cooldowns=ACTION_COOLDOWNS,
        )
        self.status_message = "System ready. Point to aim, pinch to left click, two-finger pinch to right click."
        self.status_message_frames = 180
        self.tracking_lost_frames = 0
        self.tracking_was_active = False
        self.last_logged_raw = "UNKNOWN"
        self.last_logged_stable = "UNKNOWN"
        self.frame_index = 0
        self.last_frame_brightness = 0.0
        self.low_light_boost_active = False
        self.low_light_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        inverse_gamma = 1.0 / max(0.2, self.config.low_light_gamma)
        self.low_light_lookup_table = np.array(
            [min(255, max(0, round(((index / 255.0) ** inverse_gamma) * 255))) for index in range(256)],
            dtype=np.uint8,
        )
        self.debug_log_file: Optional[TextIO] = None
        self.debug_log_writer: Optional[csv.DictWriter] = None
        self.window_name = "Gesture Based System"
        self.fullscreen_enabled = False
        self.calibration_active = False
        self.calibration_samples: list[tuple[float, float]] = []
        self.calibration_started_at = 0.0
        self.controls_panel_visible = False
        self.controls_button: Optional[OverlayButton] = None
        self.controls_close_button: Optional[OverlayButton] = None
        self.profile_load_button: Optional[OverlayButton] = None
        self.profile_save_button: Optional[OverlayButton] = None
        self.profile_reset_button: Optional[OverlayButton] = None

        if self.config.debug_log_path is not None:
            self.config.debug_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.debug_log_file = self.config.debug_log_path.open("w", newline="", encoding="utf-8")
            self.debug_log_writer = csv.DictWriter(
                self.debug_log_file,
                fieldnames=[
                    "timestamp_monotonic",
                    "frame",
                    "mode",
                    "tracking",
                    "raw_gesture",
                    "raw_confidence",
                    "stable_gesture",
                    "stable_confidence",
                    "action_id",
                    "action_label",
                    "action_executed",
                    "blocked_reason",
                    "pointer_label",
                    "pointer_active",
                    "pointer_x",
                    "pointer_y",
                    "scroll_label",
                    "scroll_direction",
                    "scroll_intensity",
                    "frame_brightness",
                    "low_light_boost",
                ],
            )
            self.debug_log_writer.writeheader()

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.backend = "solutions"
            self.mp_hands = mp.solutions.hands
            self.mp_draw = mp.solutions.drawing_utils
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
            self.landmarker = None
            self.hand_connections = None
        elif mp_vision is not None and MpBaseOptions is not None:
            resolved_model_path = self._resolve_model_path(model_path)
            if resolved_model_path is None:
                searched = ", ".join(DEFAULT_MODEL_CANDIDATES)
                raise RuntimeError(
                    "Your MediaPipe install uses the Tasks API, which needs a hand landmarker model file. "
                    f"Add `hand_landmarker.task` to this project (searched: {searched}) "
                    "or pass `--model path\\to\\hand_landmarker.task`."
                )

            self.backend = "tasks"
            options = mp_vision.HandLandmarkerOptions(
                base_options=MpBaseOptions(model_asset_path=str(resolved_model_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=self.config.min_detection_confidence,
                min_hand_presence_confidence=self.config.min_presence_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
            self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
            self.hand_connections = mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
            self.hands = None
        else:
            raise RuntimeError(
                "Unsupported MediaPipe install detected. Install a build with hand landmark support "
                "or run with --demo."
            )

    def run(self) -> None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.width, self.height)
        cv2.setMouseCallback(self.window_name, self._handle_mouse_event)
        capture = cv2.VideoCapture(self.camera_index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not capture.isOpened():
            raise RuntimeError("Could not open webcam. Try a different camera index or use --demo.")

        try:
            while True:
                success, frame = capture.read()
                if not success:
                    raise RuntimeError("Webcam frame could not be read.")

                frame = cv2.flip(frame, 1)
                (
                    annotated_frame,
                    stable_prediction,
                    raw_prediction,
                    tracking_active,
                    command_event,
                    pointer_state,
                    scroll_state,
                ) = self._process_frame(frame)
                display_frame = annotated_frame if self.preview_visible else self._build_hidden_preview(annotated_frame)
                self._draw_overlay(
                    display_frame,
                    stable_prediction,
                    raw_prediction,
                    tracking_active,
                    command_event,
                    pointer_state,
                    scroll_state,
                )
                display_frame = self._fit_frame_to_window(display_frame)
                self._draw_clickable_controls(display_frame)
                self._tick_status_message()

                cv2.imshow(self.window_name, display_frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or self._window_should_close():
                    break
                if key == ord("r"):
                    self._reset_tracking_state("Gesture and command history cleared.")
                    self.command_history.clear()
                if key == ord("1"):
                    self._change_mode("navigation")
                if key == ord("2"):
                    self._change_mode("accessibility")
                if key == ord("3"):
                    self._change_mode("desktop")
                if key == ord("v"):
                    self.preview_visible = not self.preview_visible
                    state = "visible" if self.preview_visible else "hidden"
                    self._set_status_message(f"Preview is now {state}.")
                if key in {ord("c"), ord("C")}:
                    self._toggle_calibration()
                if key == ord("x"):
                    self.system_controller.enabled = not self.system_controller.enabled
                    if not self.system_controller.enabled:
                        self.pointer_controller.reset()
                        self.scroll_controller.reset()
                    state = "enabled" if self.system_controller.enabled else "paused"
                    self._set_status_message(f"System actions are now {state}.")
                if key in {ord("s"), ord("S")}:
                    self._save_profile_from_app()
                if key in {ord("l"), ord("L")}:
                    self._load_profile_from_app()
                if key in {ord("d"), ord("D")}:
                    self._reset_profile_defaults()
                if key == ord("f"):
                    self.fullscreen_enabled = not self.fullscreen_enabled
                    fullscreen_flag = cv2.WINDOW_FULLSCREEN if self.fullscreen_enabled else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, fullscreen_flag)
                    state = "enabled" if self.fullscreen_enabled else "disabled"
                    self._set_status_message(f"Fullscreen {state}.")
        finally:
            capture.release()
            cv2.destroyAllWindows()
            if self.hands is not None:
                self.hands.close()
            if self.landmarker is not None:
                self.landmarker.close()
            if self.debug_log_file is not None:
                self.debug_log_file.close()
            if self.save_profile and self.profile_path is not None:
                self._save_profile()

    def _window_should_close(self) -> bool:
        try:
            return cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def _process_frame(self, frame):
        raw_prediction = GesturePrediction("UNKNOWN", GESTURE_ACTIONS["UNKNOWN"], 0.0)
        tracking_active = False
        pointer_state = self.pointer_controller.idle_state()
        scroll_state = self.scroll_controller.idle_state()
        pointer_landmark = None
        pinch_candidate = False
        frame_height, frame_width = frame.shape[:2]
        rgb_frame = self._prepare_tracking_frame(frame)

        if self.backend == "solutions":
            results = self.hands.process(rgb_frame)
            if results.multi_hand_landmarks:
                tracking_active = True
                hand_landmarks = results.multi_hand_landmarks[0]
                handedness = "Right"

                if results.multi_handedness:
                    handedness = results.multi_handedness[0].classification[0].label

                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                )
                raw_prediction = self.recognizer.recognize(hand_landmarks.landmark, handedness)
                pinch_candidate = self.recognizer.is_pinch_candidate(hand_landmarks.landmark)
                pointer_landmark = hand_landmarks.landmark[GestureRecognizer.INDEX_TIP]
        elif self.backend == "tasks":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
            self.frame_timestamp_ms += 33

            if results.hand_landmarks:
                tracking_active = True
                hand_landmarks = results.hand_landmarks[0]
                handedness = "Right"

                if results.handedness and results.handedness[0]:
                    handedness = results.handedness[0][0].category_name or "Right"

                self._draw_task_landmarks(frame, hand_landmarks)
                raw_prediction = self.recognizer.recognize(hand_landmarks, handedness)
                pinch_candidate = self.recognizer.is_pinch_candidate(hand_landmarks)
                pointer_landmark = hand_landmarks[GestureRecognizer.INDEX_TIP]

        self._update_tracking_state(tracking_active)
        if self.calibration_active and tracking_active and pointer_landmark is not None:
            self._record_calibration_sample(pointer_landmark.x, pointer_landmark.y)

        stable_prediction = self.stabilizer.update(raw_prediction.name)
        self._log_gesture_changes(raw_prediction, stable_prediction)
        self._push_history(stable_prediction.name)
        now = time.monotonic()

        if self.calibration_active:
            self.pointer_controller.release()
            self.scroll_controller.release()
            sample_count = len(self.calibration_samples)
            progress = min(sample_count / 90.0, 1.0)
            command_event = CommandEvent(None, f"Calibrating pointer range ({sample_count} samples)", progress, False)
            pointer_state = self.pointer_controller.hold_state("Calibrating")
        elif self._should_drive_pointer(tracking_active, stable_prediction.name, raw_prediction.name, pointer_landmark, pinch_candidate):
            self.scroll_controller.release()
            pointer_state = self.pointer_controller.update(pointer_landmark.x, pointer_landmark.y, frame_width, frame_height)
        elif self._should_scroll(tracking_active, stable_prediction.name, raw_prediction.name, pointer_landmark):
            self.pointer_controller.release()
            pointer_state = self.pointer_controller.hold_state("Scrolling")
            scroll_state = self.scroll_controller.update(
                pointer_landmark.x,
                pointer_landmark.y,
                frame_width,
                frame_height,
                now,
            )
        elif self._should_hold_pointer(tracking_active):
            self.pointer_controller.release()
            self.scroll_controller.release()
            hold_label = "Click ready" if pinch_candidate else "Lifted"
            pointer_state = self.pointer_controller.hold_state(hold_label)
        else:
            self.pointer_controller.release()
            self.scroll_controller.release()
            pointer_state = self.pointer_controller.idle_state()
            scroll_state = self.scroll_controller.idle_state()

        self._draw_pointer_guides(frame, pointer_state, frame_width, frame_height)
        self._draw_scroll_guides(frame, scroll_state)
        self._draw_calibration_guides(frame, frame_width, frame_height)

        if not self.calibration_active:
            command_event = self.command_router.update(stable_prediction.name, now)
            if command_event.executed:
                self._handle_command(command_event)

        self._write_debug_sample(
            now,
            raw_prediction,
            stable_prediction,
            tracking_active,
            command_event,
            pointer_state,
            scroll_state,
        )
        self.frame_index += 1

        return frame, stable_prediction, raw_prediction, tracking_active, command_event, pointer_state, scroll_state

    @staticmethod
    def _resolve_model_path(model_path: Optional[str]) -> Optional[Path]:
        candidates = []
        if model_path:
            candidates.append(Path(model_path))
        candidates.extend(Path(candidate) for candidate in DEFAULT_MODEL_CANDIDATES)

        for candidate in candidates:
            resolved = candidate.expanduser()
            if resolved.exists():
                return resolved.resolve()

        return None

    def _draw_task_landmarks(self, frame, hand_landmarks) -> None:
        frame_height, frame_width = frame.shape[:2]

        for connection in self.hand_connections:
            start = hand_landmarks[connection.start]
            end = hand_landmarks[connection.end]
            start_point = (int(start.x * frame_width), int(start.y * frame_height))
            end_point = (int(end.x * frame_width), int(end.y * frame_height))
            cv2.line(frame, start_point, end_point, (0, 255, 255), 2)

        for landmark in hand_landmarks:
            center = (int(landmark.x * frame_width), int(landmark.y * frame_height))
            cv2.circle(frame, center, 5, (80, 220, 120), -1)

    @staticmethod
    def _build_hidden_preview(frame):
        return frame * 0

    def _prepare_tracking_frame(self, frame):
        if not self.config.low_light_enhancement:
            self.low_light_boost_active = False
            self.last_frame_brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.last_frame_brightness = float(gray_frame.mean())

        if self.last_frame_brightness >= self.config.low_light_threshold:
            self.low_light_boost_active = False
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab_frame)
        boosted_lightness = self.low_light_clahe.apply(lightness)
        boosted_lab = cv2.merge((boosted_lightness, channel_a, channel_b))
        boosted_bgr = cv2.cvtColor(boosted_lab, cv2.COLOR_LAB2BGR)
        boosted_bgr = cv2.LUT(boosted_bgr, self.low_light_lookup_table)
        boosted_bgr = cv2.bilateralFilter(boosted_bgr, 5, 35, 35)

        self.low_light_boost_active = True
        return cv2.cvtColor(boosted_bgr, cv2.COLOR_BGR2RGB)

    def _should_drive_pointer(
        self,
        tracking_active: bool,
        stable_gesture: str,
        raw_gesture: str,
        pointer_landmark,
        pinch_candidate: bool,
    ) -> bool:
        return (
            tracking_active
            and pointer_landmark is not None
            and self.command_router.mode == "navigation"
            and not self.command_router.mode_select_active
            and stable_gesture == "POINT"
            and raw_gesture not in {"PINCH", "TWO_FINGER_PINCH"}
            and not pinch_candidate
            and self.pointer_controller.enabled
        )

    def _should_scroll(
        self,
        tracking_active: bool,
        stable_gesture: str,
        raw_gesture: str,
        pointer_landmark,
    ) -> bool:
        return (
            tracking_active
            and pointer_landmark is not None
            and self.command_router.mode == "navigation"
            and not self.command_router.mode_select_active
            and stable_gesture == "PEACE"
            and raw_gesture in {"PEACE", "UNKNOWN"}
            and self.scroll_controller.enabled
        )

    def _should_hold_pointer(self, tracking_active: bool) -> bool:
        return (
            tracking_active
            and self.command_router.mode == "navigation"
            and not self.command_router.mode_select_active
            and self.pointer_controller.enabled
        )

    def _update_tracking_state(self, tracking_active: bool) -> None:
        if tracking_active:
            if not self.tracking_was_active:
                self._set_status_message("Tracking acquired.")
                self._debug("tracking=active")

            self.tracking_lost_frames = 0
            self.tracking_was_active = True
            return

        if self.tracking_was_active:
            self.tracking_lost_frames += 1
            if self.tracking_lost_frames == 1:
                self._debug("tracking=lost")

            if self.tracking_lost_frames >= self.config.tracking_loss_reset_frames:
                self._reset_tracking_state("Tracking lost. Gesture state reset.")
                self.tracking_was_active = False
                self._debug("tracking=reset_after_loss")

    def _reset_tracking_state(self, status_message: Optional[str] = None) -> None:
        self.stabilizer.reset()
        self.command_router.reset_hold()
        self.pointer_controller.reset()
        self.scroll_controller.reset()
        self.history.clear()
        self.tracking_lost_frames = 0
        self.last_logged_raw = "UNKNOWN"
        self.last_logged_stable = "UNKNOWN"
        if status_message is not None:
            self._set_status_message(status_message)

    def _toggle_calibration(self) -> None:
        if self.calibration_active:
            self._finish_calibration()
            return

        self.calibration_active = True
        self.calibration_samples.clear()
        self.calibration_started_at = time.monotonic()
        self.command_router.reset_hold()
        self.pointer_controller.reset()
        self.scroll_controller.reset()
        self._set_status_message("Calibration started. Point around your comfortable movement area, then press c again.")

    def _record_calibration_sample(self, landmark_x: float, landmark_y: float) -> None:
        self.calibration_samples.append(
            (
                min(max(landmark_x, 0.0), 1.0),
                min(max(landmark_y, 0.0), 1.0),
            )
        )

    def _finish_calibration(self) -> None:
        self.calibration_active = False
        self.command_router.reset_hold()

        if len(self.calibration_samples) < 15:
            self._set_status_message(f"Calibration canceled. Only {len(self.calibration_samples)} tracked samples.")
            return

        xs = [sample[0] for sample in self.calibration_samples]
        ys = [sample[1] for sample in self.calibration_samples]
        padding = 0.035
        min_x = max(0.0, min(xs) - padding)
        max_x = min(1.0, max(xs) + padding)
        min_y = max(0.0, min(ys) - padding)
        max_y = min(1.0, max(ys) + padding)

        if (max_x - min_x) < 0.18 or (max_y - min_y) < 0.18:
            self._set_status_message("Calibration canceled. Move through a wider area and try again.")
            return

        calibration = PointerCalibration(
            enabled=True,
            min_x=min_x,
            max_x=max_x,
            min_y=min_y,
            max_y=max_y,
        ).normalized()
        self.pointer_controller.set_calibration(calibration)
        self._set_status_message(
            "Calibration saved for this session."
            if not self.save_profile
            else "Calibration saved and will be written to your profile."
        )
        self._debug(
            "calibration="
            f"x:{calibration.min_x:.3f}-{calibration.max_x:.3f} "
            f"y:{calibration.min_y:.3f}-{calibration.max_y:.3f}"
        )

        if self.save_profile and self.profile_path is not None:
            self._save_profile()

    def _save_profile(self) -> None:
        if self.profile_path is None:
            return

        try:
            save_profile_settings(
                self.profile_path,
                self._current_profile_config(),
            )
        except OSError as error:
            self._set_status_message(f"Profile could not be saved: {error}")
            self._debug(f"profile_save_failed={error}")

    def _current_profile_config(self) -> AppConfig:
        return replace(
            self.config,
            pointer_calibration=self.pointer_controller.calibration,
        )

    def _save_profile_from_app(self) -> None:
        if self.profile_path is None:
            self._set_status_message("Profile save unavailable. No profile path was configured.")
            return

        try:
            save_profile_settings(self.profile_path, self._current_profile_config())
        except OSError as error:
            self._set_status_message(f"Profile could not be saved: {error}")
            self._debug(f"profile_save_failed={error}")
            return

        self._set_status_message(f"Profile saved to {self.profile_path.name}.")
        self._debug(f"profile_saved={self.profile_path}")

    def _load_profile_from_app(self) -> None:
        if self.profile_path is None:
            self._set_status_message("Profile load unavailable. No profile path was configured.")
            return

        if not self.profile_path.exists():
            self._set_status_message(f"No saved profile found at {self.profile_path.name}.")
            return

        settings = load_profile_settings(self.profile_path)
        if not settings:
            self._set_status_message(f"Profile could not be loaded from {self.profile_path.name}.")
            return

        try:
            loaded_config = replace(
                self.config,
                **settings,
                debug_logging=self.config.debug_logging,
                debug_log_path=self.config.debug_log_path,
                debug_log_interval_frames=self.config.debug_log_interval_frames,
            )
        except TypeError as error:
            self._set_status_message(f"Profile could not be applied: {error}")
            self._debug(f"profile_apply_failed={error}")
            return

        self._apply_runtime_config(loaded_config)
        self._set_status_message(f"Profile loaded from {self.profile_path.name}.")
        self._debug(f"profile_loaded={self.profile_path}")

    def _reset_profile_defaults(self) -> None:
        default_config = replace(
            AppConfig(),
            debug_logging=self.config.debug_logging,
            debug_log_path=self.config.debug_log_path,
            debug_log_interval_frames=self.config.debug_log_interval_frames,
        )
        self._apply_runtime_config(default_config)

        if self.profile_path is None:
            self._set_status_message("Default settings applied for this session.")
            return

        try:
            save_profile_settings(self.profile_path, self._current_profile_config())
        except OSError as error:
            self._set_status_message(f"Defaults applied, but profile could not be saved: {error}")
            self._debug(f"profile_reset_save_failed={error}")
            return

        self._set_status_message(f"Default settings applied and saved to {self.profile_path.name}.")
        self._debug(f"profile_reset_defaults={self.profile_path}")

    def _apply_runtime_config(self, config: AppConfig) -> None:
        self.config = config
        self.stabilizer = GestureStabilizer(
            window_size=self.config.stable_window_size,
            stable_count=self.config.stable_count,
        )
        self.pointer_controller.smoothing = min(max(self.config.pointer_smoothing, 0.55), 1.0)
        self.pointer_controller.frame_margin = min(max(self.config.pointer_margin, 0.0), 0.45)
        self.pointer_controller.enabled = self.config.pointer_enabled
        self.pointer_controller.set_calibration(self.config.pointer_calibration)
        self.scroll_controller.enabled = self.config.pointer_enabled
        self.scroll_controller.deadzone = min(max(self.config.scroll_deadzone, 0.02), 0.2)
        self.scroll_controller.max_deflection = max(self.config.scroll_max_deflection, self.scroll_controller.deadzone + 0.01)
        self.scroll_controller.interval_seconds = max(0.04, self.config.scroll_interval_seconds)
        self.scroll_controller.max_wheel_clicks = max(1, self.config.scroll_max_wheel_clicks)
        self.command_router = GestureCommandRouter(
            mode=self.command_router.mode,
            activation_frames=self.config.activation_frames,
            cooldown_seconds=self.config.command_cooldown_seconds,
            action_cooldowns=ACTION_COOLDOWNS,
        )
        inverse_gamma = 1.0 / max(0.2, self.config.low_light_gamma)
        self.low_light_lookup_table = np.array(
            [min(255, max(0, round(((index / 255.0) ** inverse_gamma) * 255))) for index in range(256)],
            dtype=np.uint8,
        )
        self.calibration_active = False
        self.calibration_samples.clear()
        self.history.clear()
        self.pointer_controller.reset()
        self.scroll_controller.reset()

    def _draw_pointer_guides(
        self,
        frame,
        pointer_state: PointerState,
        frame_width: int,
        frame_height: int,
    ) -> None:
        margin_x = int(frame_width * self.config.pointer_margin)
        margin_y = int(frame_height * self.config.pointer_margin)
        cv2.rectangle(
            frame,
            (margin_x, margin_y),
            (frame_width - margin_x, frame_height - margin_y),
            (60, 60, 60),
            1,
        )

        if pointer_state.source_position is None:
            return

        source_x, source_y = pointer_state.source_position
        cv2.circle(frame, (source_x, source_y), 12, (80, 220, 120), 2)
        cv2.circle(frame, (source_x, source_y), 3, (255, 255, 255), -1)

    def _draw_scroll_guides(self, frame, scroll_state: ScrollState) -> None:
        if not scroll_state.active or scroll_state.source_position is None or scroll_state.anchor_position is None:
            return

        source_x, source_y = scroll_state.source_position
        anchor_x, anchor_y = scroll_state.anchor_position
        color = (120, 200, 255) if scroll_state.direction else (220, 220, 220)

        cv2.line(frame, (anchor_x, anchor_y), (source_x, source_y), color, 2)
        cv2.circle(frame, (anchor_x, anchor_y), 7, (255, 255, 255), 1)
        cv2.circle(frame, (source_x, source_y), 10, color, 2)
        cv2.putText(
            frame,
            self._fit_text(scroll_state.label, 18),
            (source_x + 14, source_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    def _draw_calibration_guides(self, frame, frame_width: int, frame_height: int) -> None:
        calibration = self.pointer_controller.calibration
        if calibration.enabled:
            top_left = (int(calibration.min_x * frame_width), int(calibration.min_y * frame_height))
            bottom_right = (int(calibration.max_x * frame_width), int(calibration.max_y * frame_height))
            cv2.rectangle(frame, top_left, bottom_right, (120, 200, 255), 2)

        if not self.calibration_active:
            return

        if self.calibration_samples:
            xs = [sample[0] for sample in self.calibration_samples]
            ys = [sample[1] for sample in self.calibration_samples]
            top_left = (int(min(xs) * frame_width), int(min(ys) * frame_height))
            bottom_right = (int(max(xs) * frame_width), int(max(ys) * frame_height))
            cv2.rectangle(frame, top_left, bottom_right, (80, 220, 120), 2)

        elapsed = time.monotonic() - self.calibration_started_at
        label = f"Calibrating: {len(self.calibration_samples)} samples | {elapsed:.1f}s | press c to save"
        cv2.putText(
            frame,
            self._fit_text(label, 74),
            (24, max(42, frame_height - 28)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (80, 220, 120),
            2,
        )

    def _handle_command(self, command_event: CommandEvent) -> None:
        if command_event.action_id in MODE_ACTION_TARGETS:
            self._change_mode(
                MODE_ACTION_TARGETS[command_event.action_id],
                suppressed_gesture=MODE_ACTION_SOURCE_GESTURES.get(command_event.action_id),
            )
            return

        if command_event.action_id == "CANCEL_MODE_SELECT":
            self._remember_command("Mode select canceled")
            self._set_status_message("Mode select canceled.")
            self._debug("action=CANCEL_MODE_SELECT result=Mode select canceled")
            return

        if command_event.action_id == "TOGGLE_PREVIEW":
            self.preview_visible = not self.preview_visible
            state = "visible" if self.preview_visible else "hidden"
            self._remember_command(f"Preview {state}")
            self._set_status_message(f"Preview {state}. Tracking remains active.")
            self._debug(f"action=TOGGLE_PREVIEW result=Preview {state}")
            return

        if command_event.action_id == "TOGGLE_ACTIONS":
            self.system_controller.enabled = not self.system_controller.enabled
            if not self.system_controller.enabled:
                self.pointer_controller.reset()
                self.scroll_controller.reset()
            state = "enabled" if self.system_controller.enabled else "paused"
            self._remember_command(f"Actions {state}")
            self._set_status_message(f"System actions {state}.")
            self._debug(f"action=TOGGLE_ACTIONS result=System actions {state}")
            return

        result_message = self.system_controller.execute(command_event.action_id)
        self._remember_command(command_event.label)
        self._set_status_message(result_message)
        self._debug(
            f"action={command_event.action_id} raw_label={command_event.label} result={result_message}"
        )

    def _remember_command(self, label: str) -> None:
        if not self.command_history or self.command_history[-1] != label:
            self.command_history.append(label)

    def _change_mode(self, mode: str, suppressed_gesture: Optional[str] = None) -> None:
        self.command_router.set_mode(mode, suppressed_gesture=suppressed_gesture)
        self.pointer_controller.reset()
        self.scroll_controller.reset()
        label = "Desktop workflows" if mode == "desktop" else mode.title()
        self._remember_command(f"{label} mode")
        if suppressed_gesture is None:
            self._set_status_message(f"Mode changed to {label}.")
        else:
            self._set_status_message(f"Mode changed to {label}. Release gesture before the next action.")
        self._debug(f"mode={mode}")

    def _set_status_message(self, message: str) -> None:
        self.status_message = message
        self.status_message_frames = 180

    def _tick_status_message(self) -> None:
        if self.status_message_frames > 0:
            self.status_message_frames -= 1

    def _push_history(self, stable_name: str) -> None:
        if stable_name == "UNKNOWN":
            return

        if not self.history or self.history[-1] != stable_name:
            self.history.append(stable_name)

    def _log_gesture_changes(self, raw_prediction: GesturePrediction, stable_prediction: GesturePrediction) -> None:
        if raw_prediction.name != self.last_logged_raw:
            self._debug(f"raw={raw_prediction.name} confidence={raw_prediction.confidence:.2f}")
            self.last_logged_raw = raw_prediction.name

        if stable_prediction.name != self.last_logged_stable:
            self._debug(f"stable={stable_prediction.name} confidence={stable_prediction.confidence:.2f}")
            self.last_logged_stable = stable_prediction.name

    def _debug(self, message: str) -> None:
        if self.config.debug_logging:
            LOGGER.info(message)

    def _write_debug_sample(
        self,
        now: float,
        raw_prediction: GesturePrediction,
        stable_prediction: GesturePrediction,
        tracking_active: bool,
        command_event: CommandEvent,
        pointer_state: PointerState,
        scroll_state: ScrollState,
    ) -> None:
        if self.debug_log_writer is None:
            return

        should_write = (
            command_event.executed
            or self.frame_index % self.config.debug_log_interval_frames == 0
        )
        if not should_write:
            return

        pointer_x = ""
        pointer_y = ""
        if pointer_state.screen_position is not None:
            pointer_x, pointer_y = pointer_state.screen_position

        self.debug_log_writer.writerow(
            {
                "timestamp_monotonic": f"{now:.6f}",
                "frame": self.frame_index,
                "mode": self.command_router.mode,
                "tracking": int(tracking_active),
                "raw_gesture": raw_prediction.name,
                "raw_confidence": f"{raw_prediction.confidence:.3f}",
                "stable_gesture": stable_prediction.name,
                "stable_confidence": f"{stable_prediction.confidence:.3f}",
                "action_id": command_event.action_id or "",
                "action_label": command_event.label,
                "action_executed": int(command_event.executed),
                "blocked_reason": command_event.blocked_reason or "",
                "pointer_label": pointer_state.label,
                "pointer_active": int(pointer_state.active),
                "pointer_x": pointer_x,
                "pointer_y": pointer_y,
                "scroll_label": scroll_state.label,
                "scroll_direction": scroll_state.direction or "",
                "scroll_intensity": f"{scroll_state.intensity:.3f}",
                "frame_brightness": f"{self.last_frame_brightness:.3f}",
                "low_light_boost": int(self.low_light_boost_active),
            }
        )
        if command_event.executed and self.debug_log_file is not None:
            self.debug_log_file.flush()

    def _fit_frame_to_window(self, frame):
        try:
            _, _, window_width, window_height = cv2.getWindowImageRect(self.window_name)
        except Exception:
            return frame

        if window_width <= 0 or window_height <= 0:
            return frame

        frame_height, frame_width = frame.shape[:2]
        if window_width == frame_width and window_height == frame_height:
            return frame

        return cv2.resize(frame, (window_width, window_height), interpolation=cv2.INTER_LINEAR)

    def _handle_mouse_event(self, event, x: int, y: int, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if self.controls_panel_visible:
            if self.profile_load_button is not None and self.profile_load_button.contains(x, y):
                self._load_profile_from_app()
                return

            if self.profile_save_button is not None and self.profile_save_button.contains(x, y):
                self._save_profile_from_app()
                return

            if self.profile_reset_button is not None and self.profile_reset_button.contains(x, y):
                self._reset_profile_defaults()
                return

        if self.controls_panel_visible and self.controls_close_button is not None:
            if self.controls_close_button.contains(x, y):
                self.controls_panel_visible = False
                self._set_status_message("Controls panel hidden.")
                return

        if self.controls_button is not None and self.controls_button.contains(x, y):
            self.controls_panel_visible = not self.controls_panel_visible
            state = "shown" if self.controls_panel_visible else "hidden"
            self._set_status_message(f"Controls panel {state}.")

    def _draw_clickable_controls(self, frame) -> None:
        frame_height, frame_width = frame.shape[:2]
        padding = max(12, frame_width // 100)
        button_width = 142
        button_height = 38
        top_left = (frame_width - button_width - padding, padding)
        bottom_right = (frame_width - padding, padding + button_height)
        self.controls_button = OverlayButton("Controls", top_left, bottom_right)

        active_color = (80, 220, 120) if self.controls_panel_visible else (120, 200, 255)
        cv2.rectangle(frame, top_left, bottom_right, (18, 18, 18), -1)
        cv2.rectangle(frame, top_left, bottom_right, active_color, 2)
        cv2.putText(
            frame,
            "Controls",
            (top_left[0] + 16, top_left[1] + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )

        if self.controls_panel_visible:
            self._draw_controls_panel(frame)
        else:
            self.controls_close_button = None
            self.profile_load_button = None
            self.profile_save_button = None
            self.profile_reset_button = None

    def _draw_controls_panel(self, frame) -> None:
        frame_height, frame_width = frame.shape[:2]
        padding = max(18, frame_width // 80)
        panel_width = min(760, frame_width - (padding * 2))
        panel_height = min(620, frame_height - (padding * 2))
        top_left = (padding, padding)
        bottom_right = (padding + panel_width, padding + panel_height)
        self._draw_panel(frame, top_left, bottom_right, alpha=0.88)

        close_size = 32
        close_top_left = (bottom_right[0] - close_size - 12, top_left[1] + 12)
        close_bottom_right = (bottom_right[0] - 12, top_left[1] + 12 + close_size)
        self.controls_close_button = OverlayButton("Close", close_top_left, close_bottom_right)
        cv2.rectangle(frame, close_top_left, close_bottom_right, (50, 50, 50), -1)
        cv2.rectangle(frame, close_top_left, close_bottom_right, (120, 200, 255), 1)
        cv2.putText(
            frame,
            "X",
            (close_top_left[0] + 9, close_top_left[1] + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )

        text_x = top_left[0] + 22
        text_y = top_left[1] + 34
        cv2.putText(frame, "Controls and Keybinds", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)

        button_top = top_left[1] + 56
        button_width = 152
        button_height = 34
        button_gap = 12
        load_left = (text_x, button_top)
        load_right = (load_left[0] + button_width, load_left[1] + button_height)
        save_left = (load_right[0] + button_gap, button_top)
        save_right = (save_left[0] + button_width, save_left[1] + button_height)
        reset_left = (save_right[0] + button_gap, button_top)
        reset_right = (reset_left[0] + button_width, reset_left[1] + button_height)
        self.profile_load_button = OverlayButton("Load Profile", load_left, load_right)
        self.profile_save_button = OverlayButton("Save Profile", save_left, save_right)
        self.profile_reset_button = OverlayButton("Reset Defaults", reset_left, reset_right)
        self._draw_overlay_button(frame, self.profile_load_button, (120, 200, 255))
        self._draw_overlay_button(frame, self.profile_save_button, (80, 220, 120))
        self._draw_overlay_button(frame, self.profile_reset_button, (120, 200, 255))

        lines = self._controls_help_lines()
        line_height = 23
        y = button_top + button_height + 30
        max_lines = max(1, (bottom_right[1] - y - 16) // line_height)

        for index, line in enumerate(lines[:max_lines]):
            if line == "":
                y += line_height // 2
                continue

            is_heading = line.endswith(":")
            color = (80, 220, 120) if is_heading else (225, 225, 225)
            scale = 0.55 if is_heading else 0.48
            thickness = 2 if is_heading else 1
            cv2.putText(
                frame,
                self._fit_text(line, 88),
                (text_x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
            )
            y += line_height

    @staticmethod
    def _draw_overlay_button(frame, button: OverlayButton, color: tuple[int, int, int]) -> None:
        cv2.rectangle(frame, button.top_left, button.bottom_right, (30, 34, 42), -1)
        cv2.rectangle(frame, button.top_left, button.bottom_right, color, 1)
        label = CameraGestureApp._fit_text_to_width(
            button.label,
            button.bottom_right[0] - button.top_left[0] - 18,
            0.46,
            1,
        )
        cv2.putText(
            frame,
            label,
            (button.top_left[0] + 10, button.top_left[1] + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (246, 248, 252),
            1,
        )

    def _controls_help_lines(self) -> list[str]:
        return [
            "Mouse overlay:",
            "Click Controls to show or hide this panel. Click X to close it.",
            "",
            "Keyboard:",
            "q - quit camera mode",
            "r - reset gesture history, command hold state, pointer, and scroll state",
            "1 - Navigation mode for cursor movement, clicking, scrolling, confirm, and cancel",
            "2 - Accessibility mode for dictation, Narrator, preview, and action safety",
            "3 - Desktop mode for app switching, window snapping, and show desktop",
            "c - start pointer calibration; press c again to save the comfortable movement range",
            "v - hide or show the camera preview while keeping tracking active",
            "x - pause or resume Windows action execution",
            "s - save the current tuning and calibration profile",
            "l - load the saved profile into the running app",
            "d - reset tuning and calibration to defaults, then save the default profile",
            "f - toggle fullscreen preview",
            "",
            "Profile buttons:",
            "Load Profile - applies saved timing, pointer, scroll, confidence, and calibration settings",
            "Save Profile - writes current timing, pointer, scroll, confidence, and calibration settings",
            "Reset Defaults - restores default tuning, clears calibration, and saves those defaults",
            "",
            "Gesture mode switching:",
            "Hold OPEN_PALM to open mode select",
            "POINT - switch to Navigation mode",
            "PEACE - switch to Accessibility mode",
            "THUMBS_UP - switch to Desktop mode",
            "FIST - cancel mode select",
            "",
            "Navigation gestures:",
            "POINT - move the cursor while the pointing gesture is stable",
            "PINCH - left click",
            "TWO_FINGER_PINCH - right click by pinching with index and middle together",
            "PEACE - scroll mode; move above or below the anchor point to scroll",
            "THUMBS_UP - confirm or press Enter",
            "FIST - back or cancel",
            "OPEN_PALM - neutral ready state with no action",
            "",
            "Accessibility gestures:",
            "POINT - start Windows dictation",
            "PEACE - hide or show the preview",
            "THUMBS_UP - toggle Windows Narrator",
            "FIST - pause or resume system actions",
            "",
            "Desktop gestures:",
            "PINCH - switch apps",
            "PEACE - snap the active window left",
            "THUMBS_UP - snap the active window right",
            "FIST - show desktop",
            "",
            "Safety:",
            "Use --no-actions for simulation. The Controls panel can save or reset profiles.",
        ]

    @staticmethod
    def _draw_panel(frame, top_left: tuple[int, int], bottom_right: tuple[int, int], alpha: float = 0.72) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, top_left, bottom_right, (16, 18, 22), -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.rectangle(frame, top_left, bottom_right, (85, 92, 104), 1)

    @staticmethod
    def _fit_text(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text

        return text[: max(0, max_chars - 3)] + "..."

    @staticmethod
    def _fit_text_to_width(text: str, max_width: int, scale: float, thickness: int) -> str:
        if max_width <= 0:
            return ""

        if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] <= max_width:
            return text

        ellipsis = "..."
        available_width = max_width - cv2.getTextSize(ellipsis, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
        if available_width <= 0:
            return ellipsis

        trimmed = text
        while trimmed and cv2.getTextSize(trimmed, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > available_width:
            trimmed = trimmed[:-1]

        return trimmed.rstrip() + ellipsis

    @staticmethod
    def _draw_pill(
        frame,
        text: str,
        top_left: tuple[int, int],
        max_width: int,
        color: tuple[int, int, int],
    ) -> int:
        scale = 0.46
        thickness = 1
        text = CameraGestureApp._fit_text_to_width(text, max_width - 22, scale, thickness)
        text_width, text_height = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
        width = min(max_width, text_width + 22)
        height = 26
        bottom_right = (top_left[0] + width, top_left[1] + height)
        cv2.rectangle(frame, top_left, bottom_right, (28, 31, 38), -1)
        cv2.rectangle(frame, top_left, bottom_right, color, 1)
        cv2.circle(frame, (top_left[0] + 10, top_left[1] + height // 2), 4, color, -1)
        cv2.putText(
            frame,
            text,
            (top_left[0] + 18, top_left[1] + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (236, 238, 242),
            thickness,
        )
        return width

    @staticmethod
    def _draw_label_value(
        frame,
        label: str,
        value: str,
        origin: tuple[int, int],
        max_width: int,
        value_color: tuple[int, int, int] = (226, 229, 235),
    ) -> None:
        label_scale = 0.45
        value_scale = 0.55
        label_text = CameraGestureApp._fit_text_to_width(label.upper(), max_width, label_scale, 1)
        cv2.putText(
            frame,
            label_text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            label_scale,
            (150, 158, 170),
            1,
        )
        value_origin = (origin[0], origin[1] + 22)
        value_text = CameraGestureApp._fit_text_to_width(value, max_width, value_scale, 2)
        cv2.putText(
            frame,
            value_text,
            value_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            value_scale,
            value_color,
            2,
        )

    @staticmethod
    def _draw_progress_bar(
        frame,
        top_left: tuple[int, int],
        width: int,
        height: int,
        progress: float,
        color: tuple[int, int, int],
    ) -> None:
        clamped_progress = min(max(progress, 0.0), 1.0)
        bottom_right = (top_left[0] + width, top_left[1] + height)
        cv2.rectangle(frame, top_left, bottom_right, (48, 52, 62), -1)
        cv2.rectangle(
            frame,
            top_left,
            (top_left[0] + int(width * clamped_progress), bottom_right[1]),
            color,
            -1,
        )
        cv2.rectangle(frame, top_left, bottom_right, (224, 228, 236), 1)

    @staticmethod
    def _state_color(active: bool) -> tuple[int, int, int]:
        return (78, 210, 128) if active else (112, 176, 255)

    def _draw_overlay(
        self,
        frame,
        stable_prediction: GesturePrediction,
        raw_prediction: GesturePrediction,
        tracking_active: bool,
        command_event: CommandEvent,
        pointer_state: PointerState,
        scroll_state: ScrollState,
    ) -> None:
        frame_height, frame_width = frame.shape[:2]
        padding = max(12, frame_width // 96)
        header_height = max(74, min(92, frame_height // 9))
        bottom_height = max(82, min(98, frame_height // 8))
        map_width = min(max(260, frame_width // 5), 320)
        map_height = min(max(154, frame_height // 4), 210)

        header_left = (padding, padding)
        header_right = (frame_width - padding, padding + header_height)
        map_left = (frame_width - map_width - padding, padding + header_height + padding)
        map_right = (frame_width - padding, map_left[1] + map_height)
        bottom_left = (padding, frame_height - bottom_height - padding)
        bottom_right = (frame_width - padding, frame_height - padding)

        self._draw_panel(frame, header_left, header_right, alpha=0.42)
        self._draw_panel(frame, map_left, map_right, alpha=0.46)
        self._draw_panel(frame, bottom_left, bottom_right, alpha=0.48)

        title_x = header_left[0] + padding
        title_y = header_left[1] + 28
        cv2.putText(
            frame,
            "Gesture Based System",
            (title_x, title_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (246, 248, 252),
            2,
        )
        cv2.putText(
            frame,
            "Hands-free computer control prototype",
            (title_x, title_y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (188, 195, 205),
            1,
        )

        pill_y = header_left[1] + 16
        pill_x = title_x + min(360, max(270, frame_width // 4))
        mode_pill = "Mode Select" if self.command_router.mode_select_active else self.command_router.mode.title()
        for text, color in (
            (mode_pill, (120, 200, 255)),
            ("Tracking" if tracking_active else "Searching", self._state_color(tracking_active)),
            ("Actions on" if self.system_controller.enabled else "Actions paused", self._state_color(self.system_controller.enabled)),
        ):
            pill_width = self._draw_pill(frame, text, (pill_x, pill_y), max(105, frame_width // 9), color)
            pill_x += pill_width + 10

        controls_button_reserved_width = 170
        gesture_width = max(170, header_right[0] - pill_x - padding - controls_button_reserved_width)
        if gesture_width > 160:
            self._draw_label_value(
                frame,
                "Stable gesture",
                stable_prediction.name,
                (pill_x, header_left[1] + 20),
                gesture_width,
                (80, 220, 120) if stable_prediction.name != "UNKNOWN" else (210, 210, 210),
            )

        pointer_text = pointer_state.label
        if pointer_state.screen_position is not None:
            pointer_text += f" at {pointer_state.screen_position[0]}, {pointer_state.screen_position[1]}"

        scroll_text = scroll_state.label
        if scroll_state.intensity > 0:
            scroll_text += f" ({scroll_state.intensity:.0%})"

        light_text = f"{self.last_frame_brightness:.0f}"
        if self.low_light_boost_active:
            light_text += " with boost"

        if self.calibration_active:
            calibration_text = f"Recording {len(self.calibration_samples)} samples"
        elif self.pointer_controller.calibration.enabled:
            calibration_text = "Saved range on"
        else:
            calibration_text = "Off"

        map_x = map_left[0] + padding
        map_y = map_left[1] + 26
        map_width = map_right[0] - map_x - padding
        map_title = "Mode Select" if self.command_router.mode_select_active else "Gesture Map"
        cv2.putText(frame, map_title, (map_x, map_y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (246, 248, 252), 2)
        if self.command_router.mode_select_active:
            action_lines = [
                "POINT: Navigation",
                "PEACE: Accessibility",
                "THUMBS_UP: Desktop",
                "FIST: Cancel",
            ]
        else:
            current_mode_actions = MODE_ACTIONS[self.command_router.mode]
            if self.command_router.mode == "navigation":
                action_lines = ["POINT: Move cursor"]
            elif self.command_router.mode == "accessibility":
                action_lines = ["POINT: Dictation"]
            else:
                action_lines = ["OPEN_PALM: Neutral"]
            action_lines.extend(f"{gesture}: {label}" for gesture, (_, label) in current_mode_actions.items() if gesture != "POINT")

        row_y = map_y + 26
        row_spacing = 23
        max_rows = max(1, (map_right[1] - row_y - padding) // row_spacing)
        for index, line in enumerate(action_lines):
            if index >= max_rows:
                break

            row_top = row_y + (index * row_spacing) - 16
            if stable_prediction.name and line.startswith(stable_prediction.name + ":"):
                cv2.rectangle(frame, (map_x - 6, row_top), (map_right[0] - padding, row_top + 22), (36, 64, 48), -1)

            cv2.putText(
                frame,
                self._fit_text_to_width(line, map_width, 0.43, 1),
                (map_x, row_y + (index * row_spacing)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (226, 229, 235),
                1,
            )

        bottom_x = bottom_left[0] + padding
        bottom_y = bottom_left[1] + 25
        bottom_width = bottom_right[0] - bottom_x - padding
        pending_width = min(max(270, bottom_width // 3), 420)
        pending_label = f"Pending: {command_event.label} | Hold {command_event.progress:.0%}"
        cv2.putText(
            frame,
            self._fit_text_to_width(pending_label, pending_width, 0.54, 2),
            (bottom_x, bottom_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 255, 255),
            2,
        )

        progress_left = bottom_x + pending_width + 18
        progress_top = bottom_y - 15
        progress_width = max(180, bottom_right[0] - progress_left - padding)
        progress_color = (120, 200, 255) if command_event.blocked_reason else (80, 220, 120)
        self._draw_progress_bar(frame, (progress_left, progress_top), progress_width, 16, command_event.progress, progress_color)
        blocked_text = ""
        if command_event.blocked_reason:
            blocked_text = f" | {command_event.blocked_reason}"
            if command_event.cooldown_remaining > 0:
                blocked_text += f" ({command_event.cooldown_remaining:.1f}s)"

        recent_gestures = " -> ".join(list(self.history)[-3:]) if self.history else "None"
        recent_commands = " | ".join(list(self.command_history)[-3:]) if self.command_history else "None"
        summary_line = (
            f"Pointer: {pointer_text} | Scroll: {scroll_text} | Light: {light_text} | "
            f"Calibration: {calibration_text}"
        )
        cv2.putText(
            frame,
            self._fit_text_to_width(summary_line, bottom_width, 0.42, 1),
            (bottom_x, bottom_y + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (226, 229, 235),
            1,
        )
        cv2.putText(
            frame,
            self._fit_text_to_width(f"{self.status_message}{blocked_text} | Gestures: {recent_gestures} | Commands: {recent_commands}", bottom_width, 0.4, 1),
            (bottom_x, bottom_y + 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (188, 195, 205),
            1,
        )
