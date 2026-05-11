from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Iterable

from .constants import GESTURE_ACTIONS
from .models import GesturePrediction

class GestureStabilizer:
    def __init__(self, window_size: int = 7, stable_count: int = 4) -> None:
        self.window: Deque[str] = deque(maxlen=window_size)
        self.stable_count = stable_count
        self.stable_name = "UNKNOWN"

    def update(self, raw_name: str) -> GesturePrediction:
        self.window.append(raw_name)
        meaningful = [name for name in self.window if name != "UNKNOWN"]

        if not meaningful:
            self.stable_name = "UNKNOWN"
            return self._build_prediction("UNKNOWN", 0.0)

        counts = Counter(meaningful)
        best_name, best_count = counts.most_common(1)[0]
        confidence = best_count / max(1, len(self.window))

        if best_count >= self.stable_count:
            self.stable_name = best_name
            return self._build_prediction(best_name, confidence)

        return self._build_prediction(self.stable_name, confidence)

    def reset(self) -> None:
        self.window.clear()
        self.stable_name = "UNKNOWN"

    @staticmethod
    def _build_prediction(name: str, confidence: float) -> GesturePrediction:
        return GesturePrediction(
            name=name,
            action=GESTURE_ACTIONS.get(name, GESTURE_ACTIONS["UNKNOWN"]),
            confidence=confidence,
        )


class GestureRecognizer:
    WRIST = 0
    THUMB_TIP = 4
    THUMB_IP = 3
    THUMB_MCP = 2
    INDEX_MCP = 5
    INDEX_TIP = 8
    INDEX_PIP = 6
    MIDDLE_MCP = 9
    MIDDLE_TIP = 12
    MIDDLE_PIP = 10
    RING_MCP = 13
    RING_TIP = 16
    RING_PIP = 14
    PINKY_MCP = 17
    PINKY_TIP = 20
    PINKY_PIP = 18

    def recognize(self, landmarks: Iterable, handedness: str) -> GesturePrediction:
        points = list(landmarks)
        states = self._finger_states(points, handedness)
        curled = self._curled_finger_states(points)

        if all(states.values()):
            return GesturePrediction("OPEN_PALM", GESTURE_ACTIONS["OPEN_PALM"], 0.95)

        if self._is_two_finger_pinch(points):
            return GesturePrediction("TWO_FINGER_PINCH", GESTURE_ACTIONS["TWO_FINGER_PINCH"], 0.88)

        if self._is_pinch(points):
            return GesturePrediction("PINCH", GESTURE_ACTIONS["PINCH"], 0.91)

        if (
            states["index"]
            and states["middle"]
            and curled["ring"]
            and curled["pinky"]
        ):
            return GesturePrediction("PEACE", GESTURE_ACTIONS["PEACE"], 0.9)

        if self._is_point(points, states, curled):
            return GesturePrediction("POINT", GESTURE_ACTIONS["POINT"], 0.86)

        if self._is_fist(points, states, curled):
            return GesturePrediction("FIST", GESTURE_ACTIONS["FIST"], 0.92)

        if self._is_thumbs_up(points):
            return GesturePrediction("THUMBS_UP", GESTURE_ACTIONS["THUMBS_UP"], 0.88)

        return GesturePrediction("UNKNOWN", GESTURE_ACTIONS["UNKNOWN"], 0.2)

    def _finger_states(self, points: list, handedness: str) -> dict[str, bool]:
        thumb_tip = points[self.THUMB_TIP]
        thumb_ip = points[self.THUMB_IP]
        thumb_mcp = points[self.THUMB_MCP]
        palm_scale = self._palm_scale(points)
        handedness_value = handedness.lower()
        thumb_vertical = thumb_tip.y < thumb_ip.y < thumb_mcp.y

        if handedness_value == "right":
            thumb_extended = thumb_tip.x < thumb_ip.x < thumb_mcp.x
        else:
            thumb_extended = thumb_tip.x > thumb_ip.x > thumb_mcp.x

        thumb_span = self._distance(thumb_tip, thumb_mcp)
        thumb_separation = self._distance(thumb_tip, points[self.INDEX_MCP])

        return {
            "thumb": thumb_extended or thumb_vertical or (thumb_span > (palm_scale * 0.58) and thumb_separation > (palm_scale * 0.42)),
            "index": self._is_finger_extended(points, self.INDEX_TIP, self.INDEX_PIP, self.INDEX_MCP, palm_scale),
            "middle": self._is_finger_extended(points, self.MIDDLE_TIP, self.MIDDLE_PIP, self.MIDDLE_MCP, palm_scale),
            "ring": self._is_finger_extended(points, self.RING_TIP, self.RING_PIP, self.RING_MCP, palm_scale),
            "pinky": self._is_finger_extended(points, self.PINKY_TIP, self.PINKY_PIP, self.PINKY_MCP, palm_scale),
        }

    def _curled_finger_states(self, points: list) -> dict[str, bool]:
        palm_scale = self._palm_scale(points)
        return {
            "index": self._is_finger_curled(points, self.INDEX_TIP, self.INDEX_PIP, self.INDEX_MCP, palm_scale),
            "middle": self._is_finger_curled(points, self.MIDDLE_TIP, self.MIDDLE_PIP, self.MIDDLE_MCP, palm_scale),
            "ring": self._is_finger_curled(points, self.RING_TIP, self.RING_PIP, self.RING_MCP, palm_scale),
            "pinky": self._is_finger_curled(points, self.PINKY_TIP, self.PINKY_PIP, self.PINKY_MCP, palm_scale),
        }

    def _is_finger_extended(self, points: list, tip_index: int, pip_index: int, mcp_index: int, palm_scale: float) -> bool:
        finger_span, straightness = self._finger_metrics(points, tip_index, pip_index, mcp_index)
        return finger_span > (palm_scale * 0.78) and straightness > 0.76

    def _is_finger_curled(self, points: list, tip_index: int, pip_index: int, mcp_index: int, palm_scale: float) -> bool:
        finger_span, straightness = self._finger_metrics(points, tip_index, pip_index, mcp_index)
        return finger_span < (palm_scale * 0.68) or straightness < 0.72

    def _finger_metrics(self, points: list, tip_index: int, pip_index: int, mcp_index: int) -> tuple[float, float]:
        tip = points[tip_index]
        pip = points[pip_index]
        mcp = points[mcp_index]
        finger_span = self._distance(tip, mcp)
        finger_segments = self._distance(tip, pip) + self._distance(pip, mcp)
        straightness = finger_span / max(1e-6, finger_segments)
        return (finger_span, straightness)

    def _is_point(self, points: list, states: dict[str, bool], curled: dict[str, bool]) -> bool:
        if not states["index"] or states["middle"] or not curled["ring"] or not curled["pinky"]:
            return False

        wrist = points[self.WRIST]
        index_reach = self._distance(wrist, points[self.INDEX_TIP])
        middle_reach = self._distance(wrist, points[self.MIDDLE_TIP])
        fingertip_gap = self._distance(points[self.INDEX_TIP], points[self.MIDDLE_TIP])
        return index_reach > (middle_reach + 0.025) and fingertip_gap > 0.035

    def _is_fist(self, points: list, states: dict[str, bool], curled: dict[str, bool]) -> bool:
        folded_fingers = sum(curled.values())
        thumb_tip = points[self.THUMB_TIP]
        palm_scale = self._palm_scale(points)
        thumb_tucked = self._distance(thumb_tip, points[self.INDEX_MCP]) < (palm_scale * 0.9)
        return curled["index"] and folded_fingers >= 3 and (not states["thumb"] or thumb_tucked)

    def _is_pinch(self, points: list) -> bool:
        curled = self._curled_finger_states(points)
        pinch_distance = self._distance(points[self.THUMB_TIP], points[self.INDEX_TIP])
        index_reach = self._distance(points[self.INDEX_TIP], points[self.INDEX_MCP])
        thumb_reach = self._distance(points[self.THUMB_TIP], points[self.THUMB_MCP])
        relaxed_fingers = sum((curled["middle"], curled["ring"], curled["pinky"]))
        return pinch_distance < 0.1 and index_reach > 0.06 and thumb_reach > 0.05 and relaxed_fingers >= 2

    def _is_two_finger_pinch(self, points: list) -> bool:
        curled = self._curled_finger_states(points)
        palm_scale = self._palm_scale(points)
        thumb_index_distance = self._distance(points[self.THUMB_TIP], points[self.INDEX_TIP])
        thumb_middle_distance = self._distance(points[self.THUMB_TIP], points[self.MIDDLE_TIP])
        index_middle_distance = self._distance(points[self.INDEX_TIP], points[self.MIDDLE_TIP])
        index_span, index_straightness = self._finger_metrics(points, self.INDEX_TIP, self.INDEX_PIP, self.INDEX_MCP)
        middle_span, middle_straightness = self._finger_metrics(points, self.MIDDLE_TIP, self.MIDDLE_PIP, self.MIDDLE_MCP)
        thumb_reach = self._distance(points[self.THUMB_TIP], points[self.THUMB_MCP])
        support_fingers_folded = curled["ring"] and curled["pinky"]

        return (
            thumb_index_distance < max(0.105, palm_scale * 0.95)
            and thumb_middle_distance < max(0.13, palm_scale * 1.25)
            and index_middle_distance < max(0.065, palm_scale * 0.65)
            and index_span > (palm_scale * 0.48)
            and index_straightness > 0.5
            and middle_span > (palm_scale * 0.42)
            and middle_straightness > 0.42
            and thumb_reach > (palm_scale * 0.42)
            and support_fingers_folded
        )

    def is_pinch_candidate(self, landmarks: Iterable) -> bool:
        points = list(landmarks)
        pinch_distance = self._distance(points[self.THUMB_TIP], points[self.INDEX_TIP])
        return pinch_distance < 0.14

    def _is_thumbs_up(self, points: list) -> bool:
        curled = self._curled_finger_states(points)
        thumb_tip = points[self.THUMB_TIP]
        thumb_ip = points[self.THUMB_IP]
        thumb_mcp = points[self.THUMB_MCP]
        index_mcp = points[self.INDEX_MCP]
        palm_scale = self._palm_scale(points)

        thumb_vertical = (
            thumb_tip.y < (thumb_ip.y - max(0.018, palm_scale * 0.18))
            and thumb_tip.y < (thumb_mcp.y - max(0.045, palm_scale * 0.38))
            and thumb_tip.y < (index_mcp.y - max(0.04, palm_scale * 0.35))
        )
        thumb_reach = self._distance(thumb_tip, thumb_mcp)
        thumb_clearance = self._distance(thumb_tip, index_mcp)
        curled_fingers = curled["index"] and curled["middle"] and curled["ring"] and curled["pinky"]

        return (
            thumb_vertical
            and thumb_reach > (palm_scale * 0.62)
            and thumb_clearance > (palm_scale * 0.55)
            and curled_fingers
        )

    def _palm_scale(self, points: list) -> float:
        wrist = points[self.WRIST]
        across_knuckles = self._distance(points[self.INDEX_MCP], points[self.PINKY_MCP])
        wrist_to_middle = self._distance(wrist, points[self.MIDDLE_MCP])
        return max(0.08, (across_knuckles + wrist_to_middle) / 2.0)

    @staticmethod
    def _distance(point_a, point_b) -> float:
        delta_x = point_a.x - point_b.x
        delta_y = point_a.y - point_b.y
        return (delta_x * delta_x + delta_y * delta_y) ** 0.5
