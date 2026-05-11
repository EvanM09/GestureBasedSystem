from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

@dataclass
class GesturePrediction:
    name: str
    action: str
    confidence: float


@dataclass
class CommandEvent:
    action_id: Optional[str]
    label: str
    progress: float
    executed: bool
    cooldown_remaining: float = 0.0
    blocked_reason: Optional[str] = None


@dataclass
class PointerState:
    enabled: bool
    active: bool
    label: str
    screen_position: Optional[tuple[int, int]] = None
    source_position: Optional[tuple[int, int]] = None


@dataclass
class ScrollState:
    enabled: bool
    active: bool
    label: str
    direction: Optional[str] = None
    intensity: float = 0.0
    source_position: Optional[tuple[int, int]] = None
    anchor_position: Optional[tuple[int, int]] = None


@dataclass
class OverlayButton:
    label: str
    top_left: tuple[int, int]
    bottom_right: tuple[int, int]

    def contains(self, x: int, y: int) -> bool:
        return (
            self.top_left[0] <= x <= self.bottom_right[0]
            and self.top_left[1] <= y <= self.bottom_right[1]
        )
