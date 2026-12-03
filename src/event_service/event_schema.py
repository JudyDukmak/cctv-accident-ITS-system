"""Event schema of the accident event service (Week 1 model; field names and spellings unchanged).

One Event = one detected collision in one camera clip: when (accident_time_s, optional time_window), where
(location_xy, normalised image coordinates), what (collision_type), how sure (confidence), and the evidence that
produced it. Validation only checks ranges and internal consistency; it never repairs a value.
"""
from typing import Literal, Optional

from pydantic import BaseModel, field_validator, model_validator

CollisionType = Literal["head-on", "rear-end", "t-bone", "sideswipe", "single"]


class Event(BaseModel):
    event_id: str
    type: str
    collision_type: CollisionType
    camera_id: str
    zone: str
    accident_time_s: float
    time_window: Optional[tuple[float, float]] = None
    location_xy: tuple[float, float]
    confidence: float
    source: str
    evidence: dict
    rollover: Optional[bool] = None
    status: Literal["unverified", "confirmed", "dismissed"] = "unverified"

    # The comparisons are written as "not (inside range)" so that NaN also fails.
    @field_validator("location_xy")
    @classmethod
    def _location_in_unit_square(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not all(0.0 <= c <= 1.0 for c in v):
            raise ValueError(f"location_xy must be in [0, 1] x [0, 1], got {v}")
        return v

    @field_validator("confidence")
    @classmethod
    def _confidence_in_unit_interval(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {v}")
        return v

    @field_validator("accident_time_s")
    @classmethod
    def _time_non_negative(cls, v: float) -> float:
        if not v >= 0.0:
            raise ValueError(f"accident_time_s must be >= 0, got {v}")
        return v

    @model_validator(mode="after")
    def _time_inside_window(self) -> "Event":
        if self.time_window is not None:
            start, end = self.time_window
            if not start < end:
                raise ValueError(f"time_window start must be < end, got {self.time_window}")
            if not start <= self.accident_time_s <= end:
                raise ValueError(f"accident_time_s {self.accident_time_s} is outside time_window {self.time_window}")
        return self
