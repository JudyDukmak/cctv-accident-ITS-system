"""Tests of event_service.event_schema.Event (run: .venv-event-service\\Scripts\\python.exe -m pytest tests -v)."""
import math

import pytest
from pydantic import ValidationError

from event_service.camera_registry import assign, zone_for_camera
from event_service.event_schema import Event


def valid_event(**overrides) -> dict:
    """A valid raw event; any field can be overridden."""
    ev = {
        "event_id": "evt_000001",
        "type": "incident.collision",
        "collision_type": "rear-end",
        "camera_id": "camera_07",
        "zone": "zone_B",
        "accident_time_s": 11.68,
        "time_window": (9.79, 13.56),
        "location_xy": (0.319, 0.519),
        "confidence": 0.42,
        "source": "cascade.vlm",
        "evidence": {"clip_id": "real_videos/example_00.mp4", "frames": [39, 54]},
    }
    ev.update(overrides)
    return ev


def test_valid_event_passes():
    e = Event.model_validate(valid_event())
    assert e.collision_type == "rear-end"
    assert e.location_xy == (0.319, 0.519)
    assert e.rollover is None


def test_status_defaults_to_unverified():
    assert Event.model_validate(valid_event()).status == "unverified"


def test_rear_end_with_underscore_fails_and_hyphen_passes():
    with pytest.raises(ValidationError):
        Event.model_validate(valid_event(collision_type="rear_end"))
    assert Event.model_validate(valid_event(collision_type="rear-end")).collision_type == "rear-end"


@pytest.mark.parametrize("ct", ["head-on", "rear-end", "t-bone", "sideswipe", "single"])
def test_all_five_collision_types_pass(ct):
    assert Event.model_validate(valid_event(collision_type=ct)).collision_type == ct


@pytest.mark.parametrize("xy", [(1.2, 0.5), (0.5, 1.2), (-0.01, 0.5), (math.nan, 0.5)])
def test_location_outside_unit_square_fails(xy):
    with pytest.raises(ValidationError, match="location_xy"):
        Event.model_validate(valid_event(location_xy=xy))


def test_location_on_the_border_passes():
    assert Event.model_validate(valid_event(location_xy=(0.0, 1.0))).location_xy == (0.0, 1.0)


@pytest.mark.parametrize("c", [-0.1, 1.01, math.nan])
def test_confidence_outside_unit_interval_fails(c):
    with pytest.raises(ValidationError, match="confidence"):
        Event.model_validate(valid_event(confidence=c))


def test_negative_accident_time_fails():
    with pytest.raises(ValidationError, match="accident_time_s"):
        Event.model_validate(valid_event(accident_time_s=-0.5, time_window=None))


@pytest.mark.parametrize("win", [(5.0, 5.0), (6.0, 5.0)])
def test_time_window_start_not_before_end_fails(win):
    with pytest.raises(ValidationError, match="start must be < end"):
        Event.model_validate(valid_event(accident_time_s=5.0, time_window=win))


def test_accident_time_outside_time_window_fails():
    with pytest.raises(ValidationError, match="outside time_window"):
        Event.model_validate(valid_event(accident_time_s=14.0, time_window=(9.79, 13.56)))


def test_time_window_is_optional():
    e = Event.model_validate(valid_event(time_window=None))
    assert e.time_window is None


def test_bad_status_fails_and_allowed_status_passes():
    with pytest.raises(ValidationError):
        Event.model_validate(valid_event(status="pending"))
    assert Event.model_validate(valid_event(status="confirmed")).status == "confirmed"


def test_camera_registry_is_deterministic_and_zone_follows_camera():
    a = assign("real_videos/-i9bRJWMtTo_00.mp4")
    assert a == assign("real_videos\\-i9bRJWMtTo_00.mp4")  # separator does not matter
    cam, zone = a
    assert cam.startswith("camera_") and 1 <= int(cam.split("_")[1]) <= 20
    assert zone == zone_for_camera(cam)
    assert [zone_for_camera(f"camera_{i:02d}") for i in (1, 4, 5, 20)] == ["zone_A", "zone_A", "zone_B", "zone_E"]
