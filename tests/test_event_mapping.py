"""The shared event mapping (build_events_from_real_run.raw_event) rebuilds events_real_run.jsonl exactly from the
saved real-run outputs (read-only; no model, no database)."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from event_service.camera_registry import assign
from event_service.event_schema import Event

REPO = Path(__file__).resolve().parents[1]
JSONL = REPO / "results" / "event_service" / "events_real_run.jsonl"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_events_from_real_run",
                                                  REPO / "scripts" / "build_events_from_real_run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.skipif(not JSONL.is_file(), reason="events_real_run.jsonl not built")
def test_raw_event_rebuilds_the_400_stored_events_exactly():
    B = load_builder()
    order = [B.norm(p) for p in pd.read_csv(B.TEST_SET, usecols=["path"])["path"]]
    pred = B.by_path(pd.read_csv(B.PRED), "clip", "predictions")
    typ = B.by_path(pd.read_csv(B.TYPE_FILE), "clip", "type_motion_v1")
    conf = B.by_path(pd.read_csv(B.CONF, usecols=["rgb_path", "confidence"]), "rgb_path", "clip_predictions")
    lines = JSONL.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(order) == 400
    for i, (clip, line) in enumerate(zip(order, lines), start=1):
        cam, zone = assign(clip)
        raw = B.raw_event(f"evt_{i:06d}", clip, pred.loc[clip], typ.loc[clip], float(conf.loc[clip, "confidence"]),
                          cam, zone)
        assert Event.model_validate(raw).model_dump(mode="json") == json.loads(line), clip
