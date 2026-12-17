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
    n_fallback = 0
    for i, (clip, line) in enumerate(zip(order, lines), start=1):
        cam, zone = assign(clip)
        raw = B.raw_event(f"evt_{i:06d}", clip, pred.loc[clip], typ.loc[clip], float(conf.loc[clip, "confidence"]),
                          cam, zone)
        built = Event.model_validate(raw).model_dump(mode="json")
        # Week 12 step 2: raw_event adds evidence.type_fallback_reason, which the Week 11 jsonl predates; everything
        # else must be exactly the jsonl line, and the new key must be the csv's reason (None if observed)
        reason = built["evidence"].pop("type_fallback_reason")
        assert built == json.loads(line), clip
        fb = str(typ.loc[clip, "fallback"]) == "True"
        assert reason == (typ.loc[clip, "fallback_reason"] if fb else None), clip
        n_fallback += reason is not None
    assert n_fallback == 155
