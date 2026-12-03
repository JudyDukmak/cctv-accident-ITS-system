"""Fictional camera registry for REPLAYING the 400 frozen real test clips through the event service.

THIS IS A REPLAY SETUP, NOT A LIVE DEPLOYMENT. The ACCIDENT clips come from many unrelated sources; they have no
real camera or zone identity. Each clip is given a fictional camera (camera_01..camera_20) and zone (zone_A..zone_E)
only so that the event service has realistic routing fields to work with.

Rule (deterministic, uses ONLY the clip path; no metadata column such as region, scene_layout or weather is read):
  h          = SHA-256 of the clip path as UTF-8, with "\\" replaced by "/" (e.g. "real_videos/-i9bRJWMtTo_00.mp4")
  camera     = camera_{(int(h[:16], 16) % 20) + 1:02d}
  zone       = fixed by the camera: camera_01-04 -> zone_A, 05-08 -> zone_B, 09-12 -> zone_C, 13-16 -> zone_D,
               17-20 -> zone_E (each fictional camera sits in exactly one zone, as a real camera would)

Write configs/camera_registry.json (refuses to overwrite):
  .venv-event-service\\Scripts\\python.exe src\\event_service\\camera_registry.py
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEST_SET = REPO / "real_test_set.csv"
OUT = REPO / "configs" / "camera_registry.json"
N_CAMERAS = 20
ZONES = ("zone_A", "zone_B", "zone_C", "zone_D", "zone_E")
CAMERAS_PER_ZONE = N_CAMERAS // len(ZONES)


def normalise(path: str) -> str:
    return str(path).replace("\\", "/")


def camera_for(path: str) -> str:
    h = hashlib.sha256(normalise(path).encode("utf-8")).hexdigest()
    return f"camera_{int(h[:16], 16) % N_CAMERAS + 1:02d}"


def zone_for_camera(camera_id: str) -> str:
    return ZONES[(int(camera_id.split("_")[1]) - 1) // CAMERAS_PER_ZONE]


def assign(path: str) -> tuple[str, str]:
    """(camera_id, zone) of a clip path."""
    cam = camera_for(path)
    return cam, zone_for_camera(cam)


def read_clip_paths(csv_path: Path = TEST_SET) -> list[str]:
    """The path column only, in file order (no other column is read)."""
    import csv
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [normalise(r["path"]) for r in csv.DictReader(f)]


def build_registry(paths: list[str]) -> dict:
    cams = {f"camera_{i:02d}": zone_for_camera(f"camera_{i:02d}") for i in range(1, N_CAMERAS + 1)}
    clips = {p: dict(zip(("camera_id", "zone"), assign(p))) for p in paths}
    return {"note": "REPLAY SETUP, NOT A LIVE DEPLOYMENT: fictional cameras and zones for the 400 frozen real test "
                    "clips; assigned from a SHA-256 of the clip path only (no metadata column).",
            "rule": "camera = camera_{(int(sha256(path)[:16], 16) % 20) + 1:02d}; zone fixed by camera "
                    "(01-04 A, 05-08 B, 09-12 C, 13-16 D, 17-20 E); path with '/' separators",
            "source": str(TEST_SET.relative_to(REPO)) + " (path column only)",
            "n_clips": len(clips), "cameras": cams, "clips": clips}


def main() -> None:
    if OUT.exists():
        print(f"ERROR: {OUT} exists; refusing to overwrite")
        sys.exit(1)
    paths = read_clip_paths()
    if len(paths) != len(set(paths)):
        print("ERROR: duplicated clip paths")
        sys.exit(1)
    reg = build_registry(paths)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"wrote {OUT.relative_to(REPO)}: {reg['n_clips']} clips")
    print("clips per camera:", dict(sorted(Counter(c["camera_id"] for c in reg["clips"].values()).items())))
    print("clips per zone:", dict(sorted(Counter(c["zone"] for c in reg["clips"].values()).items())))


if __name__ == "__main__":
    main()
