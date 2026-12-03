import sys
from pathlib import Path

# make src/event_service importable as "event_service" (src layout, no installed package)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
