"""Run an existing script unchanged (runpy, as __main__) and record its wall time, exit code and the PyTorch peak GPU
memory of this process afterwards. Used by scripts/replay_one_clip.py for the run_cascade.py stages, so the stage
code itself is not modified.

  <venv>\\Scripts\\python.exe scripts\\run_stage_with_gpu_peak.py --peak-json OUT.json -- run_cascade.py --run ...
"""
import json
import runpy
import sys
import time
from pathlib import Path


def main():
    argv = sys.argv[1:]
    if len(argv) < 4 or argv[0] != "--peak-json" or argv[2] != "--":
        sys.exit("usage: run_stage_with_gpu_peak.py --peak-json OUT.json -- SCRIPT [ARGS...]")
    peak_json, script, args = Path(argv[1]), Path(argv[3]).resolve(), argv[4:]
    sys.argv = [str(script), *args]
    sys.path.insert(0, str(script.parent))
    t0, code, msg = time.perf_counter(), 0, None
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        if isinstance(e.code, int) or e.code is None:
            code = e.code or 0
        else:
            code, msg = 1, str(e.code)
            print(msg, file=sys.stderr)
    info = {"script": script.name, "args": args, "exit_code": code, "message": msg,
            "wall_s": time.perf_counter() - t0}
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        info.update(torch_peak_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                    torch_peak_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30)
    peak_json.parent.mkdir(parents=True, exist_ok=True)
    peak_json.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    sys.exit(code)


if __name__ == "__main__":
    main()
