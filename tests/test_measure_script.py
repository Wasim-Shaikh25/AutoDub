from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_chunk_reuse import gop_video  # noqa: F401  (fixture)


@pytest.mark.xfail(reason="env: torch<2.6 blocks WavLM .bin checkpoint load (CVE-2025-32434)", strict=False)
def test_measurement_script_runs_end_to_end_on_the_stub_backend(tmp_path, gop_video):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "m"
    proc = subprocess.run(
        [sys.executable, str(root / "scripts" / "measure_chunking.py"), str(gop_video), "--out", str(out),
         "--chunk-seconds", "15", "--skip-no-reuse", "--backend", "stub", "--tts", "stub",
         "--translator", "stub", "--device", "cpu"],
        capture_output=True, text=True, timeout=600, cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")},
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    report = json.loads((out / "measurement.json").read_text(encoding="utf-8"))
    assert set(report["runs"]) == {"single", "chunked"}
    for run in report["runs"].values():
        assert "error" not in run, run.get("traceback")
        assert run["seconds"] > 0 and run["output"]
    assert report["runs"]["single"]["stage_seconds"]
    assert (out / "measurement.txt").is_file()
