from __future__ import annotations

from autodub.cost import estimate_cost_usd, format_batch_cost_report, stop_runpod_pod


def test_cost_estimate_scales_with_time():
    assert abs(estimate_cost_usd(3600, 0.39) - 0.39) < 1e-9
    report = format_batch_cost_report(
        {
            "episodes": 1,
            "elapsed_s": 1200,
            "gpu_hourly_usd": 0.39,
            "estimated_cost_usd": 0.13,
            "results": [{"episode": "ep01.mp4", "elapsed_s": 1200, "estimated_cost_usd": 0.13}],
        }
    )
    assert "ep01.mp4" in report
    assert "Estimated GPU cost" in report


def test_auto_stop_requires_runpod_env(monkeypatch):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    result = stop_runpod_pod()
    assert result["ok"] is False
