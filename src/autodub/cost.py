"""Batch timing and RunPod GPU cost helpers."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_4090_USD_PER_HOUR = 0.39


def estimate_cost_usd(elapsed_s: float, hourly_usd: float = DEFAULT_4090_USD_PER_HOUR) -> float:
    return max(0.0, float(elapsed_s) / 3600.0 * float(hourly_usd))


def format_batch_cost_report(summary: dict[str, Any]) -> str:
    lines = [
        f"Episodes: {summary.get('episodes')}",
        f"Wall clock: {summary.get('elapsed_s', 0):.1f}s",
        f"Estimated GPU cost: ${summary.get('estimated_cost_usd', 0):.3f} "
        f"(@ ${summary.get('gpu_hourly_usd', DEFAULT_4090_USD_PER_HOUR):.2f}/h)",
    ]
    for item in summary.get("results") or []:
        lines.append(
            f"  {item.get('episode')}: {item.get('elapsed_s', 0):.1f}s  "
            f"${item.get('estimated_cost_usd', 0):.3f}"
        )
    return "\n".join(lines)


def stop_runpod_pod(
    *,
    api_key: str | None = None,
    pod_id: str | None = None,
    terminate: bool = False,
) -> dict[str, Any]:
    """Stop or terminate the current RunPod pod so idle GPU time is not billed."""
    api_key = api_key or os.environ.get("RUNPOD_API_KEY", "")
    pod_id = pod_id or os.environ.get("RUNPOD_POD_ID", "")
    if not api_key or not pod_id:
        return {"ok": False, "reason": "RUNPOD_API_KEY and RUNPOD_POD_ID are required"}
    action = "terminate" if terminate else "stop"
    url = f"https://rest.runpod.io/v1/pods/{pod_id}/{action}"
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(url, headers={"Authorization": f"Bearer {api_key}"})
            if response.status_code >= 400:
                # Fallback to the older GraphQL stop mutation.
                gql = "https://api.runpod.io/graphql"
                mutation = (
                    f'mutation {{ podStop(input: {{ podId: "{pod_id}" }}) {{ id desiredStatus }} }}'
                    if not terminate
                    else f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}'
                )
                response = client.post(
                    gql,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"query": mutation},
                )
            ok = response.status_code < 400
            return {"ok": ok, "status_code": response.status_code, "body": response.text[:500], "action": action}
    except Exception as exc:
        logger.warning("RunPod auto-stop failed: %s", exc)
        return {"ok": False, "reason": str(exc)}
