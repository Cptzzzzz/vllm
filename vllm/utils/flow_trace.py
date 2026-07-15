# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in execution-flow logging for source-level runtime tracing."""

import os
from typing import Any

from vllm.logger import init_logger

logger = init_logger("vllm.flow_trace")

# Problem: vLLM crosses API, engine, scheduler, worker, and output-process
# boundaries, so ordinary component logs do not show one ordered request path.
# Core idea: emit a shared, grep-friendly Step marker at each ownership handoff.
# Method: keep tracing opt-in and metadata-only so normal serving behavior and
# user prompt contents are unchanged.
_FLOW_TRACE_ENABLED = os.getenv("VLLM_FLOW_TRACE", "0").lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def flow_trace_enabled() -> bool:
    """Return whether source-level flow tracing is enabled."""
    return _FLOW_TRACE_ENABLED


def flow_trace(step: int, message: str, *args: Any) -> None:
    """Log one execution-flow step when ``VLLM_FLOW_TRACE`` is enabled."""
    if _FLOW_TRACE_ENABLED:
        detail = message % args if args else message
        logger.info("Step %d: %s", step, detail)
