"""Tracing hooks.

This file intentionally avoids binding to one provider. Students can plug in LangSmith,
Langfuse, OpenTelemetry, or simple JSON traces.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any

from multi_agent_research_lab.core.config import get_settings

logger = logging.getLogger(__name__)


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Span context with optional LangSmith integration."""
    settings = get_settings()
    started = perf_counter()
    span: dict[str, Any] = {"name": name, "attributes": attributes or {}, "duration_seconds": None}

    # Optional LangSmith tracing
    langsmith_run = None
    if settings.langsmith_api_key:
        try:
            from langsmith import Client
            client = Client(api_key=settings.langsmith_api_key)
            langsmith_run = client.create_run(
                name=name,
                run_type="chain",
                inputs=attributes or {},
                project_name=settings.langsmith_project,
            )
        except Exception as exc:
            logger.debug(f"LangSmith trace init failed: {exc}")

    try:
        yield span
    finally:
        duration = perf_counter() - started
        span["duration_seconds"] = duration

        # Log span
        logger.debug(f"Span: {name} ({duration:.2f}s)")

        # Update LangSmith
        if langsmith_run:
            try:
                from langsmith import Client
                client = Client(api_key=settings.langsmith_api_key)
                client.update_run(
                    langsmith_run.id,
                    outputs={"span": span},
                    end_time=perf_counter(),
                )
            except Exception as exc:
                logger.debug(f"LangSmith trace update failed: {exc}")
