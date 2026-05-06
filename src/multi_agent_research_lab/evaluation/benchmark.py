"""Benchmark skeleton for single-agent vs multi-agent."""

import logging
from time import perf_counter
from typing import Callable

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.core.state import ResearchState

logger = logging.getLogger(__name__)

Runner = Callable[[str], ResearchState]


def run_benchmark(run_name: str, query: str, runner: Runner) -> tuple[ResearchState, BenchmarkMetrics]:
    """Measure latency, cost, and quality metrics."""
    logger.info(f"Benchmark: {run_name}")
    started = perf_counter()
    state = runner(query)
    latency = perf_counter() - started

    # Calculate estimated cost (sum LLM call costs from agent_results)
    total_cost = 0.0
    if state.agent_results:
        for result in state.agent_results:
            if "cost" in result.metadata:
                total_cost += float(result.metadata.get("cost", 0))

    # Quality scoring (0-10)
    quality_score = _score_quality(state)

    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=latency,
        estimated_cost_usd=total_cost if total_cost > 0 else None,
        quality_score=quality_score,
        notes=f"Iterations: {state.iteration}, Routes: {len(state.route_history)}, Sources: {len(state.sources)}",
    )
    logger.info(f"Metrics: {metrics}")
    return state, metrics


def _score_quality(state: ResearchState) -> float:
    """Score response quality (0-10)."""
    score = 0.0

    # Has final answer
    if state.final_answer:
        score += 3.0

    # Has sources
    if state.sources:
        score += min(2.0, len(state.sources) / 3.0)

    # Has analysis
    if state.analysis_notes:
        score += 2.0

    # Has research notes
    if state.research_notes:
        score += 1.5

    # Final answer length (longer = more comprehensive)
    if state.final_answer:
        answer_len = len(state.final_answer)
        if answer_len > 1000:
            score += 1.5
        elif answer_len > 500:
            score += 1.0

    return min(10.0, score)
