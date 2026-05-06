#!/usr/bin/env python3
"""Run benchmark: single-agent baseline vs multi-agent."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging


def baseline_runner(query: str) -> ResearchState:
    """Single-agent baseline: search + synthesize."""
    from multi_agent_research_lab.cli import _baseline_single_agent
    state, _ = _baseline_single_agent(query)
    return state


def multi_agent_runner(query: str) -> ResearchState:
    """Multi-agent workflow."""
    state = ResearchState(request=ResearchQuery(query=query))
    workflow = MultiAgentWorkflow()
    return workflow.run(state)


def main() -> None:
    """Run benchmarks and generate report."""
    settings = get_settings()
    configure_logging(settings.log_level)

    query = "What is GraphRAG and how does it differ from traditional RAG?"
    print(f"Benchmark query: {query}\n")

    # Run benchmarks
    baseline_state, baseline_metrics = run_benchmark("baseline", query, baseline_runner)
    multi_state, multi_metrics = run_benchmark("multi-agent", query, multi_agent_runner)

    # Generate report
    metrics = [baseline_metrics, multi_metrics]
    report = render_markdown_report(metrics)

    # Save report
    report_path = Path(__file__).parent.parent / "reports" / "benchmark_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)

    print(report)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
