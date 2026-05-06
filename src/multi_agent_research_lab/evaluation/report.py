"""Benchmark report rendering."""

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render benchmark metrics to markdown with comparison analysis."""
    lines = [
        "# Benchmark Report",
        "",
        "## Summary",
        f"- **Total runs:** {len(metrics)}",
        f"- **Best quality:** {_best_metric(metrics, 'quality_score'):.1f}/10" if metrics else "- **Best quality:** N/A",
        f"- **Fastest:** {_best_metric(metrics, 'latency_seconds', reverse=True):.2f}s" if metrics else "- **Fastest:** N/A",
        "",
        "## Metrics Table",
        "",
        "| Run | Latency (s) | Cost (USD) | Quality | Notes |",
        "|---|---:|---:|---:|---|",
    ]

    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.4f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        lines.append(f"| {item.run_name} | {item.latency_seconds:.2f} | {cost} | {quality} | {item.notes} |")

    # Add analysis section if multiple runs
    if len(metrics) > 1:
        lines.extend([
            "",
            "## Analysis",
            "",
            "### Latency Comparison",
        ])
        latencies = [m.latency_seconds for m in metrics]
        fastest = min(latencies)
        slowest = max(latencies)
        lines.append(f"- Slowest run took {slowest / fastest:.1f}x longer than fastest run.")

        # Cost analysis
        costs = [m.estimated_cost_usd for m in metrics if m.estimated_cost_usd]
        if costs:
            lines.extend([
                "",
                "### Cost Comparison",
                f"- Cost range: ${min(costs):.4f} - ${max(costs):.4f}",
            ])

        # Quality analysis
        scores = [m.quality_score for m in metrics if m.quality_score]
        if scores:
            lines.extend([
                "",
                "### Quality Score Comparison",
                f"- Quality range: {min(scores):.1f} - {max(scores):.1f} (out of 10)",
                f"- Average quality: {sum(scores) / len(scores):.1f}",
            ])

    lines.append("")
    return "\n".join(lines)


def _best_metric(metrics: list[BenchmarkMetrics], field: str, reverse: bool = False) -> float:
    """Get best value for a metric field."""
    values = [getattr(m, field) for m in metrics if getattr(m, field) is not None]
    if not values:
        return 0.0
    return max(values) if reverse else min(values)
