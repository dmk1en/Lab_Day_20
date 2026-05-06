"""Command-line entrypoint for the lab starter."""

import logging
import time
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import _score_quality
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient

logger = logging.getLogger(__name__)
app = typer.Typer(help="Multi-Agent Research Lab starter CLI")
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


def _baseline_single_agent(query: str) -> tuple[ResearchState, float]:
    """Single-agent: search + analyze + synthesize in one pass."""
    started = time.perf_counter()
    request = ResearchQuery(query=query)
    state = ResearchState(request=request)

    # Search
    search_client = SearchClient()
    sources = search_client.search(query, max_results=request.max_sources)
    state.sources = sources

    # Synthesize in one step
    llm = LLMClient()
    synthesis_prompt = f"""
Research query: {query}

Available sources:
{chr(10).join(f"- {s.title}: {s.snippet}" for s in sources)}

Write a comprehensive answer based on these sources. Include citations [1], [2], etc.
Target audience: {request.audience}
"""

    response = llm.complete(
        system_prompt="You are a research expert. Synthesize information into clear answers with citations.",
        user_prompt=synthesis_prompt,
    )

    # Build final answer with sources
    source_refs = "\n\n## Sources:\n" + "\n".join(
        f"{i}. [{s.title}]({s.url})" for i, s in enumerate(sources, 1)
    )
    state.final_answer = response.content + source_refs
    state.iteration = 1
    state.record_route("done")

    latency = time.perf_counter() - started
    return state, latency


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run single-agent baseline: search → synthesize → answer."""

    _init()
    state, latency = _baseline_single_agent(query)
    quality = _score_quality(state)

    console.print(Panel.fit(state.final_answer, title="Single-Agent Baseline"))
    console.print(
        f"\n[dim]Latency: {latency:.2f}s | Quality: {quality:.1f}/10 | Sources: {len(state.sources)}[/dim]"
    )


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the multi-agent workflow skeleton."""

    _init()
    state = ResearchState(request=ResearchQuery(query=query))
    workflow = MultiAgentWorkflow()
    try:
        result = workflow.run(state)
    except StudentTodoError as exc:
        console.print(Panel.fit(str(exc), title="Expected TODO", style="yellow"))
        raise typer.Exit(code=2) from exc
    console.print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
