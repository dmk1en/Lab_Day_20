"""Researcher agent skeleton."""

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.search_client import SearchClient

logger = logging.getLogger(__name__)


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(self) -> None:
        self.search = SearchClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Search, filter sources, and create research notes."""
        logger.info(f"Researcher: searching for '{state.request.query}'")

        # Search for sources
        sources = self.search.search(state.request.query, max_results=state.request.max_sources)
        state.sources = sources
        logger.info(f"Found {len(sources)} sources")

        # Build research notes with citations
        if sources:
            notes_lines = [f"## Research on: {state.request.query}\n"]
            notes_lines.append(f"**Sources found:** {len(sources)}\n")
            for i, source in enumerate(sources, 1):
                notes_lines.append(f"\n### Source {i}: {source.title}")
                notes_lines.append(f"- URL: {source.url}")
                notes_lines.append(f"- Snippet: {source.snippet}")
                if source.metadata:
                    notes_lines.append(f"- Relevance: {source.metadata.get('relevance', 'N/A')}")
            state.research_notes = "\n".join(notes_lines)
        else:
            state.research_notes = f"No sources found for query: {state.request.query}"

        logger.info("Researcher: research notes created")
        return state
