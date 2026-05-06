"""Writer agent skeleton."""

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)


class WriterAgent(BaseAgent):
    """Produces final answer from research and analysis notes."""

    name = "writer"

    def __init__(self) -> None:
        self.llm = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Synthesize research and analysis into final answer with citations."""
        if not state.research_notes or not state.analysis_notes:
            logger.warning("Writer: incomplete notes for synthesis")
            state.final_answer = "Insufficient data for final answer synthesis."
            return state

        logger.info("Writer: synthesizing final answer")

        # Build source references
        source_refs = ""
        if state.sources:
            source_refs = "\n\n## Sources:\n"
            for i, source in enumerate(state.sources, 1):
                source_refs += f"{i}. [{source.title}]({source.url})\n"

        # Use LLM to synthesize
        synthesis_prompt = f"""
Based on the research and analysis below, write a comprehensive summary answering the original query.
Include citations by reference number [1], [2], etc. pointing to the sources.

Original Query: {state.request.query}

Research Notes:
{state.research_notes}

Analysis:
{state.analysis_notes}

Write a well-structured answer that synthesizes key findings. Target audience: {state.request.audience}
"""

        response = self.llm.complete(
            system_prompt="You are an expert writer synthesizing research and analysis into clear, well-cited responses.",
            user_prompt=synthesis_prompt,
        )

        state.final_answer = response.content + source_refs
        logger.info("Writer: final answer created")
        return state
