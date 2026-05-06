"""Analyst agent skeleton."""

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)


class AnalystAgent(BaseAgent):
    """Turns research notes into structured insights."""

    name = "analyst"

    def __init__(self) -> None:
        self.llm = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Extract key claims and analyze research notes."""
        if not state.research_notes:
            logger.warning("Analyst: no research notes to analyze")
            state.analysis_notes = "No research notes available for analysis."
            return state

        logger.info("Analyst: analyzing research notes")

        # Use LLM to analyze and extract key insights
        analysis_prompt = f"""
Analyze the following research notes and provide:
1. Key claims or findings (bullet points)
2. Quality assessment of evidence
3. Gaps or limitations identified
4. Recommendations for further research

Research Notes:
{state.research_notes}

Format as a structured analysis with clear sections.
"""
        response = self.llm.complete(
            system_prompt="You are an expert research analyst. Extract key insights, assess evidence quality, and identify gaps.",
            user_prompt=analysis_prompt,
        )
        state.analysis_notes = response.content

        logger.info("Analyst: analysis complete")
        return state
