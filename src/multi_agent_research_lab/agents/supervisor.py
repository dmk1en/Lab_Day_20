"""Supervisor / router skeleton."""

import logging

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def __init__(self) -> None:
        self.llm = LLMClient()
        self.settings = get_settings()

    def run(self, state: ResearchState) -> ResearchState:
        """Route to next worker or end workflow."""
        # Max iterations check
        if state.iteration >= self.settings.max_iterations:
            logger.info(f"Max iterations reached ({state.iteration}/{self.settings.max_iterations})")
            state.record_route("done")
            return state

        # If we have research but no analysis, route to analyst
        if state.research_notes and not state.analysis_notes:
            logger.info("Research complete, routing to analyst")
            state.record_route("analyst")
            return state

        # If we have analysis but no final answer, route to writer
        if state.analysis_notes and not state.final_answer:
            logger.info("Analysis complete, routing to writer")
            state.record_route("writer")
            return state

        # If we have no research notes yet, route to researcher
        if not state.research_notes:
            logger.info("No research yet, routing to researcher")
            state.record_route("researcher")
            return state

        # If we have everything, stop
        if state.final_answer:
            logger.info("Final answer complete, ending workflow")
            state.record_route("done")
            return state

        # Fallback: use LLM to decide next step
        prompt = f"""
Given the research progress, what should we do next?

Query: {state.request.query}
Research Notes: {state.research_notes or 'None'}
Analysis Notes: {state.analysis_notes or 'None'}
Final Answer: {state.final_answer or 'None'}

Choose one: researcher, analyst, writer, or done.
Return only the word.
"""
        response = self.llm.complete("You are a research supervisor routing requests.", prompt)
        route = response.content.strip().lower()

        # Validate route
        if route not in ["researcher", "analyst", "writer", "done"]:
            route = "done"

        logger.info(f"Supervisor routing to: {route}")
        state.record_route(route)
        return state
