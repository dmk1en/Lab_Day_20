"""LangGraph workflow skeleton."""

import logging
from typing import Literal

from langgraph.graph import StateGraph

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.state import ResearchState

logger = logging.getLogger(__name__)


class MultiAgentWorkflow:
    """Builds and runs the multi-agent graph.

    Keep orchestration here; keep agent internals in `agents/`.
    """

    def __init__(self) -> None:
        self.supervisor = SupervisorAgent()
        self.researcher = ResearcherAgent()
        self.analyst = AnalystAgent()
        self.writer = WriterAgent()
        self.graph = self.build()

    def build(self) -> object:
        """Create a LangGraph graph with nodes and conditional routing."""
        workflow = StateGraph(ResearchState)

        # Add nodes
        workflow.add_node("supervisor", self._supervisor_node)
        workflow.add_node("researcher", self._researcher_node)
        workflow.add_node("analyst", self._analyst_node)
        workflow.add_node("writer", self._writer_node)

        # Set entry point
        workflow.set_entry_point("supervisor")

        # Add conditional edges based on supervisor routing
        workflow.add_conditional_edges(
            "supervisor",
            self._route_to_next,
            {
                "researcher": "researcher",
                "analyst": "analyst",
                "writer": "writer",
                "done": "__end__",
            },
        )

        # Linear edges for worker agents back to supervisor
        workflow.add_edge("researcher", "supervisor")
        workflow.add_edge("analyst", "supervisor")
        workflow.add_edge("writer", "supervisor")

        return workflow.compile()

    def _supervisor_node(self, state: ResearchState) -> ResearchState:
        """Supervisor routing node."""
        return self.supervisor.run(state)

    def _researcher_node(self, state: ResearchState) -> ResearchState:
        """Researcher node."""
        return self.researcher.run(state)

    def _analyst_node(self, state: ResearchState) -> ResearchState:
        """Analyst node."""
        return self.analyst.run(state)

    def _writer_node(self, state: ResearchState) -> ResearchState:
        """Writer node."""
        return self.writer.run(state)

    def _route_to_next(self, state: ResearchState) -> Literal["researcher", "analyst", "writer", "done"]:
        """Determine next node based on routing history."""
        if not state.route_history:
            return "done"
        last_route = state.route_history[-1]
        if last_route in ["researcher", "analyst", "writer", "done"]:
            return last_route
        return "done"

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the graph and return final state."""
        logger.info(f"Starting workflow for query: {state.request.query}")
        result_dict = self.graph.invoke(state.model_dump())
        result = ResearchState(**result_dict)
        logger.info(f"Workflow complete. Route history: {result.route_history}")
        return result
