"""Search client abstraction for ResearcherAgent."""

import logging

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import SourceDocument

logger = logging.getLogger(__name__)


class SearchClient:
    """Provider-agnostic search client skeleton."""

    def __init__(self) -> None:
        settings = get_settings()
        self.tavily_api_key = settings.tavily_api_key

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query."""
        if self.tavily_api_key:
            return self._search_tavily(query, max_results)
        return self._mock_search(query, max_results)

    def _search_tavily(self, query: str, max_results: int) -> list[SourceDocument]:
        """Search using Tavily API."""
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=self.tavily_api_key)
            response = client.search(query=query, max_results=max_results, include_images=False)
            results = []
            for item in response.get("results", []):
                results.append(
                    SourceDocument(
                        title=item.get("title", ""),
                        url=item.get("url", ""),
                        snippet=item.get("content", ""),
                        metadata={"score": item.get("score", 0)},
                    )
                )
            logger.info(f"Tavily search: {len(results)} results for '{query}'")
            return results
        except Exception as exc:
            logger.error(f"Tavily search error: {exc}. Falling back to mock.")
            return self._mock_search(query, max_results)

    def _mock_search(self, query: str, max_results: int) -> list[SourceDocument]:
        """Return mock search results for development/testing."""
        mock_sources = [
            SourceDocument(
                title="Machine Learning Fundamentals Guide",
                url="https://example.com/ml-guide",
                snippet="Overview of machine learning concepts including supervised and unsupervised learning methods.",
                metadata={"relevance": 0.95},
            ),
            SourceDocument(
                title="Deep Learning State of the Art",
                url="https://example.com/deep-learning",
                snippet="Latest advances in deep learning architectures and their applications across industries.",
                metadata={"relevance": 0.88},
            ),
            SourceDocument(
                title="Natural Language Processing Trends",
                url="https://example.com/nlp-trends",
                snippet="Recent developments in NLP including transformer models and large language models.",
                metadata={"relevance": 0.82},
            ),
            SourceDocument(
                title="AI Research Papers Database",
                url="https://example.com/arxiv-ai",
                snippet="Comprehensive collection of recent AI research papers with abstracts and citations.",
                metadata={"relevance": 0.79},
            ),
            SourceDocument(
                title="Technical Interview Preparation",
                url="https://example.com/tech-prep",
                snippet="Resources for preparing for technical interviews focusing on algorithms and system design.",
                metadata={"relevance": 0.71},
            ),
        ]
        logger.info(f"Mock search: {len(mock_sources)} results for '{query}'")
        return mock_sources[:max_results]
