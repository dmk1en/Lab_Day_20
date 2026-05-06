"""LLM client abstraction.

Production note: agents should depend on this interface instead of importing an SDK directly.
"""

import logging
from dataclasses import dataclass

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient:
    """Provider-agnostic LLM client skeleton."""

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.openai_api_key:
            raise StudentTodoError("OPENAI_API_KEY not set in .env")
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a model completion with retry and token tracking."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                max_tokens=2000,
            )

            content = response.choices[0].message.content or ""
            input_tokens = response.usage.prompt_tokens if response.usage else None
            output_tokens = response.usage.completion_tokens if response.usage else None

            # Estimate cost (gpt-4o-mini pricing as of May 2024)
            cost = None
            if input_tokens and output_tokens:
                cost = (input_tokens * 0.00015 + output_tokens * 0.0006) / 1000

            logger.debug(f"LLM call: {input_tokens} in, {output_tokens} out, cost: ${cost:.6f}" if cost else "")
            return LLMResponse(content=content, input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost)
        except Exception as exc:
            logger.error(f"LLM error: {exc}")
            raise
