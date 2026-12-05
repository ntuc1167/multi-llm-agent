"""multi-llm-agent: a small agent that routes, chains and compares LLMs
through OpenAI-compatible APIs. Standard library only.
"""

__version__ = "0.1.0"

from .providers import ChatResult, OpenAICompatibleProvider, Provider, ProviderError
from .router import RouteDecision, route
from .chain import ChainResult, run_chain
from .compare import format_compare, run_compare

__all__ = [
    "ChatResult",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "RouteDecision",
    "route",
    "ChainResult",
    "run_chain",
    "format_compare",
    "run_compare",
]
