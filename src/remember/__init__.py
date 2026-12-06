"""remember - offline, persistent memory for local LLMs and agents."""
from .engine import Memory, SearchResult, SecretDetected, default_db_path
from .llm import LLMClient, LLMError
from .store import MemoryItem

__all__ = ["Memory", "MemoryItem", "SearchResult", "LLMClient", "LLMError", "default_db_path", "SecretDetected"]
__version__ = "0.1.0"
