"""Oracles.  Backends (e.g. `trust_wrapper.oracles.ollama.OllamaOracle`) are
imported from their own module, so one backend's dependencies are never
needed to use another."""

from .base import Better, Oracle, beats, beats_under, prompt_for
from .llm import LLMOracle

__all__ = ["Better", "Oracle", "LLMOracle", "beats", "beats_under", "prompt_for"]
