"""LLM oracle served by a local Ollama model (its native /api/generate)."""

from __future__ import annotations

import math
from typing import Optional

import requests

from .llm import LLMOracle


class OllamaOracle(LLMOracle):
    def __init__(self, model: str = "gemma3:4b", *,
                 base_url: str = "http://localhost:11434",   # Ollama's default local address
                 seed: Optional[int] = None,
                 top_logprobs: int = 20,                     # Ollama's native cap is 20
                 timeout: float = 120.0,
                 min_captured: float = 0.2) -> None:
        super().__init__(min_captured)
        self.model = model                                   # pin the exact tag
        self.base_url = base_url
        self.seed = seed
        self.top_logprobs = top_logprobs
        self.timeout = timeout

    def next_token_distribution(self, text: str) -> list[tuple[str, float]]:
        """(token, probability) pairs for the top `top_logprobs` next tokens.

        Only the top candidates are returned, so the probabilities may sum to
        less than 1; LLMOracle checks the mass it relies on (P(A) + P(B))."""
        payload = {
            "model": self.model,
            "prompt": text,
            "stream": False,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "options": {"temperature": 1.0, "seed": self.seed, "num_predict": 1,
                        "top_p": 1.0, "top_k": 0, "min_p": 0, "repeat_penalty": 1.0},
        }
        resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        entries = resp.json().get("logprobs") or []
        if not entries:
            return []
        # The sampled token may not be repeated in top_logprobs, so add it too.
        seen = {c["token"]: c["logprob"] for c in (entries[0].get("top_logprobs") or []) + [entries[0]]}
        return sorted(((tok, math.exp(lp)) for tok, lp in seen.items()), key=lambda kv: -kv[1])
