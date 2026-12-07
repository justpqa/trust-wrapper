"""Minimal Ollama oracle: the next-token distribution of a local model.

Trimmed from the course's oracle.py to the one call the experiments need.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import requests


@dataclass
class Config:
    base_url: str = "http://localhost:11434"        # Ollama's default local address
    model: str = "gemma3:4b"                         # pin the exact tag; change deliberately
    seed: Optional[int] = None
    top_logprobs: int = 20                           # Ollama's native cap is 20
    timeout: float = 120.0


class Oracle:
    """Reads the next-token distribution from Ollama's native /api/generate."""

    def __init__(self, config: Config):
        self.config = config

    def next_token_distribution(self, prompt: str) -> List[Tuple[str, float]]:
        """(token, probability) pairs for the top `top_logprobs` next tokens.

        Only the top candidates are returned, so the probabilities may sum to
        less than 1; check the mass you rely on (the judge checks P(A) + P(B))."""
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
            "logprobs": True,
            "top_logprobs": self.config.top_logprobs,
            "options": {"temperature": 1.0, "seed": self.config.seed, "num_predict": 1,
                        "top_p": 1.0, "top_k": 0, "min_p": 0, "repeat_penalty": 1.0},
        }
        resp = requests.post(f"{self.config.base_url}/api/generate", json=payload,
                             timeout=self.config.timeout)
        resp.raise_for_status()
        entries = resp.json().get("logprobs") or []
        if not entries:
            return []
        # The sampled token may not be repeated in top_logprobs, so add it too.
        seen = {c["token"]: c["logprob"] for c in (entries[0].get("top_logprobs") or []) + [entries[0]]}
        return sorted(((tok, math.exp(lp)) for tok, lp in seen.items()), key=lambda kv: -kv[1])
