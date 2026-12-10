from __future__ import annotations

import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence


_WORD_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbeddingBackend(ABC):
    """Abstract dense embedding backend (local GPU model, CPU model, or offline hash)."""

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        raise NotImplementedError

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed(t) for t in texts]


class OfflineHashedEmbeddingBackend(EmbeddingBackend):
    """Zero-dependency deterministic lexical/character n-gram vector embedder for offline tests."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = [t.lower() for t in _WORD_RE.findall(text or "")]
        features: List[str] = list(tokens)
        # Add character trigrams for partial morphological matching (e.g., fracture/fractured)
        for tok in tokens:
            if len(tok) >= 4 and tok.isascii():
                for i in range(len(tok) - 2):
                    features.append(f"#{tok[i:i+3]}#")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class LLMBackend(ABC):
    """Abstract LLM chat interface supporting offline mocks and server-routed OpenAI-compatible clients."""

    @abstractmethod
    def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def complete_text(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> str:
        raise NotImplementedError


class OfflineRuleMockLLM(LLMBackend):
    """Deterministic zero-API mock LLM for offline unit testing and pipeline dry-runs."""

    def __init__(self) -> None:
        self.call_log: List[Dict[str, Any]] = []

    def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> Dict[str, Any]:
        self.call_log.append({"mode": "json", "tag": tag, "prompt_chars": len(system_prompt) + len(user_prompt)})
        if tag == "merge_confirm":
            return {"same_variable": False, "selected_var_id": None, "reason": "offline_mock_default"}
        if tag == "profile_update":
            return {"updated_profile": user_prompt[:500]}
        return {"world_state_updates": [], "derived_memories": [], "retracted_env_ids": []}

    def complete_text(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> str:
        self.call_log.append({"mode": "text", "tag": tag, "prompt_chars": len(system_prompt) + len(user_prompt)})
        return f"[OFFLINE_MOCK_RESPONSE tag={tag}] Context length={len(user_prompt)} chars."


class GuardedOpenAILLM(LLMBackend):
    """OpenAI-compatible client with an explicit local-IP / budget safety guard.

    Per project execution rules: external paid LLM calls must run from the authorized
    remote Agent server after budget confirmation, never accidentally from the local workstation.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        allow_remote_api_calls: bool = False,
        max_calls_cap: int = 200,
    ) -> None:
        if not allow_remote_api_calls:
            raise PermissionError(
                "Remote LLM API calls are disabled by default (allow_remote_api_calls=False). "
                "Verify budget cap and server-side routing before enabling."
            )
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.max_calls_cap = max_calls_cap
        self.call_records: List[Dict[str, Any]] = []
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI  # Lazy import so offline runs need zero SDK dependency

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _check_cap(self) -> None:
        if len(self.call_records) >= self.max_calls_cap:
            raise RuntimeError(f"LLM call cap reached ({self.max_calls_cap}). Aborting to protect budget.")

    def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> Dict[str, Any]:
        self._check_cap()
        client = self._ensure_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        usage = getattr(resp, "usage", None)
        self.call_records.append(
            {
                "tag": tag,
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            }
        )
        return json.loads(content)

    def complete_text(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> str:
        self._check_cap()
        client = self._ensure_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
        )
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        self.call_records.append(
            {
                "tag": tag,
                "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            }
        )
        return content
