"""Shared dual-channel API utilities, crash-safe atomic checkpointing, SQLite embedding cache,
and graceful quota-exhaustion shutdown for Step 5 Plan S1 confirmation experiments.

Design guarantees:
  - Strict dual-channel separation:
      * Base LLM (gpt-5.4-mini) -> direct OpenAI (https://api.openai.com/v1, OPENAI_PRO_API_KEY)
      * Embeddings (sentence-transformers/all-minilm-l6-v2) & Judges
        (google/gemini-3.1-flash-lite, anthropic/claude-sonnet-5) -> OpenRouter (OPENROUTER_API_KEY)
  - Never prints or logs API keys.
  - Distinguishes hard quota exhaustion (insufficient_quota / credit_balance_exhausted / HTTP 402)
    from transient RPM/TPM 429 or 5xx errors (which use exponential backoff + jitter).
  - Supports graceful stop with exit code 42 when quota is exhausted, preserving every completed
    scenario/question checkpoint atomically so resuming after quota refresh wastes 0 calls.
"""
from __future__ import annotations

import json
import os
import random
import re
import sqlite3
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from llm_atms.llm_client import EmbeddingBackend, LLMBackend


EXIT_CODE_QUOTA_PAUSED = 42

# Nominal API pricing ($ per 1M input/output tokens) for live ledger tracking
MODEL_PRICING_PER_M: Dict[str, tuple[float, float]] = {
    "gpt-5.4-mini": (0.75, 4.50),
    "openai/gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "openai/gpt-5.4-nano": (0.20, 1.25),
    "google/gemini-3.1-flash-lite": (0.25, 1.50),
    "anthropic/claude-sonnet-5": (2.00, 10.00),
    "qwen/qwen3-235b-a22b-2507": (0.14, 0.80),
    "deepseek/deepseek-v3.2": (0.26, 0.38),
    "deepseek/deepseek-chat-v3-0324": (0.25, 1.00),
}


class BudgetTracker:
    """Thread-safe hard USD budget guard across concurrent workers."""

    def __init__(self, max_usd: Optional[float] = None) -> None:
        self.max_usd = float(max_usd) if (max_usd is not None and max_usd > 0) else None
        self._lock = threading.Lock()
        self.spent_usd: float = 0.0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0

    def add_usage(self, prompt_tokens: int, completion_tokens: int, model: str) -> float:
        delta = estimate_cost_usd(prompt_tokens, completion_tokens, model)
        with self._lock:
            self.total_prompt_tokens += int(prompt_tokens)
            self.total_completion_tokens += int(completion_tokens)
            self.spent_usd += delta
            return self.spent_usd

    def is_exceeded(self) -> bool:
        if self.max_usd is None:
            return False
        with self._lock:
            return self.spent_usd >= self.max_usd

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "spent_usd": round(self.spent_usd, 4),
                "max_usd": self.max_usd,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
            }

_HARD_QUOTA_PATTERNS = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_hard_limit_reached",
    "exceeded your current quota",
    "hard limit",
    "out of credits",
    "not enough credits",
    "insufficient credits",
    "account is not active",
    "payment required",
)


class QuotaExhaustedError(RuntimeError):
    """Raised immediately upon confirmed hard billing/quota exhaustion (not transient rate limits)."""


def is_quota_exhausted_error(exc: BaseException) -> bool:
    if isinstance(exc, QuotaExhaustedError):
        return True
    status = getattr(exc, "status_code", None)
    if status == 402:
        return True
    code = str(getattr(exc, "code", "") or "").lower()
    if code in {"insufficient_quota", "billing_hard_limit_reached", "credit_balance_exhausted"}:
        return True
    body = getattr(exc, "body", None)
    body_str = json.dumps(body, ensure_ascii=False).lower() if isinstance(body, (dict, list)) else str(body or "").lower()
    msg = f"{exc} {body_str}".lower()
    return any(pat in msg for pat in _HARD_QUOTA_PATTERNS)


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    pin, pout = MODEL_PRICING_PER_M.get(model, (0.75, 4.50))
    return (prompt_tokens / 1_000_000.0) * pin + (completion_tokens / 1_000_000.0) * pout


def atomic_write_json(path: Path, data: Any, *, indent: Optional[int] = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    payload = json.dumps(data, indent=indent, ensure_ascii=False)
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)


def extract_json_block(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.S)
    if m:
        raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(raw[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from response: {raw[:200]}")


class Step5TrackedLLM(LLMBackend):
    """OpenAI-compatible LLM client with retry/backoff, hard-quota detection, and full token ledger."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        quota_event: Optional[threading.Event] = None,
        budget_tracker: Optional[BudgetTracker] = None,
        max_retries: int = 6,
        timeout: float = 180.0,
        channel_name: str = "base",
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.base_url = base_url
        self.quota_event = quota_event
        self.budget_tracker = budget_tracker
        self.max_retries = max_retries
        self.channel_name = channel_name
        # Disable SDK-level internal retries so our quota detector fires immediately
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.call_records: List[Dict[str, Any]] = []
        self.json_parse_errors: int = 0

    def reset_usage(self) -> None:
        self.call_records.clear()
        self.json_parse_errors = 0

    def usage_summary(self) -> Dict[str, Any]:
        return {
            "calls": len(self.call_records),
            "prompt_tokens": sum(r["prompt_tokens"] for r in self.call_records),
            "completion_tokens": sum(r["completion_tokens"] for r in self.call_records),
            "cached_prompt_tokens": sum(r.get("cached_prompt_tokens", 0) for r in self.call_records),
            "total_tokens": sum(r["total_tokens"] for r in self.call_records),
            "elapsed_sec": round(sum(r["elapsed_sec"] for r in self.call_records), 3),
            "errors": sum(1 for r in self.call_records if r.get("error")),
            "json_parse_errors": self.json_parse_errors,
        }

    def _call(self, *, system_prompt: str, user_prompt: str, json_mode: bool, tag: str) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            if self.quota_event is not None and self.quota_event.is_set():
                raise QuotaExhaustedError(f"[{self.channel_name}] Aborted before call ({tag}): quota_event already set.")
            if self.budget_tracker is not None and self.budget_tracker.is_exceeded():
                if self.quota_event is not None:
                    self.quota_event.set()
                snap = self.budget_tracker.snapshot()
                raise QuotaExhaustedError(
                    f"[{self.channel_name}] Hard USD budget cap reached ({snap['spent_usd']} >= {snap['max_usd']})."
                )
            t0 = time.perf_counter()
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = self.client.chat.completions.create(**kwargs)
                elapsed = time.perf_counter() - t0
                content = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                pt_details = getattr(usage, "prompt_tokens_details", None)
                cached_pt = int(getattr(pt_details, "cached_tokens", 0) or 0) if pt_details is not None else 0
                if self.budget_tracker is not None:
                    self.budget_tracker.add_usage(pt, ct, self.model)
                self.call_records.append(
                    {
                        "tag": tag,
                        "model": self.model,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "cached_prompt_tokens": cached_pt,
                        "total_tokens": pt + ct,
                        "elapsed_sec": round(elapsed, 3),
                    }
                )
                return content
            except Exception as e:
                if is_quota_exhausted_error(e):
                    if self.quota_event is not None:
                        self.quota_event.set()
                    raise QuotaExhaustedError(f"[{self.channel_name}] Hard quota exhausted on {tag}: {e}") from e
                last_err = e
                if json_mode and "response_format" in str(e).lower():
                    json_mode = False
                if attempt < self.max_retries:
                    backoff = min(30.0, (1.8 ** attempt) + random.uniform(0.2, 1.2))
                    time.sleep(backoff)
        self.call_records.append(
            {
                "tag": tag,
                "model": self.model,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_prompt_tokens": 0,
                "total_tokens": 0,
                "elapsed_sec": 0.0,
                "error": str(last_err),
            }
        )
        raise RuntimeError(f"[{self.channel_name}] LLM call failed after {self.max_retries} attempts ({tag}): {last_err}")

    def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> Dict[str, Any]:
        text = self._call(system_prompt=system_prompt, user_prompt=user_prompt, json_mode=True, tag=tag)
        try:
            return extract_json_block(text)
        except Exception:
            self.json_parse_errors += 1
            return {
                "world_state_updates": [],
                "derived_memories": [],
                "retracted_env_ids": [],
                "_raw_parse_error": text[:300],
            }

    def complete_text(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> str:
        return self._call(system_prompt=system_prompt, user_prompt=user_prompt, json_mode=False, tag=tag)


class CachedOpenRouterEmbedder(EmbeddingBackend):
    """Thread-safe remote OpenAI-compatible embedding backend with persistent SQLite cache."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str,
        cache_db_path: Optional[Path] = None,
        quota_event: Optional[threading.Event] = None,
        max_retries: int = 5,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.quota_event = quota_event
        self.max_retries = max_retries
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0, max_retries=0)
        self._lock = threading.Lock()
        self._mem_cache: Dict[str, List[float]] = {}
        self._conn: Optional[sqlite3.Connection] = None
        if cache_db_path is not None:
            cache_db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(cache_db_path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS emb_cache (model TEXT NOT NULL, text_key TEXT NOT NULL, vec BLOB NOT NULL, PRIMARY KEY (model, text_key))"
            )
            self._conn.commit()

    @staticmethod
    def _pack(vec: Sequence[float]) -> bytes:
        return struct.pack(f"<{len(vec)}f", *vec)

    @staticmethod
    def _unpack(blob: bytes) -> List[float]:
        n = len(blob) // 4
        return list(struct.unpack(f"<{n}f", blob))

    def _lookup_many(self, keys: Sequence[str]) -> Dict[str, List[float]]:
        found: Dict[str, List[float]] = {}
        missing_mem: List[str] = []
        with self._lock:
            for k in keys:
                if k in self._mem_cache:
                    found[k] = self._mem_cache[k]
                else:
                    missing_mem.append(k)
            if missing_mem and self._conn is not None:
                for i in range(0, len(missing_mem), 200):
                    chunk = missing_mem[i : i + 200]
                    placeholders = ",".join("?" for _ in chunk)
                    cur = self._conn.execute(
                        f"SELECT text_key, vec FROM emb_cache WHERE model = ? AND text_key IN ({placeholders})",
                        [self.model, *chunk],
                    )
                    for tk, blob in cur.fetchall():
                        vec = self._unpack(blob)
                        self._mem_cache[tk] = vec
                        found[tk] = vec
        return found

    def _store_many(self, mapping: Dict[str, List[float]]) -> None:
        if not mapping:
            return
        with self._lock:
            self._mem_cache.update(mapping)
            if self._conn is not None:
                rows = [(self.model, k, self._pack(v)) for k, v in mapping.items()]
                self._conn.executemany(
                    "INSERT OR REPLACE INTO emb_cache (model, text_key, vec) VALUES (?, ?, ?)",
                    rows,
                )
                self._conn.commit()

    def _remote_embed_chunk(self, chunk: List[str]) -> Dict[str, List[float]]:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            if self.quota_event is not None and self.quota_event.is_set():
                raise QuotaExhaustedError("[embedder] Aborted: aux quota_event already set.")
            try:
                resp = self.client.embeddings.create(model=self.model, input=chunk)
                ordered = sorted(resp.data, key=lambda d: d.index)
                return {k: list(item.embedding) for k, item in zip(chunk, ordered)}
            except Exception as e:
                if is_quota_exhausted_error(e):
                    if self.quota_event is not None:
                        self.quota_event.set()
                    raise QuotaExhaustedError(f"[embedder] Quota exhausted: {e}") from e
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (1.6 ** attempt) + random.uniform(0.1, 0.8)))
        raise RuntimeError(f"[embedder] Embedding call failed after {self.max_retries} attempts: {last_err}")

    def embed(self, text: str) -> List[float]:
        key = (text or "").strip()[:1000]
        if not key:
            return [0.0] * 8
        found = self._lookup_many([key])
        if key in found:
            return found[key]
        res = self._remote_embed_chunk([key])
        self._store_many(res)
        return res[key]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        keys = [(t or "").strip()[:1000] for t in texts]
        unique_nonempty = list(dict.fromkeys(k for k in keys if k))
        found = self._lookup_many(unique_nonempty)
        missing = [k for k in unique_nonempty if k not in found]
        if missing:
            batch_size = 64
            for i in range(0, len(missing), batch_size):
                chunk = missing[i : i + batch_size]
                try:
                    fetched = self._remote_embed_chunk(chunk)
                    self._store_many(fetched)
                    found.update(fetched)
                except QuotaExhaustedError:
                    raise
                except Exception:
                    for k in chunk:
                        vec = self.embed(k)
                        found[k] = vec
        return [found.get(k, [0.0] * 8) if k else [0.0] * 8 for k in keys]


def make_quota_guarded_openai_cls(quota_event: threading.Event):
    """Create a drop-in OpenAI client subclass for official CUP-Mem that stops immediately
    on hard quota exhaustion without modifying STALE_official/ source files."""
    from openai import OpenAI

    class _QuotaGuardedCompletions:
        def __init__(self, inner_completions: Any) -> None:
            self._inner = inner_completions

        def create(self, *args: Any, **kwargs: Any) -> Any:
            last_err: Optional[Exception] = None
            for attempt in range(1, 5):
                if quota_event.is_set():
                    raise QuotaExhaustedError("[cup_mem] Aborted before API call: quota_event already set.")
                try:
                    return self._inner.create(*args, **kwargs)
                except Exception as e:
                    if is_quota_exhausted_error(e):
                        quota_event.set()
                        raise QuotaExhaustedError(f"[cup_mem] Hard quota exhausted: {e}") from e
                    last_err = e
                    status = getattr(e, "status_code", None)
                    if status in {429, 500, 502, 503, 504} and attempt < 4:
                        time.sleep(min(25.0, (2.0 ** attempt) + random.uniform(0.2, 1.0)))
                        continue
                    raise
            assert last_err is not None
            raise last_err

    class _QuotaGuardedChat:
        def __init__(self, inner_chat: Any) -> None:
            self.completions = _QuotaGuardedCompletions(inner_chat.completions)

    class QuotaGuardedOpenAI:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("timeout", 180.0)
            kwargs["max_retries"] = 0
            self._inner = OpenAI(*args, **kwargs)
            self.chat = _QuotaGuardedChat(self._inner.chat)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    return QuotaGuardedOpenAI
