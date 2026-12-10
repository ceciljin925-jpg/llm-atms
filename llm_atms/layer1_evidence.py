from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .llm_client import EmbeddingBackend, cosine_similarity
from .models import RawEvidenceTurn


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")
_DATE_RE = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})")
_EN_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "you", "your", "he", "she", "it", "they", "them",
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "should", "could", "can", "may", "might",
    "this", "that", "these", "those", "just", "so", "very", "too", "also", "not", "no", "yes",
    "what", "which", "who", "when", "where", "why", "how", "about", "into", "out", "up", "down",
}


def normalize_iso_date(ts: str) -> str:
    """Normalize heterogeneous timestamps (e.g. '2023/05/20 (Sat) 02:21', '2025-05-10 14:30')
    into sortable 'YYYY-MM-DD' form. Returns '' if no date is found."""
    if not ts:
        return ""
    m = _DATE_RE.search(ts)
    if not m:
        return ts.strip()[:10]
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return f"{y:04d}-{mo:02d}-{d:02d}"


def normalize_sortable_timestamp(ts: str) -> str:
    """Return a lexicographically sortable timestamp preserving time-of-day if available."""
    if not ts:
        return ""
    iso = normalize_iso_date(ts)
    tm = re.search(r"(\d{1,2}:\d{2}(?::\d{2})?)", ts)
    if iso and tm:
        parts = tm.group(1).split(":")
        hh = int(parts[0])
        mm = int(parts[1])
        return f"{iso} {hh:02d}:{mm:02d}"
    return iso or ts.strip()


def _tokenize(text: str) -> List[str]:
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text or "")
        if tok.lower() not in _EN_STOPWORDS and (len(tok) > 1 or not tok.isascii())
    ]


class AppendOnlyEvidenceStore:
    """Layer 1: Immutable append-only raw dialogue evidence store.

    Design invariants:
    1. Raw turns are NEVER overwritten or deleted when downstream memories become stale.
    2. Every state assertion and derived memory keeps explicit `source_evidence_ids`
       pointing back into this store for auditability and historical-recall queries.
    3. Full-role (`user` + `assistant`) exchange indexing with BM25 + dense RRF allows
       Channel 1 to recover exact verbatim user facts and assistant recommendations
       under strict budget while Layer 3 annotates any superseded items.
    """

    def __init__(self) -> None:
        self._turns: List[RawEvidenceTurn] = []
        self._by_id: Dict[str, RawEvidenceTurn] = {}
        # Lazily built exchange-pair index for full-role hybrid search
        self._exchange_units: Optional[List[Dict[str, Any]]] = None
        self._exchange_tokens: Optional[List[List[str]]] = None
        self._exchange_df: Optional[Dict[str, int]] = None
        self._exchange_avgdl: float = 1.0
        self._exchange_embeddings: Dict[str, List[float]] = {}

    def _invalidate_search_cache(self) -> None:
        self._exchange_units = None
        self._exchange_tokens = None
        self._exchange_df = None
        self._exchange_avgdl = 1.0

    def append_session(
        self,
        *,
        session: Sequence[Dict[str, str]],
        session_id: str,
        session_index: int,
        timestamp: str,
    ) -> List[RawEvidenceTurn]:
        appended: List[RawEvidenceTurn] = []
        for turn_index, msg in enumerate(session):
            evidence_id = f"{session_id}_t{turn_index:03d}"
            if evidence_id in self._by_id:
                raise ValueError(f"Duplicate evidence_id (append-only violation): {evidence_id}")
            turn = RawEvidenceTurn(
                evidence_id=evidence_id,
                session_id=session_id,
                session_index=session_index,
                turn_index=turn_index,
                timestamp=timestamp,
                role=str(msg.get("role", "user")),
                content=str(msg.get("content", "")),
            )
            self._turns.append(turn)
            self._by_id[evidence_id] = turn
            appended.append(turn)
        if appended:
            self._invalidate_search_cache()
        return appended

    def get(self, evidence_id: str) -> Optional[RawEvidenceTurn]:
        return self._by_id.get(evidence_id)

    def get_many(self, evidence_ids: Sequence[str]) -> List[RawEvidenceTurn]:
        return [self._by_id[eid] for eid in evidence_ids if eid in self._by_id]

    def all_turns(self) -> List[RawEvidenceTurn]:
        return list(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    def _ensure_exchange_index(self) -> List[Dict[str, Any]]:
        if self._exchange_units is not None:
            return self._exchange_units

        units: List[Dict[str, Any]] = []
        n = len(self._turns)
        i = 0
        ex_idx = 0
        while i < n:
            t = self._turns[i]
            if (
                t.role == "user"
                and i + 1 < n
                and self._turns[i + 1].session_id == t.session_id
                and self._turns[i + 1].role == "assistant"
            ):
                asst = self._turns[i + 1]
                u_txt = t.content.strip()
                a_txt = asst.content.strip()
                combined = f"User: {u_txt}\nAssistant: {a_txt}"
                units.append(
                    {
                        "unit_id": f"{t.session_id}_ex{ex_idx:03d}",
                        "session_id": t.session_id,
                        "session_index": t.session_index,
                        "timestamp": t.timestamp,
                        "iso_date": normalize_iso_date(t.timestamp),
                        "evidence_ids": [t.evidence_id, asst.evidence_id],
                        "user_text": u_txt,
                        "assistant_text": a_txt,
                        "text": combined,
                    }
                )
                i += 2
                ex_idx += 1
            else:
                txt = t.content.strip()
                role_lbl = "User" if t.role == "user" else "Assistant"
                units.append(
                    {
                        "unit_id": f"{t.session_id}_ex{ex_idx:03d}",
                        "session_id": t.session_id,
                        "session_index": t.session_index,
                        "timestamp": t.timestamp,
                        "iso_date": normalize_iso_date(t.timestamp),
                        "evidence_ids": [t.evidence_id],
                        "user_text": txt if t.role == "user" else "",
                        "assistant_text": txt if t.role != "user" else "",
                        "text": f"{role_lbl}: {txt}",
                    }
                )
                i += 1
                ex_idx += 1

        tok_lists: List[List[str]] = []
        df: Dict[str, int] = {}
        total_len = 0
        for u in units:
            toks = _tokenize(u["text"])
            tok_lists.append(toks)
            total_len += len(toks)
            for w in set(toks):
                df[w] = df.get(w, 0) + 1

        self._exchange_units = units
        self._exchange_tokens = tok_lists
        self._exchange_df = df
        self._exchange_avgdl = (total_len / len(units)) if units else 1.0
        return units

    def search_lexical(
        self,
        query: str,
        *,
        top_k: int = 5,
        roles: Optional[Sequence[str]] = ("user",),
    ) -> List[Tuple[float, RawEvidenceTurn]]:
        """Lightweight lexical overlap search over immutable turns (zero external dependency)."""
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []
        role_set = set(roles) if roles is not None else None
        scored: List[Tuple[float, RawEvidenceTurn]] = []
        for turn in self._turns:
            if role_set is not None and turn.role not in role_set:
                continue
            t_tokens = set(_tokenize(turn.content))
            if not t_tokens:
                continue
            overlap = len(q_tokens & t_tokens)
            if overlap <= 0:
                continue
            score = overlap / ((len(q_tokens) ** 0.5) * (len(t_tokens) ** 0.5))
            scored.append((score, turn))
        scored.sort(key=lambda item: (-item[0], -item[1].session_index, -item[1].turn_index))
        return scored[:top_k]

    def search_hybrid_exchanges(
        self,
        query: str,
        *,
        embedder: Optional[EmbeddingBackend] = None,
        top_k: int = 6,
        min_dense_sim: float = 0.28,
        rrf_k: int = 60,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        """Full-role (`user` + `assistant`) BM25 + Dense Reciprocal Rank Fusion over Layer 1 exchanges.

        Applies a strict relevance gate (`bm25 > 0` OR `dense_sim >= min_dense_sim`) so zero-overlap
        unrelated turns are NOT blindly injected on abstention or implicit-policy queries.
        """
        units = self._ensure_exchange_index()
        if not units:
            return []

        tok_lists = self._exchange_tokens or []
        df = self._exchange_df or {}
        avgdl = max(1.0, self._exchange_avgdl)
        n_docs = len(units)
        q_toks = _tokenize(query)

        # 1) BM25 scoring over exchange units
        k1 = 1.5
        b = 0.75
        bm25_scores: List[Tuple[int, float]] = []
        if q_toks:
            q_counts = Counter(q_toks)
            for idx, d_toks in enumerate(tok_lists):
                if not d_toks:
                    continue
                d_counts = Counter(d_toks)
                dl = len(d_toks)
                s = 0.0
                for term in q_counts:
                    tf = d_counts.get(term, 0)
                    if tf <= 0:
                        continue
                    term_df = df.get(term, 0)
                    idf = math.log(1.0 + (n_docs - term_df + 0.5) / (term_df + 0.5))
                    s += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl)))
                if s > 0.0:
                    bm25_scores.append((idx, s))
        bm25_scores.sort(key=lambda x: (-x[1], -units[x[0]]["session_index"]))
        bm25_rank: Dict[int, int] = {idx: r for r, (idx, _) in enumerate(bm25_scores, start=1)}
        bm25_val: Dict[int, float] = {idx: sc for idx, sc in bm25_scores}

        # 2) Optional Dense scoring (batched & cached on the evidence store)
        dense_rank: Dict[int, int] = {}
        dense_val: Dict[int, float] = {}
        if embedder is not None:
            # Cap embedding index to all units when <= 600 (typical 50-session history has ~250 pairs);
            # for ultra-long histories, embed top-150 BM25 + uniform sample.
            if len(units) <= 600:
                cand_indices = list(range(len(units)))
            else:
                bm25_top = [idx for idx, _ in bm25_scores[:150]]
                step = max(1, len(units) // 150)
                uniform = list(range(0, len(units), step))
                cand_indices = sorted(set(bm25_top) | set(uniform))

            missing_indices = [idx for idx in cand_indices if units[idx]["unit_id"] not in self._exchange_embeddings]
            if missing_indices:
                batch_size = 64
                for start in range(0, len(missing_indices), batch_size):
                    chunk_ids = missing_indices[start : start + batch_size]
                    chunk_texts = [units[idx]["text"][:900] for idx in chunk_ids]
                    vecs = embedder.embed_batch(chunk_texts)
                    for idx, vec in zip(chunk_ids, vecs):
                        self._exchange_embeddings[units[idx]["unit_id"]] = vec

            q_vec = embedder.embed(query)
            dense_scores: List[Tuple[int, float]] = []
            for idx in cand_indices:
                vec = self._exchange_embeddings.get(units[idx]["unit_id"])
                if not vec:
                    continue
                sim = cosine_similarity(q_vec, vec)
                if sim >= min_dense_sim:
                    dense_scores.append((idx, sim))
            dense_scores.sort(key=lambda x: (-x[1], -units[x[0]]["session_index"]))
            dense_rank = {idx: r for r, (idx, _) in enumerate(dense_scores, start=1)}
            dense_val = {idx: sc for idx, sc in dense_scores}

        # 3) Reciprocal Rank Fusion over units passing the relevance gate
        eligible = set(bm25_rank.keys()) | set(dense_rank.keys())
        fused: List[Tuple[float, int]] = []
        for idx in eligible:
            score = 0.0
            if idx in bm25_rank:
                score += 1.0 / (rrf_k + bm25_rank[idx])
            if idx in dense_rank:
                score += 1.0 / (rrf_k + dense_rank[idx])
            fused.append((score, idx))

        fused.sort(key=lambda x: (-x[0], -units[x[1]]["session_index"]))
        results: List[Tuple[float, Dict[str, Any]]] = []
        for sc, idx in fused[:top_k]:
            u_copy = dict(units[idx])
            u_copy["bm25_score"] = round(bm25_val.get(idx, 0.0), 4)
            u_copy["dense_sim"] = round(dense_val.get(idx, 0.0), 4)
            results.append((round(sc, 6), u_copy))
        return results
