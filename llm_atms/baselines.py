from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .config import BudgetConfig
from .layer1_evidence import AppendOnlyEvidenceStore
from .layer4_readout import estimate_tokens, format_exchange_snippet
from .llm_client import EmbeddingBackend, LLMBackend


PROFILE_REWRITE_SYSTEM_PROMPT = """You maintain a compact user profile summary for an AI assistant.
Given the previous user profile and a new dialogue session, output an updated concise user profile JSON:
{"updated_profile": "<concise bulleted summary of key user facts, preferences, and current situation>"}
Keep it under 350 words.
"""


class OverwritingUserProfileBaseline:
    """Strong equal-budget baseline suggested during design review:
    Maintains a traditional rewritten User Profile pinned at the top of the prompt
    plus flat lexical retrieval over raw turns (NO bipartite ATMS invalidation,
    NO AND/OR clauses, NO reversible tentative environments).
    """

    def __init__(self, *, llm: LLMBackend, budget: Optional[BudgetConfig] = None) -> None:
        self.llm = llm
        self.budget = budget or BudgetConfig()
        self.evidence_store = AppendOnlyEvidenceStore()
        self.profile_text: str = ""
        self.profile_history: List[str] = []

    def reset(self) -> None:
        self.evidence_store = AppendOnlyEvidenceStore()
        self.profile_text = ""
        self.profile_history.clear()

    def ingest_session(
        self,
        *,
        session: Sequence[Dict[str, str]],
        session_id: str,
        session_index: int,
        timestamp: str,
        override_profile_text: Optional[str] = None,
    ) -> None:
        turns = self.evidence_store.append_session(
            session=session,
            session_id=session_id,
            session_index=session_index,
            timestamp=timestamp,
        )
        if override_profile_text is not None:
            self.profile_text = override_profile_text
        else:
            user_lines = [f"[{t.timestamp}] {t.content}" for t in turns if t.role == "user"]
            prompt = (
                f"Previous Profile:\n{self.profile_text or '(empty)'}\n\n"
                f"New Session ({session_id}, {timestamp}):\n" + "\n".join(user_lines)
            )
            resp = self.llm.complete_json(
                system_prompt=PROFILE_REWRITE_SYSTEM_PROMPT,
                user_prompt=prompt,
                tag="profile_update",
            )
            self.profile_text = str(resp.get("updated_profile", self.profile_text)).strip()
        self.profile_history.append(self.profile_text)

    def build_context(self, query_text: str) -> Dict[str, Any]:
        cpt = self.budget.chars_per_token_estimate
        # Pin profile within max_ledger_token_budget for strict fairness against Channel 2
        max_profile_chars = int(self.budget.max_ledger_token_budget * cpt)
        pinned_profile = self.profile_text[:max_profile_chars]
        prof_tokens = estimate_tokens(pinned_profile, cpt)

        rem_budget = max(100, self.budget.total_readout_token_budget - prof_tokens - 50)
        hits = self.evidence_store.search_lexical(query_text, top_k=self.budget.channel1_top_k)
        ret_lines: List[str] = []
        ret_tokens = 0
        for _, turn in hits:
            line = f"- [{turn.timestamp} | {turn.evidence_id}] {turn.content[:260]}"
            cost = estimate_tokens(line, cpt)
            if ret_tokens + cost <= rem_budget:
                ret_lines.append(line)
                ret_tokens += cost

        sections: List[str] = []
        if pinned_profile:
            sections.append("### [USER PROFILE SUMMARY]\n" + pinned_profile)
        if ret_lines:
            sections.append("### [RETRIEVED PAST TURNS]\n" + "\n".join(ret_lines))
        rendered = "\n\n".join(sections) if sections else "(Empty memory)"
        return {
            "rendered_prompt_context": rendered,
            "estimated_tokens_total": estimate_tokens(rendered, cpt),
            "estimated_tokens_profile": prof_tokens,
            "estimated_tokens_retrieval": ret_tokens,
            "budget_limit": self.budget.total_readout_token_budget,
        }


class RecentSessionSummaryBaseline:
    """Falsification Baseline #2 from Proposal:
    Pins the most recent K sessions' user utterances within the EXACT same
    token budget allocated to Channel 2, plus flat lexical retrieval for the remainder.
    """

    def __init__(self, *, budget: Optional[BudgetConfig] = None) -> None:
        self.budget = budget or BudgetConfig()
        self.evidence_store = AppendOnlyEvidenceStore()

    def reset(self) -> None:
        self.evidence_store = AppendOnlyEvidenceStore()

    def ingest_session(
        self,
        *,
        session: Sequence[Dict[str, str]],
        session_id: str,
        session_index: int,
        timestamp: str,
    ) -> None:
        self.evidence_store.append_session(
            session=session,
            session_id=session_id,
            session_index=session_index,
            timestamp=timestamp,
        )

    def build_context(self, query_text: str) -> Dict[str, Any]:
        cpt = self.budget.chars_per_token_estimate
        recent_lines: List[str] = []
        recent_tokens = 0
        for turn in reversed(self.evidence_store.all_turns()):
            if turn.role != "user":
                continue
            line = f"- [{turn.timestamp}] {turn.content[:220]}"
            cost = estimate_tokens(line, cpt)
            if recent_tokens + cost > self.budget.max_ledger_token_budget:
                break
            recent_lines.append(line)
            recent_tokens += cost
        recent_lines.reverse()

        rem_budget = max(100, self.budget.total_readout_token_budget - recent_tokens - 50)
        hits = self.evidence_store.search_lexical(query_text, top_k=self.budget.channel1_top_k)
        ret_lines: List[str] = []
        ret_tokens = 0
        for _, turn in hits:
            line = f"- [{turn.timestamp} | {turn.evidence_id}] {turn.content[:260]}"
            cost = estimate_tokens(line, cpt)
            if ret_tokens + cost <= rem_budget:
                ret_lines.append(line)
                ret_tokens += cost

        sections: List[str] = []
        if recent_lines:
            sections.append("### [RECENT SESSION TURNS]\n" + "\n".join(recent_lines))
        if ret_lines:
            sections.append("### [RETRIEVED PAST TURNS]\n" + "\n".join(ret_lines))
        rendered = "\n\n".join(sections) if sections else "(Empty memory)"
        return {
            "rendered_prompt_context": rendered,
            "estimated_tokens_total": estimate_tokens(rendered, cpt),
            "estimated_tokens_recent": recent_tokens,
            "estimated_tokens_retrieval": ret_tokens,
            "budget_limit": self.budget.total_readout_token_budget,
        }


class FlatHybridRAGBaseline:
    """Strong Equal-Budget Flat Hybrid RAG Baseline (BM25 + Dense RRF over full-role Layer 1 exchanges).

    Uses the EXACT SAME Layer 1 exchange-pair BM25 + Dense RRF retriever and the EXACT SAME
    total readout token budget (`1800 tokens`) as LLM-ATMS, with ZERO write-time LLM calls,
    ZERO world-state ATMS invalidation, and ZERO Channel 2 Active Constraint Ledger.
    This directly anchors LongMemEval-S standard recall retention (RQ3) and isolates the
    contribution of Layers 2-4 under strictly matched retrieval strength and context budget.
    """

    def __init__(
        self,
        *,
        embedder: Optional[EmbeddingBackend] = None,
        budget: Optional[BudgetConfig] = None,
        min_dense_sim: float = 0.25,
    ) -> None:
        self.embedder = embedder
        self.budget = budget or BudgetConfig()
        self.min_dense_sim = min_dense_sim
        self.evidence_store = AppendOnlyEvidenceStore()

    def reset(self) -> None:
        self.evidence_store = AppendOnlyEvidenceStore()

    def ingest_session(
        self,
        *,
        session: Sequence[Dict[str, str]],
        session_id: str,
        session_index: int,
        timestamp: str,
    ) -> None:
        self.evidence_store.append_session(
            session=session,
            session_id=session_id,
            session_index=session_index,
            timestamp=timestamp,
        )

    def build_context(self, query_text: str) -> Dict[str, Any]:
        cpt = self.budget.chars_per_token_estimate
        max_budget = max(100, self.budget.total_readout_token_budget - 60)
        hits = self.evidence_store.search_hybrid_exchanges(
            query_text,
            embedder=self.embedder,
            top_k=max(10, self.budget.history_top_k + 4),
            min_dense_sim=self.min_dense_sim,
        )
        snippet_chars = getattr(self.budget, "evidence_snippet_chars", 520)
        lines: List[str] = []
        used_tokens = 0
        for _, unit in hits:
            date_lbl = unit.get("iso_date") or unit.get("timestamp") or ""
            snippet = format_exchange_snippet(unit, query_text, max_chars=snippet_chars)
            line = f"- [{date_lbl} | {unit['unit_id']}] {snippet}"
            cost = estimate_tokens(line, cpt)
            if used_tokens + cost <= max_budget:
                lines.append(line)
                used_tokens += cost
        rendered = (
            "### [RETRIEVED CONVERSATION EVIDENCE]\n" + "\n".join(lines)
            if lines
            else "(No relevant conversation evidence found.)"
        )
        return {
            "rendered_prompt_context": rendered,
            "estimated_tokens_total": estimate_tokens(rendered, cpt),
            "retrieved_count": len(lines),
            "budget_limit": self.budget.total_readout_token_budget,
        }

