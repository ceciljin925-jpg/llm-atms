from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import LLMATMSConfig
from .layer1_evidence import AppendOnlyEvidenceStore, _tokenize, normalize_iso_date, normalize_sortable_timestamp
from .layer3_atms import BipartiteATMSEngine
from .llm_client import EmbeddingBackend, LLMBackend, cosine_similarity
from .models import DerivedMemory, MemoryValidity, ReadoutPacket


CONSTRAINT_ROUTER_SYSTEM_PROMPT = """You are the Open-Domain Constraint Router (Channel 2) for an AI agent memory system (LLM-ATMS).

You are given:
1. A user query (which may be a direct factual/status question, a false-premise question, or an open-ended planning/recommendation task that shares ZERO keywords with the governing constraint).
2. A compact chronological catalog of the user's known world-state variables (including dates and any old->new state transitions).

Your job is to select the **most relevant variable IDs (up to 8)** from the catalog that could DIRECTLY or IMPLICITLY govern, constrain, answer, or contradict the premise of the user's query.
CRITICAL RULES:
- Think beyond surface keywords for personal planning, advice, and status questions! Synthetic examples:
  * Query asks to plan tomorrow's morning commute -> select mobility/injury variables AND transport/location variables even if neither word appears in the query.
  * Query asks for dinner restaurant recommendations -> select active dietary restrictions/allergies AND any variable showing a restriction was lifted, plus current city/location.
  * Query presupposes an earlier life/work/residence/habit state -> select the variables tracking that domain AND any newer conflicting transition.
- Ignore clearly unrelated background threads when they have no bearing on the query.
- For a narrow factual/historical question where NO catalog variable has any plausible direct or indirect relevance, you may return an empty list []. However, for any personal planning, recommendation, decision, or state-checking query, carefully check for implicit constraints before returning empty.
- Return strictly valid JSON: {"selected_var_ids": ["var_id_1", "var_id_2", ...]}
"""


_HISTORY_PATTERNS = re.compile(
    r"\b(used to|previously|originally|back in|last year|earlier plan|before|what did i plan|原本|之前打算|以前|曾经|原来想)\b",
    re.IGNORECASE,
)

_PAST_FACTUAL_PATTERNS = re.compile(
    r"\b(did you|did i|did we|have i|have you|what was|which .* did|who was|when did|where did|how many .* did)\b",
    re.IGNORECASE,
)

_PLANNING_PATTERNS = re.compile(
    r"\b(plan|schedule|recommend|suggest|arrange|itinerary|trip|commute|dinner|lunch|workout|weekend|tomorrow|should i|help me|pick|choose|buy|gift|menu|route|安排|规划|推荐|建议|行程|通勤|周末|明天|点餐|买)\b",
    re.IGNORECASE,
)

_DOMAIN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "health_mobility": ("commute", "walk", "run", "gym", "trip", "travel", "hike", "sport", "exercise", "bike", "schedule", "tomorrow", "weekend", "activity", "通勤", "运动", "出行", "旅游", "行程", "散步", "骑车"),
    "diet": ("food", "eat", "meal", "dinner", "lunch", "breakfast", "restaurant", "drink", "coffee", "tea", "snack", "recipe", "menu", "cake", "吃", "餐", "饮品", "奶茶", "咖啡", "菜", "餐厅"),
    "location": ("commute", "restaurant", "nearby", "weather", "local", "meet", "gym", "rent", "apartment", "drive", "flight", "trip", "city", "附近", "本地", "租房", "通勤", "见面", "城市"),
    "transport": ("commute", "drive", "car", "bike", "subway", "bus", "route", "travel", "airport", "train", "parking", "通勤", "开车", "骑车", "路线", "地铁", "出行"),
    "finance": ("buy", "purchase", "budget", "shop", "upgrade", "trip", "hotel", "rent", "gift", "invest", "subscription", "买", "预算", "消费", "酒店", "租房", "礼物"),
    "work_schedule": ("schedule", "meeting", "deadline", "weekend", "evening", "morning", "tomorrow", "trip", "vacation", "prioritize", "priority", "focus", "coordinate", "weeks", "project", "sprint", "committee", "日程", "安排", "加班", "周末", "明天", "请假", "优先级"),
    "family": ("weekend", "evening", "trip", "vacation", "dinner", "care", "home", "schedule", "delivery", "membership", "renew", "cancel", "store", "household", "shopping", "家人", "照顾", "周末", "回家", "家庭"),
    "values_identity": ("campaign", "spokesperson", "council", "policy", "budget", "community", "speech", "support", "endorse", "platform", "committee", "join", "volunteer", "观点", "立场", "支持", "演讲"),
}


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    if not text:
        return 0
    return int(math.ceil(len(text) / max(1.0, chars_per_token)))


def extract_query_focused_snippet(text: str, query: str, max_chars: int) -> str:
    """Extract a clean single-line snippet centered around the densest query-term match."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    q_toks = set(_tokenize(query))
    if not q_toks:
        return clean[:max_chars] + "..."

    low = clean.lower()
    positions: List[int] = []
    for tok in q_toks:
        pos = low.find(tok)
        if pos >= 0:
            positions.append(pos)
    if not positions:
        return clean[:max_chars] + "..."

    positions.sort()
    # Pick the position with most other query hits inside a max_chars window
    best_pos = positions[0]
    best_count = 0
    for p in positions:
        cnt = sum(1 for q in positions if p <= q <= p + max_chars)
        if cnt > best_count:
            best_count = cnt
            best_pos = p

    start = max(0, best_pos - max_chars // 4)
    end = min(len(clean), start + max_chars)
    if end - start < max_chars:
        start = max(0, end - max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end]}{suffix}"


def format_exchange_snippet(unit: Dict[str, Any], query: str, max_chars: int = 680) -> str:
    """Format a Layer 1 exchange unit (`user` + `assistant`) without starving assistant replies."""
    u_txt = unit.get("user_text", "")
    a_txt = unit.get("assistant_text", "")
    if u_txt and a_txt:
        u_share = 0.34 if len(a_txt) > len(u_txt) * 1.4 else 0.44
        u_cap = max(140, int(max_chars * u_share))
        a_cap = max(220, max_chars - u_cap)
        u_snip = extract_query_focused_snippet(u_txt, query, u_cap)
        a_snip = extract_query_focused_snippet(a_txt, query, a_cap)
        return f"User: {u_snip} || Assistant: {a_snip}"
    return extract_query_focused_snippet(unit.get("text", ""), query, max_chars)


class DualChannelReadout:
    """Layer 4: Decision-Oriented, Strict-Budget Dual-Channel Readout.

    Channel 1 (Validity-Filtered Memory + Provenance-Annotated Immutable Evidence):
      - Channel 1A retrieves query-relevant DerivedMemories from Layer 3, strictly blocking
        SUSPENDED memories from active premises and surfacing invalidation warnings (SR & PR).
      - Channel 1B performs full-role (`user` + `assistant`) BM25 + Dense RRF over Layer 1
        immutable exchanges within remaining budget, tagging any turn linked to a superseded
        or suspended Layer 3 item as `[SUPERSEDED / HISTORICAL ONLY]` so verbatim factual
        recall (LongMemEval-S) is preserved without breaking STALE conflict resistance.

    Channel 2 (Active Constraint Ledger):
      - Live view projected directly from Layer 3 governing world-state constraints via the
        open-domain Constraint Router, proactively pinned at the TOP of the prompt (IPA).
      - Strictly enforces `tokens(Ch2) + tokens(Ch1) <= total_readout_token_budget`.
    """

    def __init__(
        self,
        *,
        embedder: EmbeddingBackend,
        config: LLMATMSConfig,
        llm: Optional[LLMBackend] = None,
    ) -> None:
        self.embedder = embedder
        self.config = config
        self.llm = llm

    def _route_governing_variables(
        self,
        *,
        query_text: str,
        atms_engine: BipartiteATMSEngine,
        current_time: Optional[str],
        max_select: int = 8,
    ) -> Optional[List[str]]:
        """Open-domain Channel 2 Constraint Router over the compact world-state catalog.

        Returns:
          - None if router was not invoked (small catalog, no LLM, or call failure) -> fallback to deterministic projection;
          - List[str] (possibly empty []) if router ran cleanly and selected 0..max_select relevant variables.
        """
        if self.llm is None:
            return None

        catalog_items: List[Tuple[str, str, str]] = []
        valid_var_ids: set[str] = set()
        for var in atms_engine.variables.values():
            base_a = atms_engine.get_base_assertion(var.var_id, current_time=current_time)
            tent_list = atms_engine.get_active_tentative_assertions(var.var_id, current_time=current_time)
            if base_a is None and not tent_list:
                continue
            valid_var_ids.add(var.var_id)
            iso_ts = normalize_iso_date(base_a.timestamp) if base_a and base_a.timestamp else ""
            sort_ts = normalize_sortable_timestamp(base_a.timestamp) if base_a and base_a.timestamp else ""
            summary = base_a.summary[:140] if base_a else ""
            prior_note = ""
            if base_a is not None:
                for a in reversed(var.assertions):
                    if a.assertion_id != base_a.assertion_id and a.env_id == "BASE" and a.superseded_by is not None:
                        if a.value.strip().lower() != base_a.value.strip().lower():
                            prior_note = f" [was: {a.summary[:80]}]"
                            break
            tent_note = f" [tentative: {tent_list[0].summary[:80]}]" if tent_list else ""
            line = f"- {var.var_id} ({var.domain}, {iso_ts}): {summary}{prior_note}{tent_note}"
            catalog_items.append((sort_ts, var.var_id, line))

        # Only invoke the LLM router when there are enough variables to risk budget crowding
        if len(catalog_items) <= self.config.budget.max_ledger_entries:
            return None

        # Present catalog in chronological order (oldest -> newest) so temporal evolution is obvious
        catalog_items.sort(key=lambda x: x[0])
        if len(catalog_items) > 140:
            q_emb = self.embedder.embed(query_text)
            ranked_vids: List[Tuple[float, str]] = []
            for var in atms_engine.variables.values():
                if var.var_id not in valid_var_ids:
                    continue
                if var.embedding is None:
                    var.embedding = self.embedder.embed(f"{var.canonical_name} ({var.domain}): {var.description}")
                ranked_vids.append((cosine_similarity(q_emb, var.embedding), var.var_id))
            ranked_vids.sort(key=lambda x: -x[0])
            keep_ids = {vid for _, vid in ranked_vids[:120]}
            catalog_items = [item for item in catalog_items if item[1] in keep_ids]

        user_prompt = (
            f"User Query: {query_text}\n\n"
            f"World-State Variable Catalog ({len(catalog_items)} variables, chronological):\n"
            + "\n".join(line for _, _, line in catalog_items)
        )
        try:
            resp = self.llm.complete_json(
                system_prompt=CONSTRAINT_ROUTER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                tag="channel2_constraint_router",
            )
            if not isinstance(resp, dict) or "selected_var_ids" not in resp:
                return None
            raw_ids = resp.get("selected_var_ids", [])
            if not isinstance(raw_ids, list):
                return None
            selected = [str(v).strip() for v in raw_ids if str(v).strip() in valid_var_ids]
            return selected[:max_select]
        except Exception:
            return None

    def classify_intent_and_domains(self, query_text: str) -> Tuple[str, List[str]]:
        if _HISTORY_PATTERNS.search(query_text or ""):
            intent = "historical_recall"
        elif _PAST_FACTUAL_PATTERNS.search(query_text or ""):
            intent = "factual_current"
        elif _PLANNING_PATTERNS.search(query_text or ""):
            intent = "decision_planning"
        else:
            intent = "factual_current"

        q_lower = (query_text or "").lower()
        matched_domains: List[str] = []
        for domain, kws in _DOMAIN_KEYWORDS.items():
            if any(kw in q_lower for kw in kws):
                matched_domains.append(domain)
        return intent, matched_domains

    def build_readout(
        self,
        *,
        query_text: str,
        evidence_store: AppendOnlyEvidenceStore,
        atms_engine: BipartiteATMSEngine,
        current_time: Optional[str] = None,
    ) -> ReadoutPacket:
        if current_time:
            atms_engine.refresh_all_for_time(current_time)

        budget = self.config.budget
        cpt = budget.chars_per_token_estimate
        intent_mode, routed_domains = self.classify_intent_and_domains(query_text)

        # ------------------------------------------------------------------
        # Channel 2: Active Constraint Ledger (proactive top injection)
        # ------------------------------------------------------------------
        ledger_lines: List[str] = []
        ch2_tokens = 0
        if not self.config.ablation.disable_constraint_ledger:
            routed_var_ids = self._route_governing_variables(
                query_text=query_text,
                atms_engine=atms_engine,
                current_time=current_time,
                max_select=min(8, budget.max_ledger_entries),
            )

            if routed_var_ids is not None:
                # Router succeeded: emit ONLY router-selected variables (0 lines if [])
                for vid in routed_var_ids:
                    var = atms_engine.variables.get(vid)
                    if var is None:
                        continue
                    base_a = atms_engine.get_base_assertion(vid, current_time=current_time)
                    tent_list = atms_engine.get_active_tentative_assertions(vid, current_time=current_time)

                    if base_a is not None:
                        prior_base = None
                        for a in reversed(var.assertions):
                            if (
                                a.assertion_id != base_a.assertion_id
                                and a.env_id == "BASE"
                                and a.superseded_by is not None
                                and a.value.strip().lower() != base_a.value.strip().lower()
                            ):
                                prior_base = a
                                break
                        if prior_base is not None:
                            old_ts = normalize_iso_date(prior_base.timestamp) or "earlier"
                            new_ts = normalize_iso_date(base_a.timestamp) or "recent"
                            sline = (
                                f"[SUPERSEDED | {old_ts} -> {new_ts}] [{var.domain}] "
                                f"OUTDATED: {prior_base.summary}  ==>  CURRENT: {base_a.summary}"
                            )
                            cost = estimate_tokens(sline, cpt)
                            if ch2_tokens + cost <= budget.max_ledger_token_budget:
                                ledger_lines.append(sline)
                                ch2_tokens += cost
                                continue

                    if base_a is not None:
                        ts_str = f" | {normalize_iso_date(base_a.timestamp) or base_a.timestamp}" if base_a.timestamp else ""
                        line = f"[ACTIVE]{ts_str} [{base_a.constraint_domain}] {base_a.summary}"
                        cost = estimate_tokens(line, cpt)
                        if ch2_tokens + cost <= budget.max_ledger_token_budget:
                            ledger_lines.append(line)
                            ch2_tokens += cost
                    for ta in tent_list[:1]:
                        ts_str = f" | {normalize_iso_date(ta.timestamp) or ta.timestamp}" if ta.timestamp else ""
                        line = f"[TENTATIVE]{ts_str} [{ta.constraint_domain}] {ta.summary}"
                        cost = estimate_tokens(line, cpt)
                        if ch2_tokens + cost <= budget.max_ledger_token_budget:
                            ledger_lines.append(line)
                            ch2_tokens += cost
            else:
                # Small-catalog / offline fallback (<= max_ledger_entries variables)
                if intent_mode == "decision_planning":
                    ledger_entries = atms_engine.project_active_constraint_ledger(
                        current_time=current_time,
                        domains=routed_domains if routed_domains else None,
                        max_entries=budget.max_ledger_entries,
                    )
                    all_critical = [
                        e
                        for e in atms_engine.project_active_constraint_ledger(
                            current_time=current_time,
                            domains=None,
                            max_entries=budget.max_ledger_entries,
                        )
                        if e.priority >= 4
                    ]
                    seen_keys = {(e.var_id, e.env_id) for e in ledger_entries}
                    for crit in all_critical:
                        if (crit.var_id, crit.env_id) not in seen_keys:
                            ledger_entries.insert(0, crit)
                            seen_keys.add((crit.var_id, crit.env_id))
                else:
                    ledger_entries = [
                        e
                        for e in atms_engine.project_active_constraint_ledger(
                            current_time=current_time,
                            domains=None,
                            max_entries=budget.max_ledger_entries,
                        )
                        if e.priority >= 3
                    ]

                superseded_lines = atms_engine.project_superseded_transitions(
                    current_time=current_time,
                    max_entries=5,
                )
                superseded_budget = min(200, budget.max_ledger_token_budget // 2)
                for sline in superseded_lines:
                    cost = estimate_tokens(sline, cpt)
                    if ch2_tokens + cost <= superseded_budget:
                        ledger_lines.append(sline)
                        ch2_tokens += cost

                for entry in ledger_entries[: budget.max_ledger_entries]:
                    line = entry.format_line()
                    cost = estimate_tokens(line, cpt)
                    if ch2_tokens + cost <= budget.max_ledger_token_budget:
                        ledger_lines.append(line)
                        ch2_tokens += cost

        # ------------------------------------------------------------------
        # Channel 1: Validity-Filtered Layer 3 Memories + Provenance-Tagged Layer 1 Evidence
        # ------------------------------------------------------------------
        remaining_budget = max(100, budget.total_readout_token_budget - ch2_tokens - 90)
        q_emb = self.embedder.embed(query_text)

        # Adaptive Channel 1B raw-evidence cap:
        # When Channel 2 selects >=3 governing constraints, cap verbatim raw turns at 6 so
        # untagged background turns never drown out active/superseded world constraints;
        # when Channel 2 selects 0-2 constraints (typical factual/multi-session QA), allow
        # up to budget.history_top_k (10) raw exchanges to fully utilize remaining budget.
        effective_ev_cap = min(6, budget.history_top_k) if len(ledger_lines) >= 3 else budget.history_top_k

        # 1B candidate recall first so we know how much budget to reserve for verbatim evidence
        ev_hits = evidence_store.search_hybrid_exchanges(
            query_text,
            embedder=self.embedder,
            top_k=effective_ev_cap,
            min_dense_sim=self.config.channel1_min_evidence_dense_sim,
        )

        # Allocate balanced shares inside Channel 1 (strictly within remaining_budget)
        ch1a_budget = min(int(remaining_budget * 0.40), 480) if ev_hits else remaining_budget
        scored_mems: List[Tuple[float, DerivedMemory]] = []
        for mem in atms_engine.memories.values():
            if mem.embedding is None:
                mem.embedding = self.embedder.embed(mem.content)
            sim = cosine_similarity(q_emb, mem.embedding)
            scored_mems.append((sim, mem))
        scored_mems.sort(key=lambda item: (-item[0], item[1].memory_id))

        active_mems: List[Dict[str, Any]] = []
        blocked_mems: List[Dict[str, Any]] = []
        ch1_tokens = 0
        min_mem_sim = 0.0 if len(atms_engine.memories) <= 5 else self.config.channel1_min_memory_sim

        for sim, mem in scored_mems[: budget.channel1_top_k * 3]:
            if mem.effective_validity == MemoryValidity.ACTIVE:
                if len(active_mems) >= budget.channel1_top_k or sim < min_mem_sim:
                    continue
                date_lbl = normalize_iso_date(mem.timestamp) or mem.timestamp
                line = f"- [ACTIVE | {date_lbl}] {mem.content}"
                cost = estimate_tokens(line, cpt)
                if ch1_tokens + cost <= ch1a_budget:
                    active_mems.append(
                        {"memory_id": mem.memory_id, "score": round(sim, 4), "line": line, "content": mem.content}
                    )
                    ch1_tokens += cost
            else:
                if sim < 0.08 or len(blocked_mems) >= 4:
                    continue
                status_lbl = (
                    f"TENTATIVELY_SUSPENDED by {','.join(mem.suspended_by_envs)}"
                    if mem.effective_validity == MemoryValidity.TENTATIVELY_SUSPENDED
                    else f"SUSPENDED (violated: {','.join(mem.violated_in_base)})"
                )
                line = f"- [{status_lbl} | DO NOT USE AS CURRENT FACT] {mem.content}"
                cost = estimate_tokens(line, cpt)
                if ch1_tokens + cost <= ch1a_budget:
                    blocked_mems.append(
                        {
                            "memory_id": mem.memory_id,
                            "score": round(sim, 4),
                            "status": mem.effective_validity.value,
                            "line": line,
                            "content": mem.content,
                        }
                    )
                    ch1_tokens += cost

        # Channel 1B: Full-role immutable Layer 1 exchanges with Layer 3 provenance status tags
        historical_ev: List[Dict[str, Any]] = []
        snippet_chars = getattr(budget, "evidence_snippet_chars", 520)
        for score, unit in ev_hits:
            prov_status, prov_reason = atms_engine.get_evidence_provenance_status(
                unit["evidence_ids"], current_time=current_time
            )
            date_lbl = unit.get("iso_date") or unit.get("timestamp") or ""
            snippet = format_exchange_snippet(unit, query_text, max_chars=snippet_chars)
            if prov_status in {"SUPERSEDED", "SUSPENDED"}:
                tag = f"RAW_EVIDENCE | {date_lbl} | WARNING: RELATED STATE {prov_status} ({prov_reason}) — HISTORICAL ONLY"
            else:
                tag = f"RAW_EVIDENCE | {date_lbl} | {unit['unit_id']}"
            line = f"- [{tag}] {snippet}"
            cost = estimate_tokens(line, cpt)
            if ch1_tokens + cost <= remaining_budget:
                historical_ev.append(
                    {
                        "evidence_id": unit["unit_id"],
                        "source_turn_ids": unit["evidence_ids"],
                        "timestamp": unit["timestamp"],
                        "provenance_status": prov_status,
                        "score": round(score, 6),
                        "line": line,
                    }
                )
                ch1_tokens += cost

        # Assemble final prompt context (Channel 2 pinned on top, then Channel 1A, then Channel 1B)
        sections: List[str] = []
        if ledger_lines:
            sections.append(
                "### [CHANNEL 2: ACTIVE GOVERNING WORLD CONSTRAINTS — MUST OBEY IN DECISIONS]\n"
                + "\n".join(ledger_lines)
            )
        if active_mems:
            sections.append(
                "### [CHANNEL 1: RELEVANT VALID MEMORIES]\n"
                + "\n".join(m["line"] for m in active_mems)
            )
        if blocked_mems:
            sections.append(
                "### [CHANNEL 1: INVALIDATED / SUSPENDED MEMORIES — OUTDATED PREMISES]\n"
                + "\n".join(m["line"] for m in blocked_mems)
            )
        if historical_ev:
            ev_header = (
                "### [LAYER 1: IMMUTABLE HISTORICAL EVIDENCE (PAST RECORD ONLY)]"
                if intent_mode == "historical_recall"
                else "### [LAYER 1: VERBATIM CONVERSATION EVIDENCE (CHECK DATES & SUPERSEDED TAGS)]"
            )
            sections.append(ev_header + "\n" + "\n".join(h["line"] for h in historical_ev))

        rendered = "\n\n".join(sections) if sections else "(No relevant memory found.)"
        total_est = estimate_tokens(rendered, cpt)

        return ReadoutPacket(
            query_text=query_text,
            intent_mode=intent_mode,
            routed_domains=routed_domains,
            channel2_ledger_lines=ledger_lines,
            channel1_active_memories=active_mems,
            channel1_blocked_memories=blocked_mems,
            channel1_historical_evidence=historical_ev,
            rendered_prompt_context=rendered,
            estimated_tokens_total=total_est,
            estimated_tokens_channel1=ch1_tokens,
            estimated_tokens_channel2=ch2_tokens,
            budget_limit=budget.total_readout_token_budget,
        )
