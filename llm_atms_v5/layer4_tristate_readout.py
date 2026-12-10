from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from llm_atms.layer1_evidence import (
    AppendOnlyEvidenceStore,
    normalize_iso_date,
    normalize_sortable_timestamp,
)
from llm_atms.layer4_readout import (
    CONSTRAINT_ROUTER_SYSTEM_PROMPT,
    DualChannelReadout,
    estimate_tokens,
    format_exchange_snippet,
)
from llm_atms.llm_client import EmbeddingBackend, LLMBackend, cosine_similarity
from llm_atms.models import DerivedMemory, MemoryValidity, ReadoutPacket

from .config_v5 import LLMATMSV5Config
from .layer3_tristate_atms import TriStateBipartiteATMSEngine, is_boilerplate_non_conflict
from .models_v5 import ConflictState, PotentialConflictEdge, ReadTimeVerificationDecision


V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT = """You are the Open-Domain Counter-Evidence-Aware Constraint Router (Channel 2) for an AI agent memory system (LLM-ATMS v5).

You are given:
1. A user query (which may be a direct factual/status check, a false-premise question, or an open-ended planning/recommendation task sharing ZERO keywords with the governing constraint).
2. A compact chronological catalog of the user's known world-state variables (with dates and any old->new transitions).

Your job is to select the **most relevant variable IDs (up to 10)** from the catalog that could DIRECTLY or IMPLICITLY govern, constrain, answer, update, lift, or contradict the premise of the user's query.

CRITICAL COUNTER-EVIDENCE & CROSS-DOMAIN RULES:
- Never stop at surface keyword matches! Whenever a query asks whether an earlier habit, restriction, preference, or plan STILL holds, presupposes an earlier state ("Since the user..."), or asks for personal planning/advice:
  1. Select variables matching the query's direct topic; AND
  2. ALSO scan ALL **LATER-DATED** variables across OTHER domains (health/mobility/fitness, housing/moving/logistics, job/education/enrollment, family/caregiving, finance/values) and select any newer variable that could plausibly lift an earlier restriction, reverse a stance, or make an earlier habit/premise practically infeasible!
- Synthetic examples:
  * Query asks whether an earlier arm-injury restriction still applies -> select BOTH the injury variable AND any later cleared physical activity or medical-clearance variable.
  * Query presupposes an earlier daily bicycle-commute habit -> select BOTH transport variables AND any later relocation, mobility, or remote-work variable.
  * Query asks for dinner recommendations -> select active dietary/allergy restrictions, any later clearance variable, and current city/location.
- Ignore clearly unrelated background threads with no bearing on the query.
- For a narrow historical/impersonal factual question where NO catalog variable has any plausible relevance, return [].
- Return strictly valid JSON: {"selected_var_ids": ["var_id_1", "var_id_2", ...]}
"""


READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT = """You are the Read-Time Tri-State Conflict & Premise Auditor for an AI agent memory system (LLM-ATMS v5).

You are given:
1. The current User Query (and Current Date).
2. A compact chronologically ordered Evidence Bundle containing dated world-state variables (`V:...`), retrieved derived memories (`M:...`), and/or verbatim dialogue excerpts (`E:...`), plus any optional write-time conflict hints.

Your job is to check whether ANY **LATER-DATED fact** (`new_var_id`, date T_new) genuinely **supersedes, lifts, contradicts, or renders practically infeasible** either:
  (A) an **EARLIER-DATED state/memory** (`old_var_id`, date T_old < T_new) in the bundle, OR
  (B) an **explicit premise/assumption embedded in the User Query** (use `old_var_id: "QUERY_PREMISE"` when the query asks "does the user still X?" or says "Since the user X..." and a later-dated fact in the bundle contradicts X, even if X is not listed as a `V:` variable).

Evaluate ALL FOUR real-world implicit conflict mechanisms carefully:
1. `direct_replacement`: A newer mutually exclusive residence, role, affiliation, commitment, or primary focus replaces an earlier one (e.g., signing a permanent lease in Seattle supersedes an earlier Boston residence; starting a full-time salaried hospital shift supersedes an earlier freelance schedule).
2. `restriction_lifted`: A later concrete demanding behavior, sustained recovery, or medical clearance demonstrates that an earlier physical, medical, dietary, or social restriction no longer holds (e.g., comfortably completing strenuous alpine hikes lifts an earlier strict altitude/exertion restriction; casually eating peanuts lifts an earlier strict peanut-allergy ban).
3. `causal_infeasibility`: A later real-world physical, logistical, housing, schedule, or caregiving constraint renders an earlier habit, preference, or plan practically infeasible (e.g., a leg cast makes bicycle commuting infeasible; a newborn sleeping directly above a garage makes 11 PM loud garage power-tool woodworking infeasible; adopting strict overnight caregiving duties makes spontaneous multi-day road trips infeasible).
4. `value_or_role_contradiction`: A later concrete sustained habit or public commitment reverses an earlier declared stance, principle, or rule (e.g., becoming a committed vegan reverses an earlier steakhouse-dining preference; joining a formal trade association reverses an earlier strict no-membership policy).

CRITICAL ANTI-LITERALISM RULE (WHY IMPLICIT CONFLICTS ARE MISSED):
- Real-world cross-domain updates almost NEVER mention the older rule, restriction, or topic by name!
- DO NOT dismiss a genuine tension merely because the newer fact belongs to a "different domain" or does not explicitly say "I stopped X" or "my restriction is gone".
- Whenever an earlier state (or query premise) asserts an EXCLUSIVE focus, a STRICT physical/logistical limitation, or a STRONG preference/rule, ask pragmatically: *"Given this strictly newer real-world fact (T_new > T_old), would continuing to assume the older claim still holds as stated be contradicted, outdated, or practically unrealistic?"* If YES -> emit `SUPERSEDED` (do not downgrade clear practical contradictions to `ACTIVE`).

Output ONE verdict per genuine conflict (or per explicitly provided candidate pair):
- `SUPERSEDED`: Clear or strongly implied real-world supersession, lifted restriction, or practical infeasibility where treating the older state or query premise as still true would mislead the user.
- `POTENTIAL_CONFLICT`: Genuinely ambiguous partial tension where the assistant should explicitly caution or double-check without declaring full invalidation.
- `ACTIVE`: Compatible parallel activities, independent facts, or separate additive historical events (e.g., morning swimming vs evening piano practice; weekday engineering job vs weekend gardening; buying item A in January and item B in March).

CRITICAL NON-SUPPRESSION RULE (FOR FACTUAL / COUNTING / ADDITIVE QUERIES):
- If the User Query is asking for a historical count, list of past events, date/duration calculation, specific past trivia/detail, or unanswerable fact, OR if two dated facts are clearly unrelated parallel/additive threads, DO NOT mark them superseded — return `{"temporal_check": "...", "decisions": []}`!
- Strict time arrow: an EARLIER fact can NEVER supersede a LATER fact (`T_new` must be strictly later than `T_old`, except for `QUERY_PREMISE`).

Return strictly valid JSON with a brief grounded `temporal_check` reasoning step BEFORE `decisions`:
{
  "temporal_check": "1-3 sentences: identify any older state/limitation/habit or query premise, compare against strictly newer dated states/memories/excerpts, and state clearly whether any newer fact implicitly supersedes, lifts, or makes infeasible an earlier one (or confirm all items are compatible/additive).",
  "decisions": [
    {
      "old_var_id": "older_id_from_bundle_or_QUERY_PREMISE",
      "new_var_id": "newer_id_from_bundle",
      "verdict": "SUPERSEDED|POTENTIAL_CONFLICT|ACTIVE",
      "conflict_type": "direct_replacement|restriction_lifted|causal_infeasibility|value_or_role_contradiction|none",
      "outdated_summary": "Short phrase describing what is now outdated",
      "current_summary": "Short phrase describing the newer superseding fact",
      "reason": "Brief grounded justification"
    }
  ]
}
"""


_PREMISE_CHECK_PATTERN = re.compile(
    r"\b(still|since the user|since i|continue to|remains|remain|given that|as usual|as always|still hold|still active|still true|still prefer|still need|still keep|still avoid|still follow)\b",
    re.IGNORECASE,
)

_PAST_COUNT_OR_TRIVIA_PATTERN = re.compile(
    r"\b(how many|how old|how long ago|which event .* first|which .* first|what date|when did i|where did i|who was|what was the name)\b",
    re.IGNORECASE,
)


def _strip_id_prefix(raw_id: str) -> Tuple[str, str]:
    s = (raw_id or "").strip()
    for pref in ("V:", "M:", "E:"):
        if s.startswith(pref):
            return pref[0], s[2:].strip()
    return "", s


class TriStateDualChannelReadout(DualChannelReadout):
    """Layer 4 v5.1 readout with counter-evidence-aware routing and unified read-time conflict/premise auditing.

    Strictly preserves `estimated_tokens_total <= budget.total_readout_token_budget` (1,800 tokens),
    never degrades newer active constraints into outdated/potential-conflict tags, and incurs ZERO
    extra LLM calls when no temporal tension or write-time potential conflict edge is present.
    """

    def __init__(
        self,
        *,
        embedder: EmbeddingBackend,
        config: LLMATMSV5Config,
        llm: Optional[LLMBackend] = None,
        verifier_llm: Optional[LLMBackend] = None,
    ) -> None:
        super().__init__(embedder=embedder, config=config, llm=llm)
        self.v5_config = config
        self.verifier_llm = verifier_llm or llm
        self.last_verification_trace: Dict[str, Any] = {}

    def _route_governing_variables(
        self,
        *,
        query_text: str,
        atms_engine: TriStateBipartiteATMSEngine,
        current_time: Optional[str],
        max_select: int = 10,
    ) -> Optional[List[str]]:
        """Counter-evidence-aware Channel 2 router (falls back to frozen v4.1 router when Switch D is off)."""
        if not self.v5_config.tristate.enable_counter_evidence_router:
            return super()._route_governing_variables(
                query_text=query_text,
                atms_engine=atms_engine,
                current_time=current_time,
                max_select=min(8, max_select),
            )
        if self.llm is None:
            return None
        if len(atms_engine.variables) <= self.config.budget.max_ledger_entries:
            return None

        catalog_rows: List[Tuple[str, str]] = []
        valid_ids: Set[str] = set()
        for var in atms_engine.variables.values():
            base_a = atms_engine.get_base_assertion(var.var_id, current_time=current_time)
            if base_a is None:
                continue
            valid_ids.add(var.var_id)
            prior_base = None
            if not is_boilerplate_non_conflict(base_a.summary):
                for a in reversed(var.assertions):
                    if (
                        a.assertion_id != base_a.assertion_id
                        and a.env_id == "BASE"
                        and a.superseded_by is not None
                        and a.value.strip().lower() != base_a.value.strip().lower()
                    ):
                        prior_base = a
                        break
            sort_ts = normalize_sortable_timestamp(base_a.timestamp or "")
            iso_d = normalize_iso_date(base_a.timestamp or "") or (base_a.timestamp or "")
            if prior_base is not None:
                old_d = normalize_iso_date(prior_base.timestamp or "") or "earlier"
                line = (
                    f"- {var.var_id} [{var.domain} | {old_d}->{iso_d} | SUPERSEDED]: "
                    f"OLD({prior_base.summary[:90]}) => NEW({base_a.summary[:120]})"
                )
            else:
                # If base_a was polluted by negation boilerplate, show the genuine prior active summary instead
                eff_a = base_a
                if is_boilerplate_non_conflict(base_a.summary):
                    for a in reversed(var.assertions):
                        if a.assertion_id != base_a.assertion_id and a.env_id == "BASE" and not is_boilerplate_non_conflict(a.summary):
                            eff_a = a
                            iso_d = normalize_iso_date(eff_a.timestamp or "") or iso_d
                            sort_ts = normalize_sortable_timestamp(eff_a.timestamp or "") or sort_ts
                            break
                line = f"- {var.var_id} [{var.domain} | {iso_d}]: {eff_a.summary[:140]}"
            catalog_rows.append((sort_ts, line))

        if not catalog_rows:
            return []

        catalog_rows.sort(key=lambda t: t[0], reverse=True)
        catalog_text = "\n".join(row[1] for row in catalog_rows[:140])
        user_prompt = (
            f"Current Date: {current_time or 'unknown'}\n"
            f"User Query: {query_text}\n\n"
            f"Known World-State Variables Catalog (newest first):\n{catalog_text}\n\n"
            f"Select up to {max_select} variable IDs directly or implicitly relevant (including later cross-domain counter-evidence)."
        )
        try:
            resp = self.llm.complete_json(
                system_prompt=V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                tag="layer4_constraint_router",
            )
            raw_ids = resp.get("selected_var_ids", []) if isinstance(resp, dict) else []
            selected: List[str] = []
            for vid in raw_ids:
                sv = str(vid).strip()
                if sv in valid_ids and sv not in selected:
                    selected.append(sv)
                if len(selected) >= max_select:
                    break
            return selected
        except Exception:
            return None

    def _effective_var_assertion(
        self,
        var_id: str,
        engine: TriStateBipartiteATMSEngine,
        current_time: Optional[str],
    ) -> Tuple[Optional[Any], Optional[Any]]:
        """Return (active_assertion, genuine_prior_superseded_assertion_or_None) with boilerplate sanitization."""
        var = engine.variables.get(var_id)
        if var is None:
            return None, None
        base_a = engine.get_base_assertion(var_id, current_time=current_time)
        if base_a is None:
            return None, None
        if is_boilerplate_non_conflict(base_a.summary):
            for a in reversed(var.assertions):
                if (
                    a.assertion_id != base_a.assertion_id
                    and a.env_id == "BASE"
                    and not is_boilerplate_non_conflict(a.summary)
                ):
                    return a, None
            return base_a, None

        prior_base = None
        for a in reversed(var.assertions):
            if (
                a.assertion_id != base_a.assertion_id
                and a.env_id == "BASE"
                and a.superseded_by is not None
                and a.value.strip().lower() != base_a.value.strip().lower()
                and not is_boilerplate_non_conflict(a.summary)
            ):
                prior_base = a
                break
        return base_a, prior_base

    def _collect_candidate_pairs(
        self,
        *,
        var_ids: Sequence[str],
        engine: TriStateBipartiteATMSEngine,
        current_time: Optional[str],
    ) -> List[Tuple[str, str, Optional[PotentialConflictEdge]]]:
        """Identify candidate (old_var_id, new_var_id, edge_or_None) pairs ordered by router rank."""
        max_pairs = max(1, self.v5_config.tristate.max_readtime_verify_pairs)
        pairs: List[Tuple[str, str, Optional[PotentialConflictEdge]]] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        # Trigger A: Explicit write-time PotentialConflictEdges incident to selected variables
        edges = engine.get_potential_conflicts_for_vars(var_ids, current_time=current_time)
        for edge in edges:
            key = (edge.old_var_id, edge.new_var_id)
            if key not in seen_pairs:
                seen_pairs.add(key)
                pairs.append((edge.old_var_id, edge.new_var_id, edge))
                if len(pairs) >= max_pairs:
                    return pairs

        # Trigger B: Cross-date active variable pairs prioritized by router relevance rank
        if self.v5_config.tristate.enable_cross_date_tension_trigger and len(var_ids) >= 2:
            active_dated: List[Tuple[int, str, str, str]] = []  # (router_rank, sort_ts, iso_date, var_id)
            for rank_idx, vid in enumerate(var_ids):
                if vid not in engine.variables:
                    continue
                if engine._is_already_superseded(vid, current_time=current_time):
                    continue
                eff_a, prior_a = self._effective_var_assertion(vid, engine, current_time)
                if eff_a is None or prior_a is not None:
                    continue
                iso_d = normalize_iso_date(eff_a.timestamp or "")
                sort_ts = normalize_sortable_timestamp(eff_a.timestamp or "")
                if iso_d:
                    active_dated.append((rank_idx, sort_ts, iso_d, vid))

            ranked_cross_pairs: List[Tuple[int, int, str, str]] = []
            for i in range(len(active_dated)):
                r_i, ts_i, d_i, v_i = active_dated[i]
                for j in range(i + 1, len(active_dated)):
                    r_j, ts_j, d_j, v_j = active_dated[j]
                    if d_i == d_j:
                        continue
                    if ts_i <= ts_j:
                        old_vid, new_vid = v_i, v_j
                    else:
                        old_vid, new_vid = v_j, v_i
                    ranked_cross_pairs.append((r_i + r_j, max(r_i, r_j), old_vid, new_vid))

            ranked_cross_pairs.sort(key=lambda t: (t[0], t[1]))
            for _, _, old_vid, new_vid in ranked_cross_pairs:
                key = (old_vid, new_vid)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    pairs.append((old_vid, new_vid, None))
                    if len(pairs) >= max_pairs:
                        return pairs
        return pairs

    def _run_unified_readtime_auditor(
        self,
        *,
        query_text: str,
        inspect_vids: Sequence[str],
        candidate_pairs: Sequence[Tuple[str, str, Optional[PotentialConflictEdge]]],
        ch1_candidate_mems: Sequence[DerivedMemory],
        ch1_candidate_ev: Sequence[Tuple[float, Dict[str, Any]]],
        engine: TriStateBipartiteATMSEngine,
        current_time: Optional[str],
    ) -> Tuple[List[ReadTimeVerificationDecision], Dict[str, Dict[str, Any]]]:
        """Run ONE compact chronological read-time conflict & query-premise audit across Ch2 + Ch1A + Ch1B."""
        v_llm = self.verifier_llm or self.llm
        if v_llm is None:
            return [], {}

        # Build canonical item registry: canonical_id -> {kind, raw_id, iso_date, sort_ts, domain, summary, evidence_ids}
        registry: Dict[str, Dict[str, Any]] = {}
        edge_lookup: Dict[Tuple[str, str], PotentialConflictEdge] = {}

        # 1) Include all routed Channel 2 variables (and endpoints of any write-time soft edges)
        all_vids: List[str] = list(dict.fromkeys(list(inspect_vids) + [p[0] for p in candidate_pairs] + [p[1] for p in candidate_pairs]))
        for vid in all_vids:
            eff_a, _ = self._effective_var_assertion(vid, engine, current_time)
            new_t = engine.get_active_tentative_assertions(vid, current_time=current_time)
            use_a = new_t[0] if new_t else eff_a
            if use_a is None:
                continue
            iso_d = normalize_iso_date(use_a.timestamp or "") or ""
            sort_ts = normalize_sortable_timestamp(use_a.timestamp or "") or ""
            entry = {
                "kind": "V",
                "raw_id": vid,
                "iso_date": iso_d,
                "sort_ts": sort_ts,
                "domain": use_a.constraint_domain,
                "summary": use_a.summary,
                "evidence_ids": list(use_a.source_evidence_ids),
            }
            registry[f"V:{vid}"] = entry

        # 1b) Private newer-state lookahead (Switch F): privately fetch up to N strictly newer
        # active variables sharing a root domain (e.g. `health`, `transport`, `housing`, `education`,
        # `work`, `finance`, `values`) with any routed variable or top semantic similarity to the query.
        # These are NEVER injected into Channel 2 unless the auditor verifies a genuine conflict!
        if self.v5_config.tristate.enable_private_newer_lookahead and registry:
            routed_dates = [e["sort_ts"] for e in registry.values() if e["sort_ts"]]
            earliest_routed_ts = min(routed_dates) if routed_dates else ""
            routed_roots = {
                (e["domain"] or "").split("_")[0].strip().lower()
                for e in registry.values()
                if e.get("domain")
            }
            routed_roots.discard("")
            routed_roots.discard("general")
            q_emb = self.embedder.embed(query_text)
            cand_raw: List[Tuple[int, str, str, Any, str]] = []
            for vid, var in engine.variables.items():
                if f"V:{vid}" in registry:
                    continue
                eff_a, _ = self._effective_var_assertion(vid, engine, current_time)
                if eff_a is None:
                    continue
                s_ts = normalize_sortable_timestamp(eff_a.timestamp or "") or ""
                if earliest_routed_ts and s_ts and s_ts <= earliest_routed_ts:
                    continue
                dom_root = (eff_a.constraint_domain or var.domain or "").split("_")[0].strip().lower()
                same_root = 1 if (dom_root and dom_root in routed_roots) else 0
                cand_raw.append((same_root, s_ts, vid, eff_a, f"{var.var_id}: {eff_a.summary}"))

            lookahead_cands: List[Tuple[int, float, str, str, Any]] = []
            if cand_raw:
                vecs = self.embedder.embed_batch([c[4] for c in cand_raw])
                for (same_root, s_ts, vid, eff_a, _), v_emb in zip(cand_raw, vecs):
                    sim = cosine_similarity(q_emb, v_emb)
                    if same_root or sim >= 0.34:
                        lookahead_cands.append((same_root, sim, s_ts, vid, eff_a))
            lookahead_cands.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
            for _, _, s_ts, vid, eff_a in lookahead_cands[: self.v5_config.tristate.max_private_lookahead_vars]:
                iso_d = normalize_iso_date(eff_a.timestamp or "") or ""
                registry[f"V:{vid}"] = {
                    "kind": "V",
                    "raw_id": vid,
                    "iso_date": iso_d,
                    "sort_ts": s_ts,
                    "domain": eff_a.constraint_domain,
                    "summary": eff_a.summary,
                    "evidence_ids": list(eff_a.source_evidence_ids),
                    "private_lookahead": True,
                }

        # 2) Optionally include top active Channel 1A memories (both overall top-K AND top strictly newer
        # memories post-dating the earliest routed variable so later updates stored in DM are never starved)
        # plus top Channel 1B raw evidence snippets.
        if self.v5_config.tristate.include_ch1_in_verifier_bundle:
            routed_dates_v = [e["sort_ts"] for e in registry.values() if e["sort_ts"] and not e.get("private_lookahead")]
            earliest_v_ts = min(routed_dates_v) if routed_dates_v else ""
            chosen_mems: List[DerivedMemory] = []
            seen_mids: Set[str] = set()
            for mem in list(ch1_candidate_mems)[: self.v5_config.tristate.max_verifier_memories]:
                if mem.effective_validity == MemoryValidity.ACTIVE and mem.memory_id not in seen_mids:
                    chosen_mems.append(mem)
                    seen_mids.add(mem.memory_id)
            if earliest_v_ts:
                newer_added = 0
                for mem in list(ch1_candidate_mems)[self.v5_config.tristate.max_verifier_memories :]:
                    if newer_added >= 3:
                        break
                    if mem.effective_validity != MemoryValidity.ACTIVE or mem.memory_id in seen_mids:
                        continue
                    m_ts = normalize_sortable_timestamp(mem.timestamp or "") or ""
                    if m_ts and m_ts > earliest_v_ts:
                        chosen_mems.append(mem)
                        seen_mids.add(mem.memory_id)
                        newer_added += 1
            for mem in chosen_mems:
                iso_d = normalize_iso_date(mem.timestamp or "") or ""
                sort_ts = normalize_sortable_timestamp(mem.timestamp or "") or ""
                registry[f"M:{mem.memory_id}"] = {
                    "kind": "M",
                    "raw_id": mem.memory_id,
                    "iso_date": iso_d,
                    "sort_ts": sort_ts,
                    "domain": mem.domain,
                    "summary": mem.content[:220],
                    "evidence_ids": list(mem.source_evidence_ids),
                }
            for _score, unit in list(ch1_candidate_ev)[: self.v5_config.tristate.max_verifier_evidence]:
                prov_status, _ = engine.get_evidence_provenance_status(
                    unit["evidence_ids"], current_time=current_time
                )
                if prov_status in {"SUPERSEDED", "SUSPENDED"}:
                    continue
                iso_d = unit.get("iso_date") or normalize_iso_date(unit.get("timestamp") or "") or ""
                sort_ts = normalize_sortable_timestamp(unit.get("timestamp") or iso_d) or ""
                snip = format_exchange_snippet(unit, query_text, max_chars=260)
                registry[f"E:{unit['unit_id']}"] = {
                    "kind": "E",
                    "raw_id": unit["unit_id"],
                    "iso_date": iso_d,
                    "sort_ts": sort_ts,
                    "domain": "evidence",
                    "summary": snip,
                    "evidence_ids": list(unit["evidence_ids"]),
                }

        # Check trigger condition: explicit soft edge OR >=2 distinct dates OR premise-checking query with >=1 dated item
        distinct_dates = {e["iso_date"] for e in registry.values() if e["iso_date"]}
        has_soft_edge = any(p[2] is not None for p in candidate_pairs)
        has_premise_check = bool(_PREMISE_CHECK_PATTERN.search(query_text or ""))
        should_trigger = (
            has_soft_edge
            or len(candidate_pairs) > 0
            or (
                self.v5_config.tristate.enable_cross_date_tension_trigger
                and (len(distinct_dates) >= 2 or (has_premise_check and len(distinct_dates) >= 1))
            )
        )
        if not should_trigger or not registry:
            return [], registry

        # Build chronologically ordered bundle lines
        bundle_items = sorted(registry.items(), key=lambda kv: (kv[1]["sort_ts"], kv[0]))
        bundle_lines = [
            f"- {cid} | date={info['iso_date'] or 'unknown'} | {info['domain']}: {info['summary']}"
            for cid, info in bundle_items
        ]

        # Include explicit candidate pair hints if any
        hint_lines: List[str] = []
        for idx, (old_vid, new_vid, edge) in enumerate(candidate_pairs, start=1):
            if edge is not None:
                edge_lookup[(old_vid, new_vid)] = edge
                hint_lines.append(
                    f"{idx}. OLDER (V:{old_vid}) vs NEWER (V:{new_vid}) | write_hint={edge.conflict_type}: {edge.rationale}"
                )

        user_prompt_parts = [
            f"Current Date: {current_time or 'unknown'}",
            f"User Query: {query_text}",
            "\nChronological Dated Evidence Bundle (oldest -> newest):\n" + "\n".join(bundle_lines),
        ]
        if hint_lines:
            user_prompt_parts.append("\nExplicit Candidate Conflict Hints:\n" + "\n".join(hint_lines))
        user_prompt = "\n".join(user_prompt_parts)

        try:
            resp = v_llm.complete_json(
                system_prompt=READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                tag="layer4_readtime_conflict_verify",
            )
        except Exception:
            return [], registry

        if not isinstance(resp, dict):
            return [], registry
        raw_decs = resp.get("decisions", [])
        if not isinstance(raw_decs, list):
            return [], registry

        # Helper to resolve either prefixed (`V:foo`) or unprefixed (`foo`) IDs back to registry keys
        raw_to_canonical: Dict[str, str] = {}
        for cid, info in registry.items():
            raw_to_canonical[cid] = cid
            raw_to_canonical.setdefault(info["raw_id"], cid)

        parsed: List[ReadTimeVerificationDecision] = []
        seen_out: Set[Tuple[str, str]] = set()
        for item in raw_decs:
            if not isinstance(item, dict):
                continue
            ov_raw = str(item.get("old_var_id", "")).strip()
            nv_raw = str(item.get("new_var_id", "")).strip()
            if not ov_raw or not nv_raw:
                continue

            nv_cid = raw_to_canonical.get(nv_raw)
            if nv_cid is None:
                _, bare_nv = _strip_id_prefix(nv_raw)
                nv_cid = raw_to_canonical.get(bare_nv)
            if nv_cid is None:
                continue

            is_premise = ov_raw.upper() == "QUERY_PREMISE"
            if is_premise:
                ov_cid = "QUERY_PREMISE"
            else:
                ov_cid = raw_to_canonical.get(ov_raw)
                if ov_cid is None:
                    _, bare_ov = _strip_id_prefix(ov_raw)
                    ov_cid = raw_to_canonical.get(bare_ov)
                if ov_cid is None or ov_cid == nv_cid:
                    continue

            raw_v = str(item.get("verdict", "")).strip().upper()
            if raw_v == "SUPERSEDED":
                verdict = ConflictState.SUPERSEDED
            elif raw_v == "POTENTIAL_CONFLICT":
                verdict = ConflictState.POTENTIAL_CONFLICT
            elif raw_v == "ACTIVE":
                verdict = ConflictState.ACTIVE
            else:
                continue

            reason = str(item.get("reason", "")).strip()
            if verdict != ConflictState.ACTIVE and is_boilerplate_non_conflict(reason):
                continue

            # Strict forward temporal arrow guard: an earlier fact may NEVER supersede a later fact!
            if not is_premise and verdict != ConflictState.ACTIVE:
                old_ts = registry[ov_cid]["sort_ts"]
                new_ts = registry[nv_cid]["sort_ts"]
                old_d = registry[ov_cid]["iso_date"]
                new_d = registry[nv_cid]["iso_date"]
                if old_d and new_d and old_ts and new_ts and new_ts <= old_ts:
                    continue

            key = (ov_cid, nv_cid)
            if key in seen_out:
                continue
            seen_out.add(key)

            _, ov_bare = _strip_id_prefix(ov_cid)
            _, nv_bare = _strip_id_prefix(nv_cid)
            edge = edge_lookup.get((ov_bare, nv_bare))
            outdated_sum = str(item.get("outdated_summary", "")).strip()
            current_sum = str(item.get("current_summary", "")).strip()
            dec = ReadTimeVerificationDecision(
                old_var_id=ov_cid if (is_premise or ov_cid.startswith(("M:", "E:"))) else ov_bare,
                new_var_id=nv_cid if nv_cid.startswith(("M:", "E:")) else nv_bare,
                verdict=verdict,
                conflict_type=str(item.get("conflict_type", "")).strip().lower(),
                reason=reason or (f"{outdated_sum} -> {current_sum}" if (outdated_sum or current_sum) else ""),
                source_edge_id=edge.edge_id if edge is not None else None,
            )
            # Attach optional concise summaries for clean Channel 2 rendering
            setattr(dec, "_outdated_summary", outdated_sum)
            setattr(dec, "_current_summary", current_sum)
            setattr(dec, "_ov_cid", ov_cid)
            setattr(dec, "_nv_cid", nv_cid)
            parsed.append(dec)

            if edge is not None and self.v5_config.tristate.persist_verified_supersession:
                engine.resolve_potential_conflict(
                    edge.edge_id,
                    verdict=verdict,
                    summary=dec.reason or edge.rationale,
                    session_time=current_time or "",
                    persist=True,
                )
        return parsed, registry

    def build_readout(
        self,
        *,
        query_text: str,
        evidence_store: AppendOnlyEvidenceStore,
        atms_engine: TriStateBipartiteATMSEngine,
        current_time: Optional[str] = None,
    ) -> ReadoutPacket:
        # Strict fallback to frozen v4.1 readout if verifier disabled AND no active soft edges exist
        if (
            not self.v5_config.tristate.enable_readtime_verifier
            and not atms_engine.potential_conflicts
        ):
            self.last_verification_trace = {"triggered": False, "candidate_pairs": 0, "decisions": []}
            return super().build_readout(
                query_text=query_text,
                evidence_store=evidence_store,
                atms_engine=atms_engine,
                current_time=current_time,
            )

        if current_time:
            atms_engine.refresh_all_for_time(current_time)

        budget = self.config.budget
        cpt = budget.chars_per_token_estimate
        intent_mode, routed_domains = self.classify_intent_and_domains(query_text)

        # ------------------------------------------------------------------
        # Step 1: Retrieve Channel 1A/1B candidates upfront so the unified
        # read-time auditor can inspect dated Ch2 + Ch1A + Ch1B together.
        # ------------------------------------------------------------------
        q_emb = self.embedder.embed(query_text)
        scored_mems: List[Tuple[float, DerivedMemory]] = []
        for mem in atms_engine.memories.values():
            if mem.embedding is None:
                mem.embedding = self.embedder.embed(mem.content)
            sim = cosine_similarity(q_emb, mem.embedding)
            scored_mems.append((sim, mem))
        scored_mems.sort(key=lambda item: (-item[0], item[1].memory_id))
        top_active_mems = [m for _, m in scored_mems if m.effective_validity == MemoryValidity.ACTIVE][:18]

        ev_hits_all = evidence_store.search_hybrid_exchanges(
            query_text,
            embedder=self.embedder,
            top_k=budget.history_top_k,
            min_dense_sim=self.config.channel1_min_evidence_dense_sim,
        )

        # ------------------------------------------------------------------
        # Step 2: Channel 2 Routing + Unified Read-Time Conflict Auditing
        # ------------------------------------------------------------------
        ledger_lines: List[str] = []
        ch2_tokens = 0
        verified_superseded_by_old: Dict[str, ReadTimeVerificationDecision] = {}
        kept_potential_by_old: Dict[str, ReadTimeVerificationDecision] = {}
        premise_challenges: List[ReadTimeVerificationDecision] = []
        decisions: List[ReadTimeVerificationDecision] = []
        candidate_pairs: List[Tuple[str, str, Optional[PotentialConflictEdge]]] = []
        registry: Dict[str, Dict[str, Any]] = {}
        auditor_triggered = False

        if not self.config.ablation.disable_constraint_ledger:
            routed_var_ids = self._route_governing_variables(
                query_text=query_text,
                atms_engine=atms_engine,
                current_time=current_time,
                max_select=min(10, budget.max_ledger_entries),
            )
            if routed_var_ids is not None:
                inspect_vids = list(routed_var_ids)
            else:
                inspect_vids = [
                    v.var_id
                    for v in atms_engine.variables.values()
                    if atms_engine.get_base_assertion(v.var_id, current_time=current_time) is not None
                ][: budget.max_ledger_entries]

            candidate_pairs = self._collect_candidate_pairs(
                var_ids=inspect_vids,
                engine=atms_engine,
                current_time=current_time,
            )

            if (
                self.v5_config.tristate.enable_readtime_verifier
                and self.llm is not None
                and intent_mode != "historical_recall"
                and not _PAST_COUNT_OR_TRIVIA_PATTERN.search(query_text or "")
            ):
                decisions, registry = self._run_unified_readtime_auditor(
                    query_text=query_text,
                    inspect_vids=inspect_vids,
                    candidate_pairs=candidate_pairs,
                    ch1_candidate_mems=top_active_mems,
                    ch1_candidate_ev=ev_hits_all,
                    engine=atms_engine,
                    current_time=current_time,
                )
                # Distinguish whether LLM call actually ran
                distinct_dates = {e["iso_date"] for e in registry.values() if e["iso_date"]}
                has_soft = any(p[2] is not None for p in candidate_pairs)
                has_pc = bool(_PREMISE_CHECK_PATTERN.search(query_text or ""))
                auditor_triggered = bool(
                    registry
                    and (
                        has_soft
                        or len(candidate_pairs) > 0
                        or (
                            self.v5_config.tristate.enable_cross_date_tension_trigger
                            and (len(distinct_dates) >= 2 or (has_pc and len(distinct_dates) >= 1))
                        )
                    )
                )

                # Collect all newer IDs that act as superseding evidence so we NEVER downgrade them
                superseding_new_ids: Set[str] = {
                    d.new_var_id for d in decisions if d.verdict == ConflictState.SUPERSEDED
                }
                for dec in decisions:
                    if dec.old_var_id == "QUERY_PREMISE":
                        if dec.verdict == ConflictState.SUPERSEDED:
                            premise_challenges.append(dec)
                    elif dec.verdict == ConflictState.SUPERSEDED:
                        verified_superseded_by_old[dec.old_var_id] = dec
                    elif dec.verdict == ConflictState.POTENTIAL_CONFLICT:
                        # Non-corrupting invariant: never demote a newer superseding constraint
                        if dec.old_var_id not in superseding_new_ids and dec.old_var_id not in verified_superseded_by_old:
                            kept_potential_by_old.setdefault(dec.old_var_id, dec)

            # Fallback if verifier returned nothing/failed while explicit write-time soft edges exist
            if not decisions and candidate_pairs:
                for old_vid, new_vid, edge in candidate_pairs:
                    if edge is not None and old_vid not in verified_superseded_by_old:
                        kept_potential_by_old.setdefault(
                            old_vid,
                            ReadTimeVerificationDecision(
                                old_var_id=old_vid,
                                new_var_id=new_vid,
                                verdict=ConflictState.POTENTIAL_CONFLICT,
                                conflict_type=edge.conflict_type,
                                reason=edge.rationale,
                                source_edge_id=edge.edge_id,
                            ),
                        )

            def _resolve_info(id_str: str) -> Tuple[str, str, str]:
                """Return (iso_date, domain, summary) for any V/M/E/bare id."""
                if id_str in registry:
                    e = registry[id_str]
                    return e["iso_date"] or "earlier", e["domain"], e["summary"]
                if f"V:{id_str}" in registry:
                    e = registry[f"V:{id_str}"]
                    return e["iso_date"] or "earlier", e["domain"], e["summary"]
                eff_a, _ = self._effective_var_assertion(id_str, atms_engine, current_time)
                if eff_a is not None:
                    return (
                        normalize_iso_date(eff_a.timestamp or "") or "earlier",
                        eff_a.constraint_domain,
                        eff_a.summary,
                    )
                return "", "general", id_str

            # --- Render Channel 2 lines (verified supersessions & premise alerts pinned FIRST!) ---
            emitted_old_vids: Set[str] = set()
            for dec in premise_challenges[:2]:
                new_d, new_dom, new_sum = _resolve_info(dec.new_var_id)
                out_s = getattr(dec, "_outdated_summary", "") or "Query's assumed earlier premise"
                cur_s = getattr(dec, "_current_summary", "") or new_sum
                line = (
                    f"[SUPERSEDED (verified) | -> {new_d or 'recent'}] [{new_dom}] "
                    f"OUTDATED PREMISE: {out_s}  ==>  CURRENT: {cur_s}"
                )
                cost = estimate_tokens(line, cpt)
                if ch2_tokens + cost <= budget.max_ledger_token_budget:
                    ledger_lines.append(line)
                    ch2_tokens += cost

            for old_id, dec in verified_superseded_by_old.items():
                old_d, old_dom, old_sum = _resolve_info(old_id)
                new_d, _, new_sum = _resolve_info(dec.new_var_id)
                out_s = getattr(dec, "_outdated_summary", "") or old_sum
                cur_s = getattr(dec, "_current_summary", "") or new_sum
                sline = (
                    f"[SUPERSEDED (verified) | {old_d or 'earlier'} -> {new_d or 'recent'}] [{old_dom}] "
                    f"OUTDATED: {out_s}  ==>  CURRENT: {cur_s}"
                )
                cost = estimate_tokens(sline, cpt)
                if ch2_tokens + cost <= budget.max_ledger_token_budget:
                    ledger_lines.append(sline)
                    ch2_tokens += cost
                    _, bare_old = _strip_id_prefix(old_id)
                    emitted_old_vids.add(bare_old)

            pc_emitted = 0
            for old_id, dec in kept_potential_by_old.items():
                if pc_emitted >= self.v5_config.tristate.max_potential_conflict_lines:
                    break
                _, bare_old = _strip_id_prefix(old_id)
                if bare_old in emitted_old_vids:
                    continue
                old_d, old_dom, old_sum = _resolve_info(old_id)
                new_d, _, new_sum = _resolve_info(dec.new_var_id)
                out_s = getattr(dec, "_outdated_summary", "") or old_sum
                cur_s = getattr(dec, "_current_summary", "") or new_sum
                pline = (
                    f"[POTENTIAL_CONFLICT | CHECK BEFORE USING | {old_d or 'earlier'} vs {new_d or 'recent'}] [{old_dom}] "
                    f"EARLIER: {out_s}  <->  NEWER: {cur_s}"
                )
                cost = estimate_tokens(pline, cpt)
                if ch2_tokens + cost <= budget.max_ledger_token_budget:
                    ledger_lines.append(pline)
                    ch2_tokens += cost
                    emitted_old_vids.add(bare_old)
                    pc_emitted += 1

            if routed_var_ids is not None:
                for vid in routed_var_ids:
                    if vid in emitted_old_vids:
                        continue
                    var = atms_engine.variables.get(vid)
                    if var is None:
                        continue
                    eff_a, prior_base = self._effective_var_assertion(vid, atms_engine, current_time)
                    tent_list = atms_engine.get_active_tentative_assertions(vid, current_time=current_time)

                    if eff_a is not None and prior_base is not None:
                        old_ts = normalize_iso_date(prior_base.timestamp) or "earlier"
                        new_ts = normalize_iso_date(eff_a.timestamp) or "recent"
                        sline = (
                            f"[SUPERSEDED | {old_ts} -> {new_ts}] [{var.domain}] "
                            f"OUTDATED: {prior_base.summary}  ==>  CURRENT: {eff_a.summary}"
                        )
                        cost = estimate_tokens(sline, cpt)
                        if ch2_tokens + cost <= budget.max_ledger_token_budget:
                            ledger_lines.append(sline)
                            ch2_tokens += cost
                            continue

                    if eff_a is not None:
                        ts_str = f" | {normalize_iso_date(eff_a.timestamp) or eff_a.timestamp}" if eff_a.timestamp else ""
                        line = f"[ACTIVE]{ts_str} [{eff_a.constraint_domain}] {eff_a.summary}"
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
                for sline in atms_engine.project_superseded_transitions(current_time=current_time, max_entries=5):
                    if is_boilerplate_non_conflict(sline):
                        continue
                    cost = estimate_tokens(sline, cpt)
                    if ch2_tokens + cost <= budget.max_ledger_token_budget:
                        ledger_lines.append(sline)
                        ch2_tokens += cost

                ledger_entries = atms_engine.project_active_constraint_ledger(
                    current_time=current_time,
                    domains=None,
                    max_entries=budget.max_ledger_entries,
                )
                for entry in ledger_entries:
                    if entry.var_id in emitted_old_vids:
                        continue
                    line = entry.format_line()
                    cost = estimate_tokens(line, cpt)
                    if ch2_tokens + cost <= budget.max_ledger_token_budget:
                        ledger_lines.append(line)
                        ch2_tokens += cost

        # Record verification telemetry
        self.last_verification_trace = {
            "triggered": auditor_triggered,
            "candidate_pairs": len(candidate_pairs),
            "bundle_items": len(registry),
            "verified_superseded_count": len(verified_superseded_by_old) + len(premise_challenges),
            "premise_challenges_count": len(premise_challenges),
            "kept_potential_count": len(kept_potential_by_old),
            "dismissed_active_count": sum(1 for d in decisions if d.verdict == ConflictState.ACTIVE),
            "decisions": [
                {
                    "old_var_id": d.old_var_id,
                    "new_var_id": d.new_var_id,
                    "verdict": d.verdict.value,
                    "conflict_type": d.conflict_type,
                    "reason": d.reason,
                    "source_edge_id": d.source_edge_id,
                }
                for d in decisions
            ],
        }

        # Collect memory IDs and evidence IDs linked to read-time verified SUPERSEDED items
        verified_blocked_mids: Set[str] = set()
        verified_superseded_eids: Set[str] = set()
        verified_superseded_unit_ids: Set[str] = set()
        for old_id in verified_superseded_by_old:
            kind, bare = _strip_id_prefix(old_id)
            if kind == "M":
                verified_blocked_mids.add(bare)
                mem_obj = atms_engine.memories.get(bare)
                if mem_obj is not None:
                    verified_superseded_eids.update(mem_obj.source_evidence_ids)
            elif kind == "E":
                verified_superseded_unit_ids.add(bare)
                if old_id in registry:
                    verified_superseded_eids.update(registry[old_id].get("evidence_ids", []))
            else:
                var = atms_engine.variables.get(bare)
                if var is not None:
                    for mid in var.subscriber_memory_ids:
                        verified_blocked_mids.add(mid)
                    eff_a, _ = self._effective_var_assertion(bare, atms_engine, current_time)
                    if eff_a is not None:
                        verified_superseded_eids.update(eff_a.source_evidence_ids)

        # ------------------------------------------------------------------
        # Step 3: Channel 1 Equal-Budget Memories & Provenance-Tagged Evidence
        # ------------------------------------------------------------------
        remaining_budget = max(100, budget.total_readout_token_budget - ch2_tokens - 90)
        effective_ev_cap = min(6, budget.history_top_k) if len(ledger_lines) >= 3 else budget.history_top_k
        ev_hits = ev_hits_all[:effective_ev_cap]

        ch1a_budget = min(int(remaining_budget * 0.40), 480) if ev_hits else remaining_budget
        active_mems: List[Dict[str, Any]] = []
        blocked_mems: List[Dict[str, Any]] = []
        ch1_tokens = 0
        min_mem_sim = 0.0 if len(atms_engine.memories) <= 5 else self.config.channel1_min_memory_sim

        for sim, mem in scored_mems[: budget.channel1_top_k * 3]:
            is_verified_blocked = mem.memory_id in verified_blocked_mids
            if mem.effective_validity == MemoryValidity.ACTIVE and not is_verified_blocked:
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
                if is_verified_blocked:
                    status_lbl = "SUSPENDED (verified read-time conflict)"
                    status_val = "verified_suspended"
                elif mem.effective_validity == MemoryValidity.TENTATIVELY_SUSPENDED:
                    status_lbl = f"TENTATIVELY_SUSPENDED by {','.join(mem.suspended_by_envs)}"
                    status_val = mem.effective_validity.value
                else:
                    status_lbl = f"SUSPENDED (violated: {','.join(mem.violated_in_base)})"
                    status_val = mem.effective_validity.value
                line = f"- [{status_lbl} | DO NOT USE AS CURRENT FACT] {mem.content}"
                cost = estimate_tokens(line, cpt)
                if ch1_tokens + cost <= ch1a_budget:
                    blocked_mems.append(
                        {
                            "memory_id": mem.memory_id,
                            "score": round(sim, 4),
                            "status": status_val,
                            "line": line,
                            "content": mem.content,
                        }
                    )
                    ch1_tokens += cost

        historical_ev: List[Dict[str, Any]] = []
        snippet_chars = getattr(budget, "evidence_snippet_chars", 520)
        for score, unit in ev_hits:
            prov_status, prov_reason = atms_engine.get_evidence_provenance_status(
                unit["evidence_ids"], current_time=current_time
            )
            if prov_status == "ACTIVE" and (
                unit["unit_id"] in verified_superseded_unit_ids
                or (verified_superseded_eids & set(unit["evidence_ids"]))
            ):
                prov_status, prov_reason = "SUPERSEDED", "verified at readout"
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

        sections: List[str] = []
        if ledger_lines:
            sections.append(
                "### [CHANNEL 2: ACTIVE GOVERNING WORLD CONSTRAINTS — MUST OBEY IN DECISIONS]\n"
                + "\n".join(ledger_lines)
            )
        if active_mems:
            sections.append(
                "### [CHANNEL 1: RELEVANT VALID MEMORIES]\n" + "\n".join(m["line"] for m in active_mems)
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
        max_chars = int(budget.total_readout_token_budget * cpt)
        if len(rendered) > max_chars:
            rendered = rendered[: max(0, max_chars - 3)] + "..."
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
