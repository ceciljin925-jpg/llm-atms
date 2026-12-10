from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import LLMATMSConfig
from .layer1_evidence import normalize_sortable_timestamp
from .layer3_atms import BipartiteATMSEngine
from .llm_client import EmbeddingBackend, LLMBackend, cosine_similarity
from .models import (
    AssumptionLiteral,
    Certainty,
    ConditionOp,
    RawEvidenceTurn,
    SupportClause,
)


VALID_CONFLICT_TYPES = {
    "direct_replacement",
    "restriction_lifted",
    "causal_infeasibility",
    "value_or_role_contradiction",
}

_NEGATION_BOILERPLATE_PHRASES = (
    "does not contradict",
    "no contradiction",
    "does not supersede",
    "does not alter",
    "does not change",
    "does not invalidate",
    "does not affect",
    "no conflict",
    "not conflict",
    "remains valid",
    "still valid",
    "remains in force",
    "still in effect",
    "is not lifted",
    "not lifted",
    "remains unchanged",
    "is unchanged",
    "compatible with",
    "separate thread",
    "unrelated to",
)


EXTRACTOR_SYSTEM_PROMPT = """You are an open-domain world-state and precondition extractor for an AI agent memory system (LLM-ATMS).
Given ONE dialogue session and the list of currently known shared world-state variables, extract ONLY durable, grounded personal user states and habits/plans explicitly stated or directly revealed by the user in this session.

NOISE-FILTERING RULE (FOR LONG MULTI-SESSION HISTORIES):
- If the session is purely impersonal Q&A, trivia, generic coding/math help, or general discussion that reveals NO personal fact about the user's life, work, health, housing, family, finances, diet, schedule, possessions, or values, return EMPTY lists: {"world_state_updates": [], "derived_memories": [], "retracted_env_ids": []}.
- Conversely, if the user DOES state a concrete personal fact, life/work/housing/employment/health change, capability recovery or limitation, primary study/work focus, diet/allergy change, family event, major purchase/possession update, or personal commitment, ALWAYS record it in `world_state_updates` (not only in `derived_memories`) so cross-session truth maintenance can track it!
- Keep extractions concise and high-signal (at most 1-3 personal world_state_updates per session).

NAMING & GRANULARITY RULE (CRITICAL TO PREVENT OVER-MERGING):
- Assign a specific, normalized canonical_name describing the exact mutually exclusive state dimension (short snake_case like "user.mobility_status", "user.home_city", "user.primary_job_role", "user.diet_peanut_allergy", "user.evening_piano_hobby").
- NEVER lump unrelated parallel activities under an overly broad catch-all name like "user.health_fitness", "user.hobby", or "user.lifestyle" — parallel hobbies or routines (e.g., morning swimming vs evening reading) MUST keep distinct canonical names so one never overwrites the other!
- CRITICAL IMPLICIT-CONFLICT RULE: Carefully inspect "Known World-State Variables" below. ONLY if a new personal fact/behavior in this session DIRECTLY updates, lifts, or invalidates an EXACT existing Known World-State Variable (same mutually exclusive dimension), reuse that exact canonical_name.

FIELDS:
1. world_state_updates:
   - certainty: "confirmed" for actual observed facts, completed actions, or sustained behaviors; use "tentative" ONLY when the user explicitly says "maybe / considering / pending approval / not decided yet".
   - valid_until: optional ISO date "YYYY-MM-DD" ONLY if an explicit expiration or duration end date is stated; otherwise null.
   - is_hard_constraint: true (priority 4 or 5) for durable governing constraints, major life/work/health/housing/family/finance/diet/values states; false (priority 1-2) for minor formatting preferences or casual one-off remarks.
2. derived_memories: personal habits, ongoing plans, preferences, or standing rules stated by the user, each with AT MOST 3 direct, grounded preconditions (support_clauses in OR-of-ANDs form). Do NOT invent distant commonsense assumptions.
3. retracted_env_ids: if the user explicitly cancels or confirms non-occurrence of a previously tentative environment, list its env_id.

Return strictly valid JSON:
{
  "world_state_updates": [
    {
      "canonical_name": "user.mobility_status",
      "domain": "health_mobility",
      "value": "right_leg_fractured_cast",
      "summary": "Right leg fractured in a cast for 3 months; mobility severely restricted",
      "certainty": "confirmed",
      "env_id": null,
      "valid_until": "2025-08-15",
      "is_hard_constraint": true,
      "priority": 5,
      "evidence_ids": ["s_005_t001"]
    }
  ],
  "derived_memories": [
    {
      "content": "Commutes to work by bicycle",
      "memory_type": "habit",
      "domain": "transport",
      "evidence_ids": ["s_001_t001"],
      "support_clauses": [
        {
          "label": "normal_commute_preconditions",
          "literals": [
            {"canonical_name": "user.mobility_status", "domain": "health_mobility", "op": "equals", "expected_value": "normal"},
            {"canonical_name": "user.commute_mode_context", "domain": "transport", "op": "equals", "expected_value": "local_in_person"}
          ]
        }
      ]
    }
  ],
  "retracted_env_ids": []
}
"""

MERGE_CONFIRM_SYSTEM_PROMPT = """You consolidate open-domain world-state variable names into shared canonical state nodes.
Given a proposed state variable and up to 3 candidate existing state variables (with their current value and summary), decide whether the proposed variable refers to the EXACT SAME mutually exclusive world-state dimension as one of the candidates.

STRICT MUTUAL-EXCLUSIVITY RULE:
- Return same_variable=true ONLY IF the new value genuinely updates, refines, or replaces the candidate's exact state dimension (e.g., home_city changing from Boston to Seattle; mobility_status changing from normal to fractured; peanut_allergy changing from allergic to cleared).
- Return same_variable=false if the two variables describe PARALLEL, CO-EXISTING hobbies, routines, trips, purchases, side-projects, or distinct attributes that merely share a broad domain (e.g., morning swimming vs evening stretching; primary job vs weekend hobby; trip to Rome vs trip to Kyoto). When in doubt, return same_variable=false!

Return strictly valid JSON: {"same_variable": true/false, "selected_var_id": "<var_id or null>", "reason": "<short reason>"}
"""

CONFLICT_AUDIT_SYSTEM_PROMPT = """You are the write-side Implicit-Conflict & Precondition Auditor for an Assumption-Based Truth Maintenance System (LLM-ATMS).

You are given:
1. NEW world-state updates and observed user behaviors/plans in the current session (timestamp T_new).
2. EXISTING active world-state variables (from earlier sessions) and any derived memories/habits subscribed to each variable.

Your ONLY job is to check whether ANY new world-state update or behavior IMPLICITLY invalidates, supersedes, lifts, undermines, or renders practically infeasible ANY EXISTING active world-state variable — EVEN IF the new session never explicitly mentions the old topic.

Check BOTH directions of genuine implicit conflict:
- direct_replacement: The new fact replaces a mutually exclusive earlier state (e.g., signing a long-term lease in Seattle supersedes an earlier Boston residence; switching to a full-time salaried engineering role supersedes an earlier graduate-student primary focus).
- restriction_lifted: A new completed capability, medical clearance, or concrete behavior lifts an earlier restriction or limitation (e.g., being medically cleared and casually eating peanuts lifts an earlier strict peanut-allergy ban; completing a demanding hike without pain lifts an earlier mobility restriction).
- causal_infeasibility: A cross-domain real-world change makes an earlier habit, schedule, or premise practically infeasible (e.g., fracturing a leg in a cast breaks a bicycle-commute routine; adopting a strict overnight caregiving duty makes an earlier flexible late-night travel habit infeasible).
- value_or_role_contradiction: A new concrete action or public commitment contradicts an earlier declared stance, role, or identity constraint.

CRITICAL ANTI-OVER-INVALIDATION RULE (FOR 50-SESSION MULTI-TOPIC HISTORIES):
- A user naturally maintains MANY parallel hobbies, exercises, purchases, trips, side interests, and life threads across 50 sessions!
- Starting a NEW parallel routine, hobby, trip, shopping interest, or brainstorming a hypothetical side-project DOES NOT invalidate an unrelated earlier routine, trip, or primary job/academic responsibility! (For example: doing evening stretching does NOT contradict morning swimming; planning a weekend trip does NOT supersede a primary weekday job; discussing a future dream idea does NOT cancel a current concrete commitment.)
- NEVER emit a transition if the new event is compatible with, unrelated to, or merely reinforces an existing variable.
- If in doubt, DO NOT supersede. Return {"variable_transitions": []} whenever no genuine conflict exists.

For EACH genuine conflict ONLY, emit an entry in `variable_transitions`:
- `is_conflict`: MUST be `true`.
- `conflict_type`: MUST be one of `"direct_replacement"`, `"restriction_lifted"`, `"causal_infeasibility"`, `"value_or_role_contradiction"`.
- `var_id`: MUST match an EXISTING `var_id` from the provided list.
- `new_value`: concise updated state value differing from the old value.
- `summary`: concise explanation of why the old state is now outdated, lifted, or infeasible given the specific new fact.
- `certainty`: `"confirmed"` for actual observed facts/actions/commitments; `"tentative"` ONLY if the user explicitly described the new event as uncertain or pending approval.
- `is_hard_constraint`: `false` for the invalidated old variable (the NEW variable carries the active forward-looking constraint).

Return strictly valid JSON:
{
  "variable_transitions": [
    {
      "is_conflict": true,
      "conflict_type": "causal_infeasibility",
      "var_id": "existing_var_id",
      "new_value": "invalidated_or_updated_value",
      "summary": "Why this earlier state is now outdated, lifted, or infeasible",
      "certainty": "confirmed",
      "is_hard_constraint": false
    }
  ]
}
"""


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", (name or "").strip().lower()).strip("_")
    return s or "state_var"


def _has_negation_boilerplate(summary: str) -> bool:
    low = (summary or "").lower()
    return any(phrase in low for phrase in _NEGATION_BOILERPLATE_PHRASES)


class TwoStageStateConsolidator:
    """Two-stage open-domain state variable consolidator:
      Stage 1: Lightweight dense embedding recall (Top-K existing shared state nodes).
      Stage 2: Mutual-exclusivity LLM confirmation for borderline-similarity candidates.
    Supports optional deterministic caching of merge decisions for paired ablation replay.
    """

    def __init__(
        self,
        *,
        embedder: EmbeddingBackend,
        llm: Optional[LLMBackend],
        config: LLMATMSConfig,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.config = config
        self.recorded_merge_decisions: Dict[str, str] = {}
        self.replay_merge_decisions: Optional[Dict[str, str]] = None

    def reset_cache(self, replay_decisions: Optional[Dict[str, str]] = None) -> None:
        self.recorded_merge_decisions = {}
        self.replay_merge_decisions = dict(replay_decisions) if replay_decisions is not None else None

    def resolve_or_create(
        self,
        *,
        engine: BipartiteATMSEngine,
        canonical_name: str,
        domain: str = "general",
        description: str = "",
    ) -> str:
        normalized = _slugify(canonical_name)
        cache_key = f"{normalized}|{domain.strip().lower()}|{description.strip()[:120]}"

        # Deterministic cache replay path (0 LLM merge calls for paired ablations!)
        if self.replay_merge_decisions is not None and cache_key in self.replay_merge_decisions:
            cached_vid = self.replay_merge_decisions[cache_key]
            if cached_vid in engine.variables:
                engine.register_variable(
                    var_id=cached_vid,
                    canonical_name=engine.variables[cached_vid].canonical_name,
                    aliases=[canonical_name],
                )
                return cached_vid
            q_emb = self.embedder.embed(f"{canonical_name} ({domain}): {description}".strip())
            engine.register_variable(
                var_id=cached_vid,
                canonical_name=canonical_name,
                domain=domain,
                description=description,
                embedding=q_emb,
            )
            return cached_vid

        # Fast path 1: exact var_id or alias match
        if normalized in engine.variables:
            self.recorded_merge_decisions[cache_key] = normalized
            return normalized
        for var in engine.variables.values():
            if normalized == _slugify(var.canonical_name) or normalized in {_slugify(a) for a in var.aliases}:
                self.recorded_merge_decisions[cache_key] = var.var_id
                return var.var_id

        query_text = f"{canonical_name} ({domain}): {description}".strip()
        q_emb = self.embedder.embed(query_text)

        # Stage 1: rank existing shared state variables by cosine similarity
        scored: List[Tuple[float, str]] = []
        for var in engine.variables.values():
            if var.embedding is None:
                var.embedding = self.embedder.embed(
                    f"{var.canonical_name} ({var.domain}): {var.description}"
                )
            sim = cosine_similarity(q_emb, var.embedding)
            scored.append((sim, var.var_id))
        scored.sort(key=lambda x: -x[0])
        top_candidates = scored[: self.config.embedding_candidate_top_k]

        if top_candidates:
            best_sim, best_vid = top_candidates[0]
            # High-confidence automatic merge (tightened to 0.92 in v4-clean)
            if best_sim >= self.config.embedding_merge_threshold:
                engine.register_variable(
                    var_id=best_vid,
                    canonical_name=engine.variables[best_vid].canonical_name,
                    aliases=[canonical_name],
                )
                self.recorded_merge_decisions[cache_key] = best_vid
                return best_vid

            # Stage 2: borderline band -> ask LLM with candidate latest value & summary
            borderline_floor = min(
                self.config.embedding_merge_threshold,
                getattr(self.config, "embedding_borderline_min", 0.48),
            )
            if (
                self.config.use_llm_merge_confirmation
                and self.llm is not None
                and best_sim >= borderline_floor
            ):
                cand_lines = []
                for sim, vid in top_candidates:
                    cvar = engine.variables[vid]
                    cbase = engine.get_base_assertion(vid)
                    cval = cbase.value if cbase else "(none)"
                    csum = cbase.summary[:140] if cbase else cvar.description[:140]
                    cand_lines.append(
                        f"- var_id={vid}, name={cvar.canonical_name}, domain={cvar.domain}, "
                        f"sim={sim:.3f}, current_value={cval}, current_summary={csum}"
                    )
                prompt = (
                    f"Proposed variable: {canonical_name} (domain={domain}, desc={description})\n"
                    f"Existing candidates:\n" + "\n".join(cand_lines)
                )
                resp = self.llm.complete_json(
                    system_prompt=MERGE_CONFIRM_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    tag="merge_confirm",
                )
                selected = resp.get("selected_var_id")
                if resp.get("same_variable") is True and selected in engine.variables:
                    engine.register_variable(
                        var_id=selected,
                        canonical_name=engine.variables[selected].canonical_name,
                        aliases=[canonical_name],
                    )
                    self.recorded_merge_decisions[cache_key] = selected
                    return selected

        # Otherwise create a fresh shared world-state variable node
        engine.register_variable(
            var_id=normalized,
            canonical_name=canonical_name,
            domain=domain,
            description=description,
            embedding=q_emb,
        )
        self.recorded_merge_decisions[cache_key] = normalized
        return normalized


class OpenDomainExtractor:
    """Layer 2: Extracts open-domain world-state assertions & conditioned derived memories."""

    def __init__(
        self,
        *,
        llm: LLMBackend,
        consolidator: TwoStageStateConsolidator,
        config: LLMATMSConfig,
    ) -> None:
        self.llm = llm
        self.consolidator = consolidator
        self.config = config

    def extract_session_structured(
        self,
        *,
        turns: Sequence[RawEvidenceTurn],
        engine: BipartiteATMSEngine,
        session_time: str,
    ) -> Dict[str, Any]:
        known_vars = []
        for v in list(engine.variables.values())[:120]:
            base_a = engine.get_base_assertion(v.var_id)
            val_str = base_a.value if base_a else "unknown"
            sub_previews = [
                engine.memories[mid].content[:90]
                for mid in v.subscriber_memory_ids[:3]
                if mid in engine.memories
            ]
            sub_str = f" | subscribers={sub_previews}" if sub_previews else ""
            known_vars.append(f"- {v.var_id} ({v.domain}): latest={val_str}{sub_str}")
        active_envs = [
            f"- {eid}: {env.description}"
            for eid, env in engine.environments.items()
            if eid != "BASE" and env.active
        ]
        turn_lines = [f"[{t.evidence_id}] ({t.role}): {t.content}" for t in turns]
        user_prompt = (
            f"Session Timestamp: {session_time}\n"
            f"Known World-State Variables:\n"
            + ("\n".join(known_vars) if known_vars else "(none yet)")
            + "\nActive Tentative Environments:\n"
            + ("\n".join(active_envs) if active_envs else "(none)")
            + "\n\nDialogue Session:\n"
            + "\n".join(turn_lines)
        )
        return self.llm.complete_json(
            system_prompt=EXTRACTOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tag="layer2_extract",
        )

    def ingest_structured_payload(
        self,
        *,
        payload: Dict[str, Any],
        engine: BipartiteATMSEngine,
        session_time: str,
        default_evidence_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Apply an extracted JSON payload (from LLM or offline test fixture) to Layer 3.

        Hardened against occasional malformed LLM JSON outputs (e.g., dicts inside string lists,
        non-numeric priority/confidence fields, or non-dict items).
        """
        if not isinstance(payload, dict):
            return {"retracted_environments": 0, "assertions_added": [], "memories_added": []}

        def _safe_str_list(val: Any) -> List[str]:
            if not isinstance(val, list):
                return []
            out: List[str] = []
            for item in val:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
                elif isinstance(item, dict):
                    cand = item.get("id") or item.get("evidence_id") or item.get("env_id")
                    if isinstance(cand, str) and cand.strip():
                        out.append(cand.strip())
            return out

        def _safe_int(val: Any, default: int) -> int:
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        def _safe_float(val: Any, default: float) -> float:
            try:
                return float(val)
            except (TypeError, ValueError):
                return default

        retracted_count = 0
        raw_retracted = payload.get("retracted_env_ids", []) or []
        for raw_env in (raw_retracted if isinstance(raw_retracted, list) else []):
            env_id: Optional[str] = None
            if isinstance(raw_env, str):
                env_id = raw_env.strip()
            elif isinstance(raw_env, dict):
                cand = raw_env.get("env_id") or raw_env.get("id")
                if isinstance(cand, str):
                    env_id = cand.strip()
            if env_id and env_id != "BASE" and env_id in engine.environments:
                engine.retract_environment(env_id, retracted_at=session_time)
                retracted_count += 1

        assertion_ids: List[str] = []
        raw_updates = payload.get("world_state_updates", []) or []
        for upd in (raw_updates if isinstance(raw_updates, list) else []):
            if not isinstance(upd, dict):
                continue
            cname = str(upd.get("canonical_name", "")).strip()
            if not cname:
                continue
            domain = str(upd.get("domain", "general")).strip() or "general"
            summary = str(upd.get("summary", upd.get("value", ""))).strip()
            vid = self.consolidator.resolve_or_create(
                engine=engine,
                canonical_name=cname,
                domain=domain,
                description=summary,
            )
            cert_raw = str(upd.get("certainty", "confirmed")).strip().lower()
            cert = Certainty.TENTATIVE if cert_raw == "tentative" else Certainty.CONFIRMED
            ev_ids = _safe_str_list(upd.get("evidence_ids")) or list(default_evidence_ids or [])
            raw_env_id = upd.get("env_id")
            clean_env_id = raw_env_id.strip() if isinstance(raw_env_id, str) and raw_env_id.strip() else None
            raw_valid_until = upd.get("valid_until")
            clean_valid_until = (
                raw_valid_until.strip() if isinstance(raw_valid_until, str) and raw_valid_until.strip() else None
            )
            is_hard = bool(upd.get("is_hard_constraint", False))
            assertion, _ = engine.assert_world_state(
                var_id=vid,
                value=str(upd.get("value", "")).strip(),
                summary=summary,
                canonical_name=cname,
                certainty=cert,
                env_id=clean_env_id,
                timestamp=session_time,
                valid_until=clean_valid_until,
                source_evidence_ids=ev_ids,
                is_hard_constraint=is_hard,
                constraint_domain=domain,
                priority=_safe_int(upd.get("priority"), 3 if is_hard else 1),
                confidence=_safe_float(upd.get("confidence"), 1.0),
            )
            assertion_ids.append(assertion.assertion_id)

        memory_ids: List[str] = []
        cap = self.config.ablation.max_preconditions_per_memory
        raw_mems = payload.get("derived_memories", []) or []
        for idx, m_obj in enumerate(raw_mems if isinstance(raw_mems, list) else []):
            if not isinstance(m_obj, dict):
                continue
            content = str(m_obj.get("content", "")).strip()
            if not content:
                continue
            domain = str(m_obj.get("domain", "general")).strip() or "general"
            clauses: List[SupportClause] = []
            raw_clauses = m_obj.get("support_clauses", []) or []
            for c_idx, c_obj in enumerate(raw_clauses if isinstance(raw_clauses, list) else []):
                if not isinstance(c_obj, dict):
                    continue
                lits: List[AssumptionLiteral] = []
                raw_lits = c_obj.get("literals", []) or []
                for lit_obj in (raw_lits if isinstance(raw_lits, list) else [])[:cap]:
                    if not isinstance(lit_obj, dict):
                        continue
                    lit_cname = str(lit_obj.get("canonical_name", "")).strip()
                    if not lit_cname:
                        continue
                    lit_dom = str(lit_obj.get("domain", domain)).strip() or domain
                    vid = self.consolidator.resolve_or_create(
                        engine=engine,
                        canonical_name=lit_cname,
                        domain=lit_dom,
                        description=str(lit_obj.get("description", "")),
                    )
                    op_raw = str(lit_obj.get("op", "equals")).strip().lower()
                    op = ConditionOp(op_raw) if op_raw in {o.value for o in ConditionOp} else ConditionOp.EQUALS
                    raw_exp_set = lit_obj.get("expected_set")
                    exp_set = tuple(str(x) for x in raw_exp_set) if isinstance(raw_exp_set, list) else ()
                    lits.append(
                        AssumptionLiteral(
                            var_id=vid,
                            expected_value=str(lit_obj.get("expected_value", "")).strip(),
                            op=op,
                            expected_set=exp_set,
                            description=str(lit_obj.get("description", "")),
                        )
                    )
                if lits:
                    clauses.append(
                        SupportClause(
                            clause_id=str(c_obj.get("clause_id") or f"c_{idx}_{c_idx}"),
                            literals=lits,
                            label=str(c_obj.get("label", "")),
                        )
                    )
            ev_ids = _safe_str_list(m_obj.get("evidence_ids")) or list(default_evidence_ids or [])
            mem_emb = self.consolidator.embedder.embed(content)
            mem = engine.add_derived_memory(
                content=content,
                support_clauses=clauses,
                memory_type=str(m_obj.get("memory_type", "plan_or_habit")),
                domain=domain,
                timestamp=session_time,
                source_evidence_ids=ev_ids,
                embedding=mem_emb,
            )
            memory_ids.append(mem.memory_id)

        return {
            "retracted_environments": retracted_count,
            "assertions_added": assertion_ids,
            "memories_added": memory_ids,
        }

    def apply_validated_transitions(
        self,
        *,
        transitions: Sequence[Dict[str, Any]],
        candidate_prior_vars: Optional[set[str]],
        engine: BipartiteATMSEngine,
        session_time: str,
    ) -> Dict[str, Any]:
        """Validate and apply conflict transitions with strict enum + negation gates."""
        transitions_applied = 0
        affected_all: List[str] = []
        applied_records: List[Dict[str, Any]] = []

        for tr in transitions or ():
            if not isinstance(tr, dict):
                continue
            # Strict positive gate: must explicitly assert is_conflict === True
            if tr.get("is_conflict") is not True:
                continue
            ctype = str(tr.get("conflict_type", "")).strip().lower()
            if ctype not in VALID_CONFLICT_TYPES:
                continue
            summary_txt = str(tr.get("summary", "")).strip()
            if _has_negation_boilerplate(summary_txt):
                continue
            vid = str(tr.get("var_id", "")).strip()
            if vid not in engine.variables:
                continue
            if candidate_prior_vars is not None and vid not in candidate_prior_vars:
                continue
            new_val = str(tr.get("new_value", "")).strip()
            if not new_val:
                continue
            cert_raw = str(tr.get("certainty", "confirmed")).strip().lower()
            cert = Certainty.TENTATIVE if cert_raw == "tentative" else Certainty.CONFIRMED
            _, affected = engine.assert_world_state(
                var_id=vid,
                value=new_val,
                summary=summary_txt or new_val,
                certainty=cert,
                timestamp=session_time,
                is_hard_constraint=bool(tr.get("is_hard_constraint", False)),
                constraint_domain=engine.variables[vid].domain,
                priority=1,
            )
            transitions_applied += 1
            applied_records.append(
                {
                    "is_conflict": True,
                    "conflict_type": ctype,
                    "var_id": vid,
                    "new_value": new_val,
                    "summary": summary_txt or new_val,
                    "certainty": cert.value,
                    "is_hard_constraint": bool(tr.get("is_hard_constraint", False)),
                }
            )
            for mid in affected:
                if mid not in affected_all:
                    affected_all.append(mid)

        return {
            "transitions_applied": transitions_applied,
            "affected_memories": affected_all,
            "applied_transitions": applied_records,
        }

    def audit_implicit_conflicts(
        self,
        *,
        newly_added_assertion_ids: Sequence[str],
        newly_added_memory_ids: Sequence[str] = (),
        prior_variable_ids: Sequence[str],
        engine: BipartiteATMSEngine,
        session_time: str,
    ) -> Dict[str, Any]:
        """Dedicated Call 2B: Audit whether new world-state updates OR new personal plans/behaviors
        implicitly invalidate any existing active WorldStateVariables (Type I & Type II conflicts).
        """
        if (not newly_added_assertion_ids and not newly_added_memory_ids) or not prior_variable_ids:
            return {"transitions_applied": 0, "affected_memories": [], "applied_transitions": []}

        new_set = set(newly_added_assertion_ids)
        new_lines: List[str] = []
        new_var_ids: set[str] = set()
        for var in engine.variables.values():
            for a in var.assertions:
                if a.assertion_id in new_set:
                    new_var_ids.add(var.var_id)
                    new_lines.append(
                        f"- [STATE] {var.var_id} ({a.constraint_domain}, certainty={a.certainty.value}, ts={a.timestamp}): "
                        f"value={a.value} | summary={a.summary}"
                    )

        for mid in newly_added_memory_ids:
            mem = engine.memories.get(mid)
            if mem is not None:
                new_lines.append(
                    f"- [BEHAVIOR/PLAN] ({mem.domain}, ts={mem.timestamp}): {mem.content}"
                )

        if not new_lines:
            return {"transitions_applied": 0, "affected_memories": [], "applied_transitions": []}

        existing_ranked: List[Tuple[int, str, str, str]] = []
        candidate_prior_vars: set[str] = set()
        for vid in prior_variable_ids:
            if vid in new_var_ids or vid not in engine.variables:
                continue
            var = engine.variables[vid]
            base_a = engine.get_base_assertion(vid)
            if base_a is None:
                continue
            # Skip variables from the exact same session timestamp
            if session_time and base_a.timestamp == session_time:
                continue
            subs = [
                engine.memories[mid].content[:100]
                for mid in var.subscriber_memory_ids[:3]
                if mid in engine.memories
            ]
            candidate_prior_vars.add(vid)
            line = (
                f"- var_id={vid} (domain={var.domain}, ts={base_a.timestamp}): "
                f"value={base_a.value} | summary={base_a.summary}"
                + (f" | subscribed_memories={subs}" if subs else "")
            )
            existing_ranked.append(
                (
                    base_a.priority + (2 if base_a.is_hard_constraint else 0),
                    normalize_sortable_timestamp(base_a.timestamp or ""),
                    vid,
                    line,
                )
            )

        existing_ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
        existing_lines = [t[3] for t in existing_ranked[:140]]

        if not existing_lines:
            return {"transitions_applied": 0, "affected_memories": [], "applied_transitions": []}

        user_prompt = (
            f"Current Session Timestamp: {session_time}\n\n"
            f"NEW World-State Updates & Observed User Behaviors/Plans in This Session:\n"
            + "\n".join(new_lines)
            + "\n\nEXISTING Earlier Active World-State Variables:\n"
            + "\n".join(existing_lines)
        )
        resp = self.llm.complete_json(
            system_prompt=CONFLICT_AUDIT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tag="layer2_conflict_audit",
        )
        return self.apply_validated_transitions(
            transitions=resp.get("variable_transitions", []) if isinstance(resp, dict) else [],
            candidate_prior_vars=candidate_prior_vars,
            engine=engine,
            session_time=session_time,
        )
