from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from llm_atms.layer1_evidence import normalize_sortable_timestamp
from llm_atms.layer2_extractor import (
    VALID_CONFLICT_TYPES,
    OpenDomainExtractor,
    TwoStageStateConsolidator,
    _has_negation_boilerplate,
)
from llm_atms.llm_client import LLMBackend

from .config_v5 import LLMATMSV5Config
from .layer3_tristate_atms import TriStateBipartiteATMSEngine


V5_CONFLICT_AUDIT_SYSTEM_PROMPT = """You are the write-side Tri-State Implicit-Conflict Auditor for an Assumption-Based Truth Maintenance System (LLM-ATMS v5).

You are given:
1. NEW world-state updates and observed user behaviors/plans in the current session (timestamp T_new).
2. EXISTING earlier active world-state variables (from previous sessions) and their subscribed memories.

Your job is to classify ONLY genuine or plausible implicit conflicts into TWO calibrated tiers while keeping unrelated parallel activities untouched (ACTIVE):

Tier 1 — `confirmed_conflict` (HIGH CONFIDENCE -> immediate hard supersession):
- Use ONLY when the new fact clearly and unambiguously replaces, lifts, or renders practically infeasible an earlier variable:
  * direct_replacement: mutually exclusive replacement (e.g., signing a permanent lease in Seattle replaces a prior Boston residence).
  * restriction_lifted: medical clearance or completed demanding action clearly lifts a prior restriction (e.g., cleared of peanut allergy and eating peanuts).
  * causal_infeasibility: physical/logistical impossibility (e.g., leg cast makes bicycle commuting infeasible).
  * value_or_role_contradiction: concrete action directly reversing an earlier stance or role.

Tier 2 — `potential_conflict` (MODERATE CONFIDENCE / CROSS-DOMAIN IMPLICIT TENSION -> soft edge, deferred to read-time verification):
- Use when a newer real-world change in a DIFFERENT domain plausibly undermines, constrains, or creates practical tension with an earlier habit, schedule, capability, or assumption, EVEN IF you are not 100% certain it warrants immediate deletion (e.g., bringing home a newborn baby who sleeps lightly creates cross-domain tension with a late-night power-tool woodworking habit in the next room; adopting an intensive overnight caregiving duty creates tension with an earlier flexible late-night schedule; signing a non-resident tax form creates tension with an earlier domestic residency assumption).
- A `potential_conflict` edge does NOT delete or suspend the older memory at write time; it merely flags the pair for lightweight verification if a future query retrieves them.

CRITICAL ANTI-NOISE RULE (FOR 50-SESSION HISTORIES):
- Parallel hobbies, unrelated trips, separate purchases, or brainstorming ideas are COMPATIBLE (ACTIVE) — DO NOT emit either confirmed_conflict or potential_conflict for unrelated threads (e.g., morning swimming vs evening reading).
- Emit AT MOST 3 `potential_conflict` entries per session, focusing only on meaningful cross-domain tensions.
- If no genuine or plausible conflict exists, return empty lists: {"variable_transitions": [], "potential_conflicts": []}.

Return strictly valid JSON:
{
  "variable_transitions": [
    {
      "is_conflict": true,
      "conflict_type": "direct_replacement|restriction_lifted|causal_infeasibility|value_or_role_contradiction",
      "var_id": "existing_old_var_id",
      "new_value": "updated_or_invalidated_value",
      "summary": "Why the older state is definitively superseded",
      "certainty": "confirmed|tentative",
      "is_hard_constraint": false
    }
  ],
  "potential_conflicts": [
    {
      "conflict_type": "direct_replacement|restriction_lifted|causal_infeasibility|value_or_role_contradiction",
      "old_var_id": "existing_old_var_id",
      "new_var_id": "newly_added_var_id_from_this_session",
      "confidence": "medium",
      "rationale": "Concise explanation of the cross-domain implicit tension to check at query time"
    }
  ]
}
"""


class TriStateOpenDomainExtractor(OpenDomainExtractor):
    """Layer 2 v5 extractor emitting both hard SUPERSEDED transitions and soft POTENTIAL_CONFLICT edges."""

    def __init__(
        self,
        *,
        llm: LLMBackend,
        consolidator: TwoStageStateConsolidator,
        config: LLMATMSV5Config,
    ) -> None:
        super().__init__(llm=llm, consolidator=consolidator, config=config)
        self.v5_config = config

    def apply_validated_potential_conflicts(
        self,
        *,
        potential_conflicts: Sequence[Dict[str, Any]],
        candidate_prior_vars: Optional[set[str]],
        new_var_meta: Dict[str, Tuple[str, str]],  # new_var_id -> (env_id, assertion_id)
        engine: TriStateBipartiteATMSEngine,
        session_time: str,
    ) -> Dict[str, Any]:
        """Validate and register soft POTENTIAL_CONFLICT edges with strict enum, negation & cap guards."""
        cap = max(0, self.v5_config.tristate.max_potential_conflicts_per_session)
        registered: List[Dict[str, Any]] = []
        if cap == 0:
            return {"potential_conflicts_registered": 0, "applied_potential_conflicts": []}

        fallback_new_vid = next(iter(new_var_meta.keys()), None)
        for pc in potential_conflicts or ():
            if len(registered) >= cap:
                break
            if not isinstance(pc, dict):
                continue
            ctype = str(pc.get("conflict_type", "")).strip().lower()
            if ctype not in VALID_CONFLICT_TYPES:
                continue
            rationale = str(pc.get("rationale", pc.get("summary", ""))).strip()
            if not rationale or _has_negation_boilerplate(rationale):
                continue
            old_vid = str(pc.get("old_var_id", pc.get("var_id", ""))).strip()
            new_vid = str(pc.get("new_var_id", "")).strip() or (fallback_new_vid or "")
            if not old_vid or not new_vid or old_vid == new_vid:
                continue
            if old_vid not in engine.variables or new_vid not in engine.variables:
                continue
            if candidate_prior_vars is not None and old_vid not in candidate_prior_vars:
                continue
            # Same-session protection
            old_base = engine.get_base_assertion(old_vid)
            if session_time and old_base is not None and old_base.timestamp == session_time:
                continue

            env_id, aid = new_var_meta.get(new_vid, ("BASE", None))
            conf = str(pc.get("confidence", "medium")).strip().lower()
            if conf not in {"medium", "low"}:
                conf = "medium"

            edge = engine.register_potential_conflict(
                old_var_id=old_vid,
                new_var_id=new_vid,
                conflict_type=ctype,
                rationale=rationale,
                confidence=conf,
                created_at=session_time,
                trigger_env_id=env_id,
                trigger_assertion_id=aid,
            )
            if edge is not None:
                registered.append(
                    {
                        "edge_id": edge.edge_id,
                        "conflict_type": ctype,
                        "old_var_id": old_vid,
                        "new_var_id": new_vid,
                        "confidence": conf,
                        "rationale": rationale,
                        "trigger_env_id": env_id,
                        "trigger_assertion_id": aid,
                    }
                )

        return {
            "potential_conflicts_registered": len(registered),
            "applied_potential_conflicts": registered,
        }

    def audit_implicit_conflicts(
        self,
        *,
        newly_added_assertion_ids: Sequence[str],
        newly_added_memory_ids: Sequence[str] = (),
        prior_variable_ids: Sequence[str],
        engine: TriStateBipartiteATMSEngine,
        session_time: str,
    ) -> Dict[str, Any]:
        # Strict fallback to frozen v4.1 behavior when tri-state audit is disabled
        if not self.v5_config.tristate.enable_tristate_audit:
            base_res = super().audit_implicit_conflicts(
                newly_added_assertion_ids=newly_added_assertion_ids,
                newly_added_memory_ids=newly_added_memory_ids,
                prior_variable_ids=prior_variable_ids,
                engine=engine,
                session_time=session_time,
            )
            base_res.setdefault("potential_conflicts_registered", 0)
            base_res.setdefault("applied_potential_conflicts", [])
            return base_res

        if (not newly_added_assertion_ids and not newly_added_memory_ids) or not prior_variable_ids:
            return {
                "transitions_applied": 0,
                "affected_memories": [],
                "applied_transitions": [],
                "potential_conflicts_registered": 0,
                "applied_potential_conflicts": [],
            }

        new_set = set(newly_added_assertion_ids)
        new_lines: List[str] = []
        new_var_ids: set[str] = set()
        new_var_meta: Dict[str, Tuple[str, str]] = {}
        for var in engine.variables.values():
            for a in var.assertions:
                if a.assertion_id in new_set:
                    new_var_ids.add(var.var_id)
                    new_var_meta[var.var_id] = (a.env_id, a.assertion_id)
                    new_lines.append(
                        f"- [STATE] new_var_id={var.var_id} ({a.constraint_domain}, certainty={a.certainty.value}, ts={a.timestamp}): "
                        f"value={a.value} | summary={a.summary}"
                    )

        for mid in newly_added_memory_ids:
            mem = engine.memories.get(mid)
            if mem is not None:
                new_lines.append(
                    f"- [BEHAVIOR/PLAN] ({mem.domain}, ts={mem.timestamp}): {mem.content}"
                )

        if not new_lines:
            return {
                "transitions_applied": 0,
                "affected_memories": [],
                "applied_transitions": [],
                "potential_conflicts_registered": 0,
                "applied_potential_conflicts": [],
            }

        existing_ranked: List[Tuple[int, str, str, str]] = []
        candidate_prior_vars: set[str] = set()
        for vid in prior_variable_ids:
            if vid in new_var_ids or vid not in engine.variables:
                continue
            var = engine.variables[vid]
            base_a = engine.get_base_assertion(vid)
            if base_a is None:
                continue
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
            return {
                "transitions_applied": 0,
                "affected_memories": [],
                "applied_transitions": [],
                "potential_conflicts_registered": 0,
                "applied_potential_conflicts": [],
            }

        user_prompt = (
            f"Current Session Timestamp: {session_time}\n\n"
            f"NEW World-State Updates & Observed User Behaviors/Plans in This Session:\n"
            + "\n".join(new_lines)
            + "\n\nEXISTING Earlier Active World-State Variables:\n"
            + "\n".join(existing_lines)
        )
        resp = self.llm.complete_json(
            system_prompt=V5_CONFLICT_AUDIT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tag="layer2_v5_tristate_audit",
        )
        hard_res = self.apply_validated_transitions(
            transitions=resp.get("variable_transitions", []) if isinstance(resp, dict) else [],
            candidate_prior_vars=candidate_prior_vars,
            engine=engine,
            session_time=session_time,
        )
        # Do not also register potential_conflict for variables just superseded in this same call
        just_superseded = {t["var_id"] for t in hard_res.get("applied_transitions", [])}
        remaining_prior = candidate_prior_vars - just_superseded
        soft_res = self.apply_validated_potential_conflicts(
            potential_conflicts=resp.get("potential_conflicts", []) if isinstance(resp, dict) else [],
            candidate_prior_vars=remaining_prior,
            new_var_meta=new_var_meta,
            engine=engine,
            session_time=session_time,
        )
        return {**hard_res, **soft_res}
