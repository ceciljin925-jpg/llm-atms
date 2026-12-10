from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

from llm_atms.config import AblationConfig
from llm_atms.layer2_extractor import _has_negation_boilerplate
from llm_atms.layer3_atms import BipartiteATMSEngine
from llm_atms.models import Certainty

from .models_v5 import ConflictState, PotentialConflictEdge

_EXTRA_NEGATION_BOILERPLATE = (
    "does not imply",
    "remains active",
    "still active",
    "remain active",
    "prior need",
    "no change in",
    "not imply a change",
    "does not revoke",
    "not supersede",
)


def is_boilerplate_non_conflict(summary: str) -> bool:
    if _has_negation_boilerplate(summary):
        return True
    low = (summary or "").lower()
    return any(p in low for p in _EXTRA_NEGATION_BOILERPLATE)


class TriStateBipartiteATMSEngine(BipartiteATMSEngine):
    """Layer 3 v5 extension adding non-destructive PotentialConflictEdge tracking.

    Invariants preserved from frozen BipartiteATMSEngine:
      - O(deg) bipartite propagation for confirmed/tentative assertions.
      - AND/OR DNF support clause evaluation.
      - Reversible tentative environments: retracting `env_id` also deactivates any
        PotentialConflictEdge triggered by that tentative environment.
      - Registering a PotentialConflictEdge NEVER suspends derived memories at write time.
    """

    def __init__(self, ablation: Optional[AblationConfig] = None) -> None:
        super().__init__(ablation=ablation)
        self.potential_conflicts: Dict[str, PotentialConflictEdge] = {}
        self._var_to_potential_edges: Dict[str, List[str]] = {}
        self._edge_counter: int = 0

    def reset(self) -> None:
        super().reset()
        self.potential_conflicts.clear()
        self._var_to_potential_edges.clear()
        self._edge_counter = 0

    def _is_already_superseded(self, var_id: str, *, current_time: Optional[str] = None) -> bool:
        var = self.variables.get(var_id)
        if var is None:
            return False
        base_active = self.get_base_assertion(var_id, current_time=current_time)
        if base_active is None:
            return False
        if is_boilerplate_non_conflict(base_active.summary):
            return False
        for a in reversed(var.assertions):
            if (
                a.assertion_id != base_active.assertion_id
                and a.env_id == "BASE"
                and a.superseded_by is not None
                and a.value.strip().lower() != base_active.value.strip().lower()
            ):
                return True
        return False

    def register_potential_conflict(
        self,
        *,
        old_var_id: str,
        new_var_id: str,
        conflict_type: str,
        rationale: str,
        confidence: str = "medium",
        created_at: str = "",
        trigger_env_id: str = "BASE",
        trigger_assertion_id: Optional[str] = None,
    ) -> Optional[PotentialConflictEdge]:
        """Register a non-destructive soft conflict edge without suspending any memory."""
        if not old_var_id or not new_var_id or old_var_id == new_var_id:
            return None
        if old_var_id not in self.variables or new_var_id not in self.variables:
            return None

        # Deduplicate active edge on same (old_var_id, new_var_id, trigger_env_id)
        for eid in self._var_to_potential_edges.get(old_var_id, []):
            existing = self.potential_conflicts.get(eid)
            if (
                existing is not None
                and existing.active
                and existing.old_var_id == old_var_id
                and existing.new_var_id == new_var_id
                and existing.trigger_env_id == trigger_env_id
            ):
                if rationale and rationale not in existing.rationale:
                    existing.rationale = f"{existing.rationale}; {rationale}"
                return existing

        self._edge_counter += 1
        edge_id = f"PC_{self._edge_counter:05d}"
        edge = PotentialConflictEdge(
            edge_id=edge_id,
            old_var_id=old_var_id,
            new_var_id=new_var_id,
            conflict_type=conflict_type,
            rationale=rationale,
            confidence=confidence,
            created_at=created_at,
            trigger_env_id=trigger_env_id or "BASE",
            trigger_assertion_id=trigger_assertion_id,
            status="unverified",
            active=True,
        )
        self.potential_conflicts[edge_id] = edge
        self._var_to_potential_edges.setdefault(old_var_id, []).append(edge_id)
        self._var_to_potential_edges.setdefault(new_var_id, []).append(edge_id)
        return edge

    def retract_environment(
        self,
        env_id: str,
        *,
        retracted_at: str = "",
        reason: str = "retracted_by_user_or_correction",
    ) -> List[str]:
        """Retract tentative environment AND clean up any soft conflict edges tied to it."""
        affected = super().retract_environment(env_id, retracted_at=retracted_at, reason=reason)
        for edge in self.potential_conflicts.values():
            if edge.trigger_env_id == env_id and edge.active:
                edge.active = False
                edge.status = "retracted_with_env"
        return affected

    def get_potential_conflicts_for_vars(
        self,
        var_ids: Sequence[str],
        *,
        current_time: Optional[str] = None,
    ) -> List[PotentialConflictEdge]:
        """Return active, still-relevant PotentialConflictEdges incident to `var_ids`."""
        seen: Set[str] = set()
        results: List[PotentialConflictEdge] = []
        for vid in var_ids:
            for eid in self._var_to_potential_edges.get(vid, []):
                if eid in seen:
                    continue
                seen.add(eid)
                edge = self.potential_conflicts.get(eid)
                if edge is None or not edge.active:
                    continue
                if edge.status in {"verified_active", "verified_superseded"}:
                    continue
                # Ensure triggering environment (if tentative) is still active
                if edge.trigger_env_id != "BASE":
                    env = self.environments.get(edge.trigger_env_id)
                    if env is None or not env.active:
                        continue
                # Both endpoints must still have active non-expired assertions
                old_a = self.get_base_assertion(edge.old_var_id, current_time=current_time)
                new_a = self.get_base_assertion(edge.new_var_id, current_time=current_time)
                new_t = self.get_active_tentative_assertions(edge.new_var_id, current_time=current_time)
                if old_a is None or (new_a is None and not new_t):
                    continue
                # Skip if old_var_id was already explicitly superseded later
                if self._is_already_superseded(edge.old_var_id, current_time=current_time):
                    continue
                results.append(edge)
        return results

    def resolve_potential_conflict(
        self,
        edge_id: str,
        *,
        verdict: ConflictState,
        new_value: str = "superseded_verified",
        summary: str = "",
        session_time: str = "",
        persist: bool = False,
    ) -> List[str]:
        """Optionally persist a read-time verification verdict back into Layer 3."""
        edge = self.potential_conflicts.get(edge_id)
        if edge is None:
            return []
        if not persist:
            return []
        if verdict == ConflictState.ACTIVE:
            edge.active = False
            edge.status = "verified_active"
            return []
        if verdict == ConflictState.POTENTIAL_CONFLICT:
            edge.status = "kept_potential"
            return []
        if verdict == ConflictState.SUPERSEDED:
            edge.active = False
            edge.status = "verified_superseded"
            _, affected = self.assert_world_state(
                var_id=edge.old_var_id,
                value=new_value,
                summary=summary or edge.rationale or "Superseded upon read-time conflict verification",
                certainty=Certainty.CONFIRMED,
                timestamp=session_time or edge.created_at,
                is_hard_constraint=False,
                constraint_domain=self.variables[edge.old_var_id].domain,
                priority=1,
            )
            return affected
        return []

    def summary_stats(self) -> Dict[str, int]:
        stats = super().summary_stats()
        stats["active_potential_conflict_edges"] = sum(1 for e in self.potential_conflicts.values() if e.active)
        stats["total_potential_conflict_edges"] = len(self.potential_conflicts)
        return stats
