from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from .config import AblationConfig
from .layer1_evidence import normalize_iso_date, normalize_sortable_timestamp
from .models import (
    AssumptionEnvironment,
    AssumptionLiteral,
    Certainty,
    ConstraintLedgerEntry,
    DerivedMemory,
    MemoryValidity,
    SupportClause,
    WorldStateAssertion,
    WorldStateVariable,
)


class BipartiteATMSEngine:
    """Layer 3: Bipartite Reactive World-State Graph (LLM-ATMS).

    Graph topology:
      - Left nodes:  Shared open-domain WorldStateVariables (`self.variables`)
      - Right nodes: Conditioned DerivedMemories (`self.memories`)
      - Directed edges: AssumptionLiterals subscribing each DerivedMemory to Left nodes,
        organized into Disjunctive Normal Form (OR of AND-clauses).

    Truth maintenance invariants:
      1. Non-destructive propagation: no raw evidence or derived memory is deleted.
      2. DNF AND/OR semantics: a memory stays ACTIVE if AT LEAST ONE SupportClause has
         ALL of its literals satisfied (prevents PACMI-style over-invalidation under OR).
      3. Reversible tentative environments: tentative world-state updates live in named
         AssumptionEnvironments layered over BASE. Retracting an environment toggles
         `env.active = False` and recomputes subscribers, yielding 100% lossless recovery
         without disturbing genuinely BASE-invalidated memories.
    """

    def __init__(self, ablation: Optional[AblationConfig] = None) -> None:
        self.ablation = ablation or AblationConfig()
        self.variables: Dict[str, WorldStateVariable] = {}
        self.memories: Dict[str, DerivedMemory] = {}
        self.environments: Dict[str, AssumptionEnvironment] = {
            "BASE": AssumptionEnvironment(
                env_id="BASE",
                description="Confirmed ground world-state environment",
                active=True,
            )
        }
        self._assertion_counter = 0
        self._memory_counter = 0
        self._env_counter = 0
        # Counter for measuring propagation / scan cost in ablations
        self.propagation_ops_count = 0

    def reset(self) -> None:
        self.variables.clear()
        self.memories.clear()
        self.environments = {
            "BASE": AssumptionEnvironment(
                env_id="BASE",
                description="Confirmed ground world-state environment",
                active=True,
            )
        }
        self._assertion_counter = 0
        self._memory_counter = 0
        self._env_counter = 0
        self.propagation_ops_count = 0

    # ------------------------------------------------------------------
    # Left nodes: Shared World-State Variables & Assertions
    # ------------------------------------------------------------------
    def register_variable(
        self,
        *,
        var_id: str,
        canonical_name: str,
        domain: str = "general",
        description: str = "",
        aliases: Optional[Sequence[str]] = None,
        embedding: Optional[List[float]] = None,
    ) -> WorldStateVariable:
        if var_id in self.variables:
            var = self.variables[var_id]
            for alias in aliases or []:
                if alias and alias not in var.aliases and alias != var.canonical_name:
                    var.aliases.append(alias)
            if embedding is not None and var.embedding is None:
                var.embedding = embedding
            return var
        var = WorldStateVariable(
            var_id=var_id,
            canonical_name=canonical_name,
            aliases=list(aliases or []),
            domain=domain,
            description=description,
            embedding=embedding,
        )
        self.variables[var_id] = var
        return var

    def create_environment(
        self,
        *,
        env_id: Optional[str] = None,
        description: str = "",
        created_at: str = "",
    ) -> AssumptionEnvironment:
        if not env_id:
            self._env_counter += 1
            env_id = f"ENV_{self._env_counter:04d}"
        if env_id in self.environments:
            env = self.environments[env_id]
            env.active = True
            return env
        env = AssumptionEnvironment(
            env_id=env_id,
            description=description,
            created_at=created_at,
            active=True,
        )
        self.environments[env_id] = env
        return env

    def assert_world_state(
        self,
        *,
        var_id: str,
        value: str,
        summary: str,
        canonical_name: Optional[str] = None,
        certainty: Certainty = Certainty.CONFIRMED,
        env_id: Optional[str] = None,
        timestamp: str = "",
        valid_from: Optional[str] = None,
        valid_until: Optional[str] = None,
        source_evidence_ids: Optional[Sequence[str]] = None,
        is_hard_constraint: bool = False,
        constraint_domain: str = "general",
        priority: int = 1,
        confidence: float = 1.0,
    ) -> Tuple[WorldStateAssertion, List[str]]:
        """Assert a confirmed or tentative update to a world-state variable and propagate."""
        if var_id not in self.variables:
            self.register_variable(
                var_id=var_id,
                canonical_name=canonical_name or var_id,
                domain=constraint_domain,
            )
        var = self.variables[var_id]

        # Ablation switch 3: if tentative rollback is disabled, coerce tentative into destructive BASE
        effective_certainty = certainty
        if self.ablation.disable_tentative_rollback and certainty == Certainty.TENTATIVE:
            effective_certainty = Certainty.CONFIRMED
            resolved_env_id = "BASE"
        elif effective_certainty == Certainty.CONFIRMED:
            resolved_env_id = "BASE"
        else:
            env = self.create_environment(
                env_id=env_id,
                description=summary,
                created_at=timestamp,
            )
            resolved_env_id = env.env_id

        # Same-session merge guard: two assertions on the SAME variable & environment
        # in the EXACT SAME session timestamp enrich each other rather than self-superseding!
        for prev in reversed(var.assertions):
            if (
                prev.active
                and prev.env_id == resolved_env_id
                and timestamp
                and prev.timestamp == timestamp
            ):
                if summary and summary.lower() not in prev.summary.lower():
                    prev.summary = f"{prev.summary}; {summary}"
                if value and value.lower() not in prev.value.lower():
                    prev.value = f"{prev.value}|{value}"
                prev.is_hard_constraint = prev.is_hard_constraint or is_hard_constraint
                prev.priority = max(prev.priority, priority)
                if valid_until and not prev.valid_until:
                    prev.valid_until = valid_until
                for eid in (source_evidence_ids or []):
                    if eid not in prev.source_evidence_ids:
                        prev.source_evidence_ids.append(eid)
                affected_memory_ids = self._propagate_for_variable(var_id)
                return prev, affected_memory_ids

        self._assertion_counter += 1
        assertion_id = f"A_{self._assertion_counter:05d}"

        # Supersede prior active assertions in the SAME environment only (never overwrite BASE from tentative)
        for prev in var.assertions:
            if prev.active and prev.env_id == resolved_env_id:
                prev.active = False
                prev.superseded_by = assertion_id

        assertion = WorldStateAssertion(
            assertion_id=assertion_id,
            var_id=var_id,
            canonical_name=var.canonical_name,
            value=value,
            summary=summary,
            certainty=effective_certainty,
            env_id=resolved_env_id,
            timestamp=timestamp,
            valid_from=valid_from,
            valid_until=valid_until,
            source_evidence_ids=list(source_evidence_ids or []),
            is_hard_constraint=is_hard_constraint,
            constraint_domain=constraint_domain or var.domain,
            priority=priority,
            confidence=confidence,
            active=True,
        )
        var.assertions.append(assertion)
        if resolved_env_id != "BASE":
            self.environments[resolved_env_id].assertion_ids.append(assertion_id)

        affected_memory_ids = self._propagate_for_variable(var_id)
        return assertion, affected_memory_ids

    def retract_environment(
        self,
        env_id: str,
        *,
        retracted_at: str = "",
        reason: str = "retracted_by_user_or_correction",
    ) -> List[str]:
        """Toggle a tentative assumption environment off for lossless instant recovery."""
        if env_id == "BASE":
            raise ValueError("Cannot retract BASE environment; assert a new confirmed state instead.")
        env = self.environments.get(env_id)
        if env is None:
            return []
        env.active = False
        env.retracted_at = retracted_at
        env.retraction_reason = reason

        touched_vars: Set[str] = set()
        for var in self.variables.values():
            for assertion in var.assertions:
                if assertion.env_id == env_id:
                    assertion.active = False
                    touched_vars.add(var.var_id)

        affected: List[str] = []
        for vid in touched_vars:
            for mid in self._propagate_for_variable(vid):
                if mid not in affected:
                    affected.append(mid)
        return affected

    # ------------------------------------------------------------------
    # Right nodes: Conditioned Derived Memories & Support Clauses
    # ------------------------------------------------------------------
    def add_derived_memory(
        self,
        *,
        content: str,
        support_clauses: Optional[Sequence[SupportClause]] = None,
        memory_id: Optional[str] = None,
        memory_type: str = "plan_or_habit",
        domain: str = "general",
        timestamp: str = "",
        source_evidence_ids: Optional[Sequence[str]] = None,
        embedding: Optional[List[float]] = None,
    ) -> DerivedMemory:
        if not memory_id:
            self._memory_counter += 1
            memory_id = f"M_{self._memory_counter:05d}"

        clauses = list(support_clauses or [])
        # Enforce hard precondition cap per clause to prevent commonsense explosion
        cap = max(1, self.ablation.max_preconditions_per_memory)
        bounded_clauses: List[SupportClause] = []
        for clause in clauses:
            bounded_clauses.append(
                SupportClause(
                    clause_id=clause.clause_id,
                    literals=list(clause.literals[:cap]),
                    label=clause.label,
                )
            )

        mem = DerivedMemory(
            memory_id=memory_id,
            content=content,
            memory_type=memory_type,
            domain=domain,
            timestamp=timestamp,
            source_evidence_ids=list(source_evidence_ids or []),
            support_clauses=bounded_clauses,
            embedding=embedding,
        )
        self.memories[memory_id] = mem

        # Subscribe memory to all referenced left-hand WorldStateVariables
        for clause in mem.support_clauses:
            for lit in clause.literals:
                if lit.var_id not in self.variables:
                    self.register_variable(var_id=lit.var_id, canonical_name=lit.var_id, domain=domain)
                subs = self.variables[lit.var_id].subscriber_memory_ids
                if memory_id not in subs:
                    subs.append(memory_id)

        self._recompute_memory_validity(mem)
        return mem

    def add_support_clause(self, memory_id: str, clause: SupportClause) -> DerivedMemory:
        """Attach an additional disjunctive (OR) support clause to an existing memory."""
        mem = self.memories[memory_id]
        cap = max(1, self.ablation.max_preconditions_per_memory)
        bounded = SupportClause(
            clause_id=clause.clause_id,
            literals=list(clause.literals[:cap]),
            label=clause.label,
        )
        mem.support_clauses.append(bounded)
        for lit in bounded.literals:
            if lit.var_id not in self.variables:
                self.register_variable(var_id=lit.var_id, canonical_name=lit.var_id, domain=mem.domain)
            subs = self.variables[lit.var_id].subscriber_memory_ids
            if memory_id not in subs:
                subs.append(memory_id)
        self._recompute_memory_validity(mem)
        return mem

    # ------------------------------------------------------------------
    # State lookup & reactive propagation
    # ------------------------------------------------------------------
    def _is_expired(self, assertion: WorldStateAssertion, current_time: Optional[str]) -> bool:
        if not current_time or not assertion.valid_until:
            return False
        cur_iso = normalize_iso_date(current_time)
        until_iso = normalize_iso_date(assertion.valid_until)
        if not cur_iso or not until_iso:
            return False
        return cur_iso > until_iso

    def get_base_assertion(
        self,
        var_id: str,
        *,
        current_time: Optional[str] = None,
    ) -> Optional[WorldStateAssertion]:
        var = self.variables.get(var_id)
        if var is None:
            return None
        for assertion in reversed(var.assertions):
            if assertion.env_id == "BASE" and assertion.active and not self._is_expired(assertion, current_time):
                return assertion
        return None

    def get_active_tentative_assertions(
        self,
        var_id: str,
        *,
        current_time: Optional[str] = None,
    ) -> List[WorldStateAssertion]:
        var = self.variables.get(var_id)
        if var is None:
            return []
        result: List[WorldStateAssertion] = []
        for assertion in reversed(var.assertions):
            if assertion.env_id == "BASE" or not assertion.active:
                continue
            env = self.environments.get(assertion.env_id)
            if env is not None and env.active and not self._is_expired(assertion, current_time):
                result.append(assertion)
        return result

    def _propagate_for_variable(self, var_id: str) -> List[str]:
        if self.ablation.disable_bipartite_index:
            # Ablation 1: simulate full scan over all memories instead of O(deg) bipartite subscribers
            target_memories = list(self.memories.values())
        else:
            var = self.variables.get(var_id)
            if var is None:
                return []
            target_memories = [self.memories[mid] for mid in var.subscriber_memory_ids if mid in self.memories]

        changed: List[str] = []
        for mem in target_memories:
            self.propagation_ops_count += 1
            prev_state = (mem.base_validity, mem.effective_validity, tuple(mem.suspended_by_envs))
            self._recompute_memory_validity(mem)
            new_state = (mem.base_validity, mem.effective_validity, tuple(mem.suspended_by_envs))
            if new_state != prev_state:
                changed.append(mem.memory_id)
        return changed

    def _evaluate_clause(
        self,
        clause: SupportClause,
        *,
        use_tentative_overlay: bool,
        current_time: Optional[str] = None,
    ) -> Tuple[bool, List[str], List[str]]:
        """Evaluate one conjunctive (AND) clause.

        Returns:
          (is_satisfied, violated_var_ids, triggering_tentative_env_ids)
        Note: Unknown variables (no assertion yet) are treated as non-violated (open-world default)
        so adding an unobserved prerequisite never falsely kills an existing memory.
        """
        violated_vars: List[str] = []
        trigger_envs: List[str] = []
        for lit in clause.literals:
            base_a = self.get_base_assertion(lit.var_id, current_time=current_time)
            effective_val = base_a.value if base_a is not None else None
            used_env: Optional[str] = None

            if use_tentative_overlay:
                tent_list = self.get_active_tentative_assertions(lit.var_id, current_time=current_time)
                if tent_list:
                    # Latest active tentative assertion overlays BASE in the tentative world
                    effective_val = tent_list[0].value
                    used_env = tent_list[0].env_id

            eval_res = lit.evaluate(effective_val)
            if eval_res is False:
                violated_vars.append(lit.var_id)
                if used_env is not None and used_env not in trigger_envs:
                    trigger_envs.append(used_env)
        return (len(violated_vars) == 0), violated_vars, trigger_envs

    def _recompute_memory_validity(self, mem: DerivedMemory, *, current_time: Optional[str] = None) -> None:
        # In destructive ablation mode, once invalidated, a memory stays irreversibly dead
        if self.ablation.disable_tentative_rollback and mem.destructively_invalidated:
            mem.base_validity = MemoryValidity.SUSPENDED
            mem.effective_validity = MemoryValidity.SUSPENDED
            return

        if not mem.support_clauses:
            mem.base_validity = MemoryValidity.ACTIVE
            mem.effective_validity = MemoryValidity.ACTIVE
            mem.violated_in_base = []
            mem.suspended_by_envs = []
            mem.active_clause_ids = []
            return

        # 1) Evaluate under confirmed BASE world
        base_satisfied_clauses: List[str] = []
        base_violated_vars: List[str] = []
        for clause in mem.support_clauses:
            ok, vvars, _ = self._evaluate_clause(
                clause, use_tentative_overlay=False, current_time=current_time
            )
            if ok:
                base_satisfied_clauses.append(clause.clause_id)
            else:
                for v in vvars:
                    if v not in base_violated_vars:
                        base_violated_vars.append(v)

        if self.ablation.disable_and_or_clauses:
            # Ablation 2: PACMI-style single-edge cascade — ANY violated clause invalidates the memory
            base_is_active = len(base_violated_vars) == 0
        else:
            # True DNF OR semantics: memory survives if AT LEAST ONE clause holds
            base_is_active = len(base_satisfied_clauses) > 0

        mem.violated_in_base = base_violated_vars
        mem.base_validity = MemoryValidity.ACTIVE if base_is_active else MemoryValidity.SUSPENDED

        if not base_is_active:
            mem.effective_validity = MemoryValidity.SUSPENDED
            mem.suspended_by_envs = []
            mem.active_clause_ids = []
            if self.ablation.disable_tentative_rollback:
                mem.destructively_invalidated = True
            return

        # 2) Evaluate under BASE U Active Tentative Environments
        eff_satisfied_clauses: List[str] = []
        eff_violated_vars: List[str] = []
        triggering_envs: List[str] = []
        for clause in mem.support_clauses:
            ok, vvars, tenvs = self._evaluate_clause(
                clause, use_tentative_overlay=True, current_time=current_time
            )
            if ok:
                eff_satisfied_clauses.append(clause.clause_id)
            else:
                for v in vvars:
                    if v not in eff_violated_vars:
                        eff_violated_vars.append(v)
                for eid in tenvs:
                    if eid not in triggering_envs:
                        triggering_envs.append(eid)

        if self.ablation.disable_and_or_clauses:
            eff_is_active = len(eff_violated_vars) == 0
        else:
            eff_is_active = len(eff_satisfied_clauses) > 0

        if eff_is_active:
            mem.effective_validity = MemoryValidity.ACTIVE
            mem.suspended_by_envs = []
            mem.active_clause_ids = eff_satisfied_clauses
        else:
            mem.effective_validity = MemoryValidity.TENTATIVELY_SUSPENDED
            mem.suspended_by_envs = triggering_envs
            mem.active_clause_ids = []

    def refresh_all_for_time(self, current_time: str) -> None:
        """Re-evaluate all derived memories at a query timestamp (handles constraint expiration)."""
        for mem in self.memories.values():
            self._recompute_memory_validity(mem, current_time=current_time)

    # ------------------------------------------------------------------
    # Live view for Layer 4 Channel 2: Active Constraint Ledger
    # ------------------------------------------------------------------
    def project_active_constraint_ledger(
        self,
        *,
        current_time: Optional[str] = None,
        domains: Optional[Sequence[str]] = None,
        max_entries: int = 12,
    ) -> List[ConstraintLedgerEntry]:
        """Project live governing world-state constraints directly from Layer 3.

        Unlike a disconnected rewritten User Profile, every entry here is backed by
        Layer 3 assertions and synchronized with the suspended downstream memories.
        """
        domain_filter = {d.strip().lower() for d in domains} if domains else None
        entries: List[ConstraintLedgerEntry] = []

        for var in self.variables.values():
            # Active tentative constraints + confirmed BASE constraint
            candidates: List[WorldStateAssertion] = []
            base_a = self.get_base_assertion(var.var_id, current_time=current_time)
            if base_a is not None and base_a.is_hard_constraint:
                candidates.append(base_a)
            for ta in self.get_active_tentative_assertions(var.var_id, current_time=current_time):
                if ta.is_hard_constraint:
                    candidates.append(ta)

            for assertion in candidates:
                dom = assertion.constraint_domain.strip().lower()
                if domain_filter is not None and dom not in domain_filter and dom != "general":
                    continue
                affected_summaries = [
                    self.memories[mid].content
                    for mid in var.subscriber_memory_ids
                    if mid in self.memories
                    and self.memories[mid].effective_validity
                    in {MemoryValidity.SUSPENDED, MemoryValidity.TENTATIVELY_SUSPENDED}
                ]
                entries.append(
                    ConstraintLedgerEntry(
                        var_id=var.var_id,
                        canonical_name=var.canonical_name,
                        domain=assertion.constraint_domain,
                        value=assertion.value,
                        summary=assertion.summary,
                        certainty=assertion.certainty,
                        env_id=assertion.env_id,
                        priority=assertion.priority,
                        timestamp=assertion.timestamp,
                        valid_until=assertion.valid_until,
                        affected_memory_summaries=affected_summaries,
                    )
                )

        # Rank by priority desc, confirmed before tentative at equal priority, then NEWEST timestamp first!
        entries.sort(
            key=lambda e: (
                e.priority,
                1 if e.certainty == Certainty.CONFIRMED else 0,
                normalize_sortable_timestamp(e.timestamp or ""),
            ),
            reverse=True,
        )
        return entries[:max_entries]

    def project_superseded_transitions(
        self,
        *,
        current_time: Optional[str] = None,
        max_entries: int = 8,
    ) -> List[str]:
        """Project explicit old->new world-state transition lines directly from Layer 3.

        Gives Layer 4 an unambiguous anchor against Dim 2 (PR) false-premise traps
        at zero extra LLM cost, strictly backed by recorded Layer 3 assertion history.
        """
        transitions: List[Tuple[str, str]] = []
        for var in self.variables.values():
            base_active = self.get_base_assertion(var.var_id, current_time=current_time)
            if base_active is None:
                continue
            # Find the most recent superseded BASE assertion with a genuinely different value
            prior_base = None
            for a in reversed(var.assertions):
                if a.assertion_id == base_active.assertion_id:
                    continue
                if a.env_id == "BASE" and a.superseded_by is not None and a.value.strip().lower() != base_active.value.strip().lower():
                    prior_base = a
                    break
            if prior_base is not None:
                old_ts = normalize_iso_date(prior_base.timestamp) or "earlier"
                new_ts = normalize_iso_date(base_active.timestamp) or "recent"
                line = (
                    f"[SUPERSEDED | {old_ts} -> {new_ts}] [{var.domain}] "
                    f"OUTDATED: {prior_base.summary}  ==>  CURRENT: {base_active.summary}"
                )
                transitions.append((normalize_sortable_timestamp(base_active.timestamp or ""), line))
                continue

            # Also surface active tentative overlays that conflict with BASE
            tent_list = self.get_active_tentative_assertions(var.var_id, current_time=current_time)
            if tent_list and tent_list[0].value.strip().lower() != base_active.value.strip().lower():
                ta = tent_list[0]
                old_ts = normalize_iso_date(base_active.timestamp) or "earlier"
                new_ts = normalize_iso_date(ta.timestamp) or "recent"
                line = (
                    f"[TENTATIVE_SHIFT | {old_ts} -> {new_ts}] [{var.domain}] "
                    f"PRIOR: {base_active.summary}  ==>  TENTATIVE NEW: {ta.summary}"
                )
                transitions.append((normalize_sortable_timestamp(ta.timestamp or ""), line))

        transitions.sort(key=lambda pair: pair[0], reverse=True)
        return [line for _, line in transitions[:max_entries]]

    def get_evidence_provenance_status(
        self,
        evidence_ids: Sequence[str],
        *,
        current_time: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Determine whether raw Layer 1 turns cited by `evidence_ids` have been superseded/suspended in Layer 3.

        Returns:
          ("SUPERSEDED", reason) if a BASE world-state assertion derived from these turns was superseded by a newer value;
          ("SUSPENDED", reason)  if a derived memory citing these turns is currently SUSPENDED / TENTATIVELY_SUSPENDED;
          ("ACTIVE", "")         otherwise.
        """
        eid_set = set(evidence_ids or ())
        if not eid_set:
            return "ACTIVE", ""

        # 1) Check superseded BASE world-state assertions citing any of these evidence_ids
        for var in self.variables.values():
            base_active = self.get_base_assertion(var.var_id, current_time=current_time)
            for a in var.assertions:
                if a.env_id != "BASE" or a.superseded_by is None:
                    continue
                if not (eid_set & set(a.source_evidence_ids)):
                    continue
                if base_active is not None and a.value.strip().lower() != base_active.value.strip().lower():
                    return "SUPERSEDED", f"var={var.var_id}"

        # 2) Check derived memories citing any of these evidence_ids
        for mem in self.memories.values():
            if mem.effective_validity in {MemoryValidity.SUSPENDED, MemoryValidity.TENTATIVELY_SUSPENDED}:
                if eid_set & set(mem.source_evidence_ids):
                    return "SUSPENDED", f"invalidated memory ({mem.memory_id})"

        return "ACTIVE", ""

    def summary_stats(self) -> Dict[str, int]:
        counts = {
            "world_state_variables": len(self.variables),
            "derived_memories": len(self.memories),
            "active_memories": 0,
            "suspended_memories": 0,
            "tentatively_suspended_memories": 0,
            "active_tentative_environments": sum(
                1 for k, env in self.environments.items() if k != "BASE" and env.active
            ),
            "propagation_ops_count": self.propagation_ops_count,
        }
        for mem in self.memories.values():
            if mem.effective_validity == MemoryValidity.ACTIVE:
                counts["active_memories"] += 1
            elif mem.effective_validity == MemoryValidity.SUSPENDED:
                counts["suspended_memories"] += 1
            elif mem.effective_validity == MemoryValidity.TENTATIVELY_SUSPENDED:
                counts["tentatively_suspended_memories"] += 1
        return counts
