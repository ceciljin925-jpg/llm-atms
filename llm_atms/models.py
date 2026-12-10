from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Certainty(str, Enum):
    CONFIRMED = "confirmed"
    TENTATIVE = "tentative"


class MemoryValidity(str, Enum):
    ACTIVE = "active"
    TENTATIVELY_SUSPENDED = "tentatively_suspended"
    SUSPENDED = "suspended"  # Confirmed prerequisite violated; preserved in Layer 1
    HISTORICAL = "historical"


class ConditionOp(str, Enum):
    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    IN_SET = "in_set"
    NOT_IN_SET = "not_in_set"


@dataclass(frozen=True)
class RawEvidenceTurn:
    """Layer 1: Immutable append-only conversational evidence unit."""

    evidence_id: str
    session_id: str
    session_index: int
    turn_index: int
    timestamp: str
    role: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorldStateAssertion:
    """An assertion assigning a value to a shared open-domain world-state variable."""

    assertion_id: str
    var_id: str
    canonical_name: str
    value: str
    summary: str
    certainty: Certainty = Certainty.CONFIRMED
    env_id: str = "BASE"
    timestamp: str = ""
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    source_evidence_ids: List[str] = field(default_factory=list)
    is_hard_constraint: bool = False
    constraint_domain: str = "general"
    priority: int = 1  # 1 (low) to 5 (critical hard constraint)
    confidence: float = 1.0
    superseded_by: Optional[str] = None
    active: bool = True


@dataclass
class WorldStateVariable:
    """Left-hand node in the bipartite reactive world-state graph."""

    var_id: str
    canonical_name: str
    aliases: List[str] = field(default_factory=list)
    domain: str = "general"
    description: str = ""
    embedding: Optional[List[float]] = None
    assertions: List[WorldStateAssertion] = field(default_factory=list)
    subscriber_memory_ids: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class AssumptionLiteral:
    """A single prerequisite condition subscribed to a shared world-state variable."""

    var_id: str
    expected_value: str
    op: ConditionOp = ConditionOp.EQUALS
    expected_set: tuple[str, ...] = ()
    description: str = ""

    def evaluate(self, current_value: Optional[str]) -> Optional[bool]:
        """Return True if satisfied, False if violated, None if variable is unknown."""
        if current_value is None:
            return None
        cur = current_value.strip().lower()
        exp = self.expected_value.strip().lower()
        if self.op == ConditionOp.EQUALS:
            return cur == exp
        if self.op == ConditionOp.NOT_EQUALS:
            return cur != exp
        if self.op == ConditionOp.IN_SET:
            return cur in {v.strip().lower() for v in self.expected_set}
        if self.op == ConditionOp.NOT_IN_SET:
            return cur not in {v.strip().lower() for v in self.expected_set}
        raise ValueError(f"Unsupported ConditionOp: {self.op}")


@dataclass
class SupportClause:
    """A conjunctive (AND) clause of assumption literals.

    A DerivedMemory holds a list of SupportClauses interpreted disjunctively (OR):
      Supported iff ANY SupportClause has ALL its literals satisfied (DNF).
    """

    clause_id: str
    literals: List[AssumptionLiteral] = field(default_factory=list)
    label: str = ""


@dataclass
class DerivedMemory:
    """Right-hand node in the bipartite reactive world-state graph."""

    memory_id: str
    content: str
    memory_type: str = "plan_or_habit"  # habit | plan | preference | constraint_derived
    domain: str = "general"
    timestamp: str = ""
    source_evidence_ids: List[str] = field(default_factory=list)
    support_clauses: List[SupportClause] = field(default_factory=list)
    embedding: Optional[List[float]] = None

    # Dynamically maintained ATMS truth-maintenance state (non-destructive)
    base_validity: MemoryValidity = MemoryValidity.ACTIVE
    effective_validity: MemoryValidity = MemoryValidity.ACTIVE
    violated_in_base: List[str] = field(default_factory=list)
    suspended_by_envs: List[str] = field(default_factory=list)
    active_clause_ids: List[str] = field(default_factory=list)
    # Used only in ablation mode (disable_tentative_rollback=True) to model destructive loss
    destructively_invalidated: bool = False


@dataclass
class AssumptionEnvironment:
    """A toggleable ATMS assumption environment for tentative/uncertain updates."""

    env_id: str
    description: str
    created_at: str = ""
    active: bool = True
    assertion_ids: List[str] = field(default_factory=list)
    retracted_at: Optional[str] = None
    retraction_reason: Optional[str] = None


@dataclass
class ConstraintLedgerEntry:
    """A compact governing constraint projected from Layer 3 into Layer 4 Channel 2."""

    var_id: str
    canonical_name: str
    domain: str
    value: str
    summary: str
    certainty: Certainty
    env_id: str
    priority: int
    timestamp: str
    valid_until: Optional[str] = None
    affected_memory_summaries: List[str] = field(default_factory=list)

    def format_line(self) -> str:
        tag = "[TENTATIVE]" if self.certainty == Certainty.TENTATIVE else "[ACTIVE]"
        ts_str = f" | {self.timestamp}" if self.timestamp else ""
        until_str = f" (valid_until: {self.valid_until})" if self.valid_until else ""
        affected = (
            f" -> suspends: {'; '.join(self.affected_memory_summaries[:3])}"
            if self.affected_memory_summaries
            else ""
        )
        return f"{tag}{ts_str} [{self.domain}] {self.summary}{until_str}{affected}"


@dataclass
class ReadoutPacket:
    """Budget-accounted context assembled by Layer 4 for final LLM response generation."""

    query_text: str
    intent_mode: str  # "decision_planning" | "factual_current" | "historical_recall"
    routed_domains: List[str]
    channel2_ledger_lines: List[str]
    channel1_active_memories: List[Dict[str, Any]]
    channel1_blocked_memories: List[Dict[str, Any]]
    channel1_historical_evidence: List[Dict[str, Any]]
    rendered_prompt_context: str
    estimated_tokens_total: int
    estimated_tokens_channel1: int
    estimated_tokens_channel2: int
    budget_limit: int
