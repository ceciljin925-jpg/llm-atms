from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class ConflictState(str, Enum):
    """Tri-state conflict classification replacing binary ACTIVE vs SUPERSEDED gating."""

    ACTIVE = "active"
    POTENTIAL_CONFLICT = "potential_conflict"
    SUPERSEDED = "superseded"


@dataclass
class PotentialConflictEdge:
    """Non-destructive write-time soft conflict edge stored in Layer 3.

    Unlike a confirmed SUPERSEDED overwrite, registering a PotentialConflictEdge NEVER
    immediately suspends subscribed derived memories during write-time ingestion, preserving
    low global false-suspension rates (~15-17%) over 50-session histories while flagging
    ambiguous cross-domain tensions for focused query-time verification in Layer 4.
    """

    edge_id: str
    old_var_id: str
    new_var_id: str
    conflict_type: str
    rationale: str
    confidence: str = "medium"  # "medium" | "low"
    created_at: str = ""
    trigger_env_id: str = "BASE"
    trigger_assertion_id: Optional[str] = None
    status: str = "unverified"  # unverified | verified_superseded | verified_active | kept_potential
    active: bool = True


@dataclass
class ReadTimeVerificationDecision:
    """Result of focused Layer 4 read-time conflict verification for one variable pair."""

    old_var_id: str
    new_var_id: str
    verdict: ConflictState
    conflict_type: str = ""
    reason: str = ""
    source_edge_id: Optional[str] = None
