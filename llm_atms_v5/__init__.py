"""Isolated LLM-ATMS v5 package: Tri-State Uncertainty Conflict Verification.

Strictly parallel to frozen `llm_atms/` (v4.1-clean-adaptive-ev); imports frozen primitives
read-only so `scripts/verify_freeze_manifest.py` remains 100% VERIFIED at all times.
"""
from .config_v5 import LLMATMSV5Config, V5TriStateConfig
from .layer2_tristate_extractor import (
    V5_CONFLICT_AUDIT_SYSTEM_PROMPT,
    TriStateOpenDomainExtractor,
)
from .layer3_tristate_atms import TriStateBipartiteATMSEngine
from .layer4_tristate_readout import (
    READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT,
    V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT,
    TriStateDualChannelReadout,
)
from .models_v5 import ConflictState, PotentialConflictEdge, ReadTimeVerificationDecision
from .pipeline_v5 import LLMATMSV5Pipeline

__all__ = [
    "ConflictState",
    "PotentialConflictEdge",
    "ReadTimeVerificationDecision",
    "V5TriStateConfig",
    "LLMATMSV5Config",
    "TriStateBipartiteATMSEngine",
    "TriStateOpenDomainExtractor",
    "TriStateDualChannelReadout",
    "LLMATMSV5Pipeline",
    "V5_CONFLICT_AUDIT_SYSTEM_PROMPT",
    "V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT",
    "READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT",
]
