from __future__ import annotations

from dataclasses import dataclass, field

from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig


@dataclass
class V5TriStateConfig:
    """Explicit ablation and gating controls for LLM-ATMS v5.1 tri-state conflict verification.

    Key empirical design lesson (validated on strict Dev-Val-10 before freeze):
      - Keeping write-time Layer 2 on the clean binary conflict auditor (`enable_tristate_audit=False`
        by default) avoids the write-time "middle-tier escape hatch" that downgrades clear conflicts
        and floods 50-session graphs with noisy soft edges; `enable_tristate_audit=True` remains
        available as an explicit ablation switch.
      - Read-time unified verification (`enable_readtime_verifier=True`) combines:
          1) Counter-evidence-aware Channel 2 constraint routing,
          2) Unified chronological conflict & query-premise auditing across routed variables (Ch2),
             retrieved derived memories (Ch1A), and top raw evidence excerpts (Ch1B),
          3) Non-corrupting rendering (newer active constraints are never downgraded to outdated).
    """

    # Switch A (ablation): Write-time soft potential_conflict edges in Call 2B (default False).
    enable_tristate_audit: bool = False

    # Switch B (core v5.1): Unified query-conditioned Layer 4 read-time conflict & premise auditor.
    enable_readtime_verifier: bool = True

    # Switch C: Cross-date tension & premise trigger over the unified Ch2 + Ch1A + Ch1B bundle.
    enable_cross_date_tension_trigger: bool = True

    # Switch D (ablation): Counter-evidence router prompt override (default False: keep frozen v4.1 router
    # so Channel 2 is never diluted when no conflict exists; use private lookahead instead).
    enable_counter_evidence_router: bool = False

    # Switch E: Include top retrieved Channel 1A derived memories & Channel 1B raw evidence
    # snippets in the read-time auditor bundle (recovers updates stored in DM/Evidence rather than WS).
    include_ch1_in_verifier_bundle: bool = True

    # Switch F (core v5.2): Privately include up to N newer-dated world-state variables sharing the
    # same root domain (or high semantic similarity) in the read-time auditor bundle ONLY — never
    # injected into Channel 2 unless verified SUPERSEDED, ensuring zero noise on factual QA.
    enable_private_newer_lookahead: bool = True
    max_private_lookahead_vars: int = 4

    # Hard per-session cap on new potential_conflict edges when Switch A is enabled.
    max_potential_conflicts_per_session: int = 3

    # Hard cap on candidate variable pairs inspected in legacy pairwise mode.
    max_readtime_verify_pairs: int = 10

    # Max active Channel 1A memories and Channel 1B raw snippets included in unified audit bundle.
    max_verifier_memories: int = 6
    max_verifier_evidence: int = 4

    # Max POTENTIAL_CONFLICT warning lines rendered in Channel 2 (prevents budget crowding).
    max_potential_conflict_lines: int = 2

    # System-2 read-time verifier reasoning effort on the exact same backbone model (default "medium").
    verifier_reasoning_effort: str = "medium"

    # If True, verified SUPERSEDED outcomes persist back into Layer 3 BASE state;
    # default False keeps read-time verification side-effect-free for reproducible multi-query ablations.
    persist_verified_supersession: bool = False


@dataclass
class LLMATMSV5Config(LLMATMSConfig):
    """v5.1 configuration extending frozen LLMATMSConfig without modifying any frozen defaults."""

    ablation: AblationConfig = field(default_factory=AblationConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    tristate: V5TriStateConfig = field(default_factory=V5TriStateConfig)
