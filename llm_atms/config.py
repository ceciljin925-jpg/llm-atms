from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AblationConfig:
    """Explicit 4-switch ablation controls matching our thesis hypotheses."""

    # Switch 1: If True, disable shared world-state bipartite indexing
    # (degrades toward direct pairwise memory matching).
    disable_bipartite_index: bool = False

    # Switch 2: If True, collapse AND/OR DNF support clauses into single-edge
    # invalidation (PACMI-style cascade: any single failed condition invalidates).
    disable_and_or_clauses: bool = False

    # Switch 3: If True, treat tentative updates as destructive BASE overwrites
    # instead of reversible ATMS assumption environments.
    disable_tentative_rollback: bool = False

    # Switch 4: If True, disable Channel 2 (Active Constraint Ledger) so readout
    # relies solely on Channel 1 validity-filtered retrieval (passive defense only).
    disable_constraint_ledger: bool = False

    # Hard cap on explicit preconditions extracted per derived memory
    # to prevent unbounded commonsense-assumption explosion.
    max_preconditions_per_memory: int = 3


@dataclass
class BudgetConfig:
    """Strict equal-budget token allocation for fair baseline comparisons."""

    total_readout_token_budget: int = 1800
    max_ledger_token_budget: int = 550
    max_ledger_entries: int = 12
    channel1_top_k: int = 6
    history_top_k: int = 10
    evidence_snippet_chars: int = 520
    # Approximate chars-per-token heuristic when tiktoken is unavailable offline.
    chars_per_token_estimate: float = 4.0


@dataclass
class LLMATMSConfig:
    """Top-level configuration for the 4-layer LLM-ATMS system."""

    ablation: AblationConfig = field(default_factory=AblationConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)

    # Layer 2 consolidation thresholds (v4-clean: tightened auto-merge to avoid
    # silently collapsing parallel activities into a single mutually exclusive variable)
    embedding_merge_threshold: float = 0.92
    embedding_borderline_min: float = 0.48
    embedding_candidate_top_k: int = 3
    use_llm_merge_confirmation: bool = True

    # Layer 4 Channel 1 relevance thresholds
    channel1_min_memory_sim: float = 0.18
    channel1_min_evidence_dense_sim: float = 0.28

    # Safety boundary: prevent accidental paid API calls from local workstation IP
    allow_remote_api_calls: bool = False
