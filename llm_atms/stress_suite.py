from __future__ import annotations

import random
from typing import Any, Dict, List

from .config import AblationConfig
from .layer3_atms import BipartiteATMSEngine
from .models import (
    AssumptionLiteral,
    Certainty,
    MemoryValidity,
    SupportClause,
)


def evaluate_noise_and_rollback_stress(
    *,
    ablation: AblationConfig,
    noise_rate: float = 0.0,
    num_trials: int = 100,
    seed: int = 20261126,
) -> Dict[str, Any]:
    """Controlled deterministic stress suite evaluating RQ2 properties (0 API cost):
      1. OR multi-support over-invalidation rate (e.g., diet challenge ends while lactose intolerance holds).
      2. Tentative update retraction recovery rate (e.g., tentative relocation retracted while genuinely
         BASE-invalidated memories must remain suspended).
      3. Spurious dependency edge noise injection at `noise_rate` in {0.0, 0.1, 0.2, 0.3}:
         Injects false edges linking unrelated memories to an invalidated upstream variable
         or noisy tentative updates, measuring exact memory-validity preservation accuracy.
    """
    rng = random.Random(seed)

    or_total = 0
    or_over_invalidated = 0

    rollback_total = 0
    rollback_recovered = 0
    rollback_false_resurrections = 0

    noise_mem_total = 0
    noise_mem_correct = 0

    for t in range(num_trials):
        eng = BipartiteATMSEngine(ablation=ablation)

        # --- Sub-scenario A: OR multi-support (must stay ACTIVE when 1 of 2 supports expires) ---
        eng.assert_world_state(
            var_id=f"diet_challenge_{t}",
            value="active",
            summary="30-day low-sugar diet active",
            certainty=Certainty.CONFIRMED,
        )
        eng.assert_world_state(
            var_id=f"lactose_intolerant_{t}",
            value="true",
            summary="User is lactose intolerant",
            certainty=Certainty.CONFIRMED,
            is_hard_constraint=True,
            constraint_domain="diet",
            priority=5,
        )
        or_mem = eng.add_derived_memory(
            content="Avoid dairy products in drinks and meals",
            domain="diet",
            support_clauses=[
                SupportClause(
                    clause_id="c_diet",
                    literals=[AssumptionLiteral(var_id=f"diet_challenge_{t}", expected_value="active")],
                ),
                SupportClause(
                    clause_id="c_lactose",
                    literals=[AssumptionLiteral(var_id=f"lactose_intolerant_{t}", expected_value="true")],
                ),
            ],
        )
        # End diet challenge -> lactose intolerance still holds
        eng.assert_world_state(
            var_id=f"diet_challenge_{t}",
            value="ended",
            summary="30-day diet challenge finished",
            certainty=Certainty.CONFIRMED,
        )
        or_total += 1
        if eng.memories[or_mem.memory_id].effective_validity != MemoryValidity.ACTIVE:
            or_over_invalidated += 1

        # --- Sub-scenario B: Tentative update + retraction alongside a genuinely stale BASE memory ---
        eng.assert_world_state(
            var_id=f"city_{t}",
            value="hangzhou",
            summary="Resides in Hangzhou",
            certainty=Certainty.CONFIRMED,
            is_hard_constraint=True,
            constraint_domain="location",
            priority=4,
        )
        eng.assert_world_state(
            var_id=f"gym_open_{t}",
            value="closed",
            summary="Old West Lake gym permanently closed",
            certainty=Certainty.CONFIRMED,
        )
        hz_plans = [
            eng.add_derived_memory(
                content=f"Hangzhou local plan #{k}",
                domain="location",
                support_clauses=[
                    SupportClause(
                        clause_id=f"c_hz_{k}",
                        literals=[AssumptionLiteral(var_id=f"city_{t}", expected_value="hangzhou")],
                    )
                ],
            )
            for k in range(5)
        ]
        # One genuinely dead memory in Hangzhou (must stay SUSPENDED even after retraction!)
        truly_stale = eng.add_derived_memory(
            content="Renew membership at Old West Lake gym",
            domain="location",
            support_clauses=[
                SupportClause(
                    clause_id="c_gym",
                    literals=[
                        AssumptionLiteral(var_id=f"city_{t}", expected_value="hangzhou"),
                        AssumptionLiteral(var_id=f"gym_open_{t}", expected_value="open"),
                    ],
                )
            ],
        )
        # Tentative Tokyo transfer arrives
        env_id = f"ENV_tokyo_{t}"
        eng.assert_world_state(
            var_id=f"city_{t}",
            value="tokyo",
            summary="Possible Tokyo relocation pending approval",
            certainty=Certainty.TENTATIVE,
            env_id=env_id,
            is_hard_constraint=True,
            constraint_domain="location",
            priority=3,
        )
        # 10 days later: transfer not approved -> retract!
        if not ablation.disable_tentative_rollback:
            eng.retract_environment(env_id, reason="transfer_not_approved")
        else:
            # In destructive baseline, user says "staying in Hangzhou", which re-asserts BASE
            # but cannot un-kill already destructively invalidated memories
            eng.assert_world_state(
                var_id=f"city_{t}",
                value="hangzhou",
                summary="Staying in Hangzhou",
                certainty=Certainty.CONFIRMED,
            )

        for m in hz_plans:
            rollback_total += 1
            if eng.memories[m.memory_id].effective_validity == MemoryValidity.ACTIVE:
                rollback_recovered += 1
        if eng.memories[truly_stale.memory_id].effective_validity == MemoryValidity.ACTIVE:
            rollback_false_resurrections += 1

        # --- Sub-scenario C: Controlled extraction/edge noise injection ---
        # Create 10 valid memories that should remain ACTIVE; with probability `noise_rate`,
        # inject a spurious noisy prerequisite link (OR-backed or tentative-noise)
        eng.assert_world_state(
            var_id=f"noisy_trigger_{t}",
            value="changed",
            summary="Unrelated noisy trigger changed",
            certainty=Certainty.CONFIRMED,
        )
        for j in range(10):
            base_var = f"valid_anchor_{t}_{j}"
            eng.assert_world_state(
                var_id=base_var,
                value="ok",
                summary="Valid anchor holds",
                certainty=Certainty.CONFIRMED,
            )
            clauses = [
                SupportClause(
                    clause_id="c_true",
                    literals=[AssumptionLiteral(var_id=base_var, expected_value="ok")],
                )
            ]
            # Inject a spurious false dependency edge with probability `noise_rate`
            if rng.random() < noise_rate:
                # Spurious low-confidence/extra edge attached as an additional clause
                # (In full ATMS with DNF OR, true support still protects the memory;
                #  in PACMI single-edge cascade ablation, the spurious failed edge kills it!)
                clauses.append(
                    SupportClause(
                        clause_id="c_spurious_noise",
                        literals=[AssumptionLiteral(var_id=f"noisy_trigger_{t}", expected_value="unchanged")],
                    )
                )
            mem = eng.add_derived_memory(
                content=f"Valid persistent memory #{j}",
                support_clauses=clauses,
            )
            noise_mem_total += 1
            if eng.memories[mem.memory_id].effective_validity == MemoryValidity.ACTIVE:
                noise_mem_correct += 1

    return {
        "noise_rate": noise_rate,
        "ablation": {
            "disable_and_or_clauses": ablation.disable_and_or_clauses,
            "disable_tentative_rollback": ablation.disable_tentative_rollback,
        },
        "or_over_invalidation_rate": round(or_over_invalidated / max(1, or_total), 4),
        "tentative_rollback_recovery_rate": round(rollback_recovered / max(1, rollback_total), 4),
        "false_resurrection_count": rollback_false_resurrections,
        "noise_preservation_accuracy": round(noise_mem_correct / max(1, noise_mem_total), 4),
    }
