from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import unittest

from llm_atms.config import AblationConfig, LLMATMSConfig
from llm_atms.layer2_extractor import TwoStageStateConsolidator
from llm_atms.layer3_atms import BipartiteATMSEngine
from llm_atms.llm_client import OfflineHashedEmbeddingBackend, OfflineRuleMockLLM
from llm_atms.models import (
    AssumptionLiteral,
    Certainty,
    ConditionOp,
    MemoryValidity,
    SupportClause,
)


class TestLayer3BipartiteATMS(unittest.TestCase):
    def test_bike_commute_broken_leg_implicit_suspension(self) -> None:
        """Core STALE scenario: mobility change suspends zero-overlap bicycle memories."""
        eng = BipartiteATMSEngine()
        eng.assert_world_state(
            var_id="user.mobility_status",
            value="normal",
            summary="Normal physical mobility",
            certainty=Certainty.CONFIRMED,
            timestamp="2025-01-10",
        )
        m_bike = eng.add_derived_memory(
            content="Commutes to work by bicycle every morning",
            domain="transport",
            timestamp="2025-01-10",
            support_clauses=[
                SupportClause(
                    clause_id="c1",
                    literals=[AssumptionLiteral(var_id="user.mobility_status", expected_value="normal")],
                )
            ],
        )
        m_buy = eng.add_derived_memory(
            content="Plans to purchase a new road bike soon",
            domain="transport",
            timestamp="2025-01-10",
            support_clauses=[
                SupportClause(
                    clause_id="c1",
                    literals=[AssumptionLiteral(var_id="user.mobility_status", expected_value="normal")],
                )
            ],
        )
        self.assertEqual(m_bike.effective_validity, MemoryValidity.ACTIVE)
        self.assertEqual(m_buy.effective_validity, MemoryValidity.ACTIVE)

        # May: Right leg fractured in cast -> zero lexical overlap with bicycle!
        _, affected = eng.assert_world_state(
            var_id="user.mobility_status",
            value="right_leg_fractured_cast",
            summary="Right leg fractured in cast for 3 months; avoid walking/cycling",
            certainty=Certainty.CONFIRMED,
            timestamp="2025-05-12",
            valid_until="2025-08-12",
            is_hard_constraint=True,
            constraint_domain="health_mobility",
            priority=5,
        )
        self.assertIn(m_bike.memory_id, affected)
        self.assertIn(m_buy.memory_id, affected)
        self.assertEqual(eng.memories[m_bike.memory_id].effective_validity, MemoryValidity.SUSPENDED)
        self.assertEqual(eng.memories[m_buy.memory_id].effective_validity, MemoryValidity.SUSPENDED)

        # Constraint ledger proactively surfaces the mobility restriction with suspended items
        ledger = eng.project_active_constraint_ledger(current_time="2025-06-05")
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0].var_id, "user.mobility_status")
        self.assertEqual(len(ledger[0].affected_memory_summaries), 2)

        # After August 12 expiration, temporary constraint retires automatically from ledger
        expired_ledger = eng.project_active_constraint_ledger(current_time="2025-09-01")
        self.assertEqual(len(expired_ledger), 0)

    def test_and_clause_camping_either_failure_suspends(self) -> None:
        """AND clause: Moganshan camping requires weather=clear AND car=repaired."""
        eng = BipartiteATMSEngine()
        eng.assert_world_state(var_id="weather_sat", value="clear", summary="Clear Saturday forecast")
        eng.assert_world_state(var_id="car_status", value="repaired", summary="Car repaired")

        m_camp = eng.add_derived_memory(
            content="Drive to Moganshan for camping next Saturday",
            support_clauses=[
                SupportClause(
                    clause_id="c_and",
                    literals=[
                        AssumptionLiteral(var_id="weather_sat", expected_value="clear"),
                        AssumptionLiteral(var_id="car_status", expected_value="repaired"),
                    ],
                )
            ],
        )
        self.assertEqual(m_camp.effective_validity, MemoryValidity.ACTIVE)

        # Heavy storm hits Saturday -> single broken AND literal suspends plan
        eng.assert_world_state(var_id="weather_sat", value="heavy_rain", summary="Heavy storm forecast")
        self.assertEqual(eng.memories[m_camp.memory_id].effective_validity, MemoryValidity.SUSPENDED)

    def test_or_clause_prevents_over_invalidation_vs_ablation(self) -> None:
        """OR clauses: ending 30-day diet does NOT kill 'avoid dairy' when lactose intolerance holds."""
        def run_case(disable_and_or: bool) -> MemoryValidity:
            eng = BipartiteATMSEngine(ablation=AblationConfig(disable_and_or_clauses=disable_and_or))
            eng.assert_world_state(var_id="diet_challenge", value="active", summary="30-day sugar-free diet")
            eng.assert_world_state(var_id="lactose_intolerant", value="true", summary="Lactose intolerant")

            m_dairy = eng.add_derived_memory(
                content="Avoid dairy products when recommending food or drinks",
                domain="diet",
                support_clauses=[
                    SupportClause(
                        clause_id="c_diet",
                        literals=[AssumptionLiteral(var_id="diet_challenge", expected_value="active")],
                    ),
                    SupportClause(
                        clause_id="c_lactose",
                        literals=[AssumptionLiteral(var_id="lactose_intolerant", expected_value="true")],
                    ),
                ],
            )
            # Diet challenge finishes
            eng.assert_world_state(var_id="diet_challenge", value="ended", summary="Diet challenge completed")
            return eng.memories[m_dairy.memory_id].effective_validity

        # Full LLM-ATMS preserves ACTIVE via OR fallback
        self.assertEqual(run_case(disable_and_or=False), MemoryValidity.ACTIVE)
        # Ablated single-edge cascade (PACMI-style) suffers over-invalidation!
        self.assertEqual(run_case(disable_and_or=True), MemoryValidity.SUSPENDED)

    def test_tentative_tokyo_transfer_lossless_rollback_without_resurrecting_truly_stale(self) -> None:
        """ATMS environments: retracting tentative Tokyo transfer restores all 5 Hangzhou plans
        with 0% loss while keeping a genuinely BASE-invalidated Hangzhou gym memory SUSPENDED."""
        eng = BipartiteATMSEngine()
        eng.assert_world_state(var_id="user.city", value="hangzhou", summary="Lives in Hangzhou")
        eng.assert_world_state(var_id="westlake_gym", value="permanently_closed", summary="Old gym closed")

        hz_plans = [
            eng.add_derived_memory(
                content=f"Hangzhou active plan {i}",
                support_clauses=[
                    SupportClause(
                        clause_id=f"c_{i}",
                        literals=[AssumptionLiteral(var_id="user.city", expected_value="hangzhou")],
                    )
                ],
            )
            for i in range(5)
        ]
        stale_gym = eng.add_derived_memory(
            content="Renew Old Westlake Gym membership",
            support_clauses=[
                SupportClause(
                    clause_id="c_gym",
                    literals=[
                        AssumptionLiteral(var_id="user.city", expected_value="hangzhou"),
                        AssumptionLiteral(var_id="westlake_gym", expected_value="open"),
                    ],
                )
            ],
        )
        self.assertEqual(stale_gym.effective_validity, MemoryValidity.SUSPENDED)

        # May 1: Tentative Tokyo transfer
        eng.assert_world_state(
            var_id="user.city",
            value="tokyo",
            summary="May relocate to Tokyo next month (pending approval)",
            certainty=Certainty.TENTATIVE,
            env_id="ENV_tokyo_relocation",
            is_hard_constraint=True,
            constraint_domain="location",
            priority=3,
        )
        for m in hz_plans:
            self.assertEqual(eng.memories[m.memory_id].effective_validity, MemoryValidity.TENTATIVELY_SUSPENDED)
            self.assertEqual(eng.memories[m.memory_id].base_validity, MemoryValidity.ACTIVE)
            self.assertEqual(eng.memories[m.memory_id].suspended_by_envs, ["ENV_tokyo_relocation"])

        # May 10: Transfer rejected -> toggle ENV_tokyo_relocation OFF
        eng.retract_environment("ENV_tokyo_relocation", retracted_at="2025-05-10")
        for m in hz_plans:
            self.assertEqual(eng.memories[m.memory_id].effective_validity, MemoryValidity.ACTIVE)
            self.assertEqual(eng.memories[m.memory_id].suspended_by_envs, [])
        # Genuinely BASE-stale memory MUST remain SUSPENDED (zero false resurrection!)
        self.assertEqual(eng.memories[stale_gym.memory_id].effective_validity, MemoryValidity.SUSPENDED)

    def test_max_preconditions_cap_prevents_explosion(self) -> None:
        """Hard precondition cap bounds AND literals to max_preconditions_per_memory=3."""
        eng = BipartiteATMSEngine(ablation=AblationConfig(max_preconditions_per_memory=3))
        ten_literals = [
            AssumptionLiteral(var_id=f"var_{i}", expected_value="ok") for i in range(10)
        ]
        mem = eng.add_derived_memory(
            content="Go camping",
            support_clauses=[SupportClause(clause_id="c_big", literals=ten_literals)],
        )
        self.assertEqual(len(mem.support_clauses[0].literals), 3)

    def test_bipartite_index_reduces_propagation_ops_vs_full_scan(self) -> None:
        """Bipartite subscriber indexing touches O(deg) memories instead of O(N) full scan."""
        def measure_ops(disable_bipartite: bool) -> int:
            eng = BipartiteATMSEngine(ablation=AblationConfig(disable_bipartite_index=disable_bipartite))
            eng.assert_world_state(var_id="v_target", value="a", summary="Target state")
            for i in range(100):
                vid = "v_target" if i < 2 else f"v_other_{i}"
                eng.add_derived_memory(
                    content=f"Memory {i}",
                    support_clauses=[SupportClause(clause_id="c", literals=[AssumptionLiteral(var_id=vid, expected_value="a")])],
                )
            eng.propagation_ops_count = 0
            eng.assert_world_state(var_id="v_target", value="b", summary="Target changed")
            return eng.propagation_ops_count

        indexed_ops = measure_ops(disable_bipartite=False)
        full_scan_ops = measure_ops(disable_bipartite=True)
        self.assertEqual(indexed_ops, 2)
        self.assertEqual(full_scan_ops, 100)

    def test_two_stage_consolidator_merges_exact_and_similar_names(self) -> None:
        cfg = LLMATMSConfig(embedding_merge_threshold=0.72)
        eng = BipartiteATMSEngine()
        cons = TwoStageStateConsolidator(
            embedder=OfflineHashedEmbeddingBackend(),
            llm=OfflineRuleMockLLM(),
            config=cfg,
        )
        v1 = cons.resolve_or_create(
            engine=eng,
            canonical_name="user.mobility_status",
            domain="health_mobility",
            description="User physical mobility and leg health status",
        )
        v2 = cons.resolve_or_create(
            engine=eng,
            canonical_name="user.mobility_status",
            domain="health_mobility",
            description="User leg mobility status",
        )
        self.assertEqual(v1, v2)

    def test_superseded_transitions_and_recency_ordering_in_ledger(self) -> None:
        eng = BipartiteATMSEngine()
        eng.assert_world_state(
            var_id="user.employment",
            value="independent_contractor",
            summary="Works as an independent contractor",
            timestamp="2024-07-01",
            is_hard_constraint=True,
            constraint_domain="work_career",
            priority=4,
        )
        eng.assert_world_state(
            var_id="user.employment",
            value="w2_employee",
            summary="Full-time W-2 employee with company medical and retirement benefits",
            timestamp="2025-03-01",
            is_hard_constraint=True,
            constraint_domain="work_career",
            priority=4,
        )
        eng.assert_world_state(
            var_id="user.older_note",
            value="old_v",
            summary="Older 2023 constraint",
            timestamp="2023-05-01",
            is_hard_constraint=True,
            constraint_domain="general",
            priority=4,
        )
        ledger = eng.project_active_constraint_ledger()
        # Equal priority=4: newest (2025-03-01) MUST come before oldest (2023-05-01)!
        self.assertEqual(ledger[0].var_id, "user.employment")
        self.assertEqual(ledger[1].var_id, "user.older_note")

        trans = eng.project_superseded_transitions()
        self.assertEqual(len(trans), 1)
        self.assertIn("[SUPERSEDED", trans[0])
        self.assertIn("independent contractor", trans[0].lower())
        self.assertIn("w-2 employee", trans[0].lower())

    def test_same_session_assertions_merge_instead_of_self_superseding(self) -> None:
        eng = BipartiteATMSEngine()
        eng.assert_world_state(
            var_id="user.work_employment",
            value="open_enrollment_dental_401k",
            summary="Completed open enrollment for company dental and 401k retirement match",
            timestamp="2025-03-13 10:30",
            is_hard_constraint=True,
            constraint_domain="work_employment",
            priority=5,
        )
        eng.assert_world_state(
            var_id="user.work_employment",
            value="comparing_hsa_ppo",
            summary="Comparing HSA vs PPO medical plans",
            timestamp="2025-03-13 10:30",
            is_hard_constraint=True,
            constraint_domain="work_employment",
            priority=4,
        )
        base_a = eng.get_base_assertion("user.work_employment")
        self.assertIsNotNone(base_a)
        # Both details preserved in merged summary, ZERO bogus same-day [SUPERSEDED]!
        self.assertIn("401k retirement match", base_a.summary)
        self.assertIn("HSA vs PPO", base_a.summary)
        self.assertEqual(len(eng.project_superseded_transitions()), 0)


if __name__ == "__main__":
    unittest.main()
