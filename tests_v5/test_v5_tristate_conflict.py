"""15 Offline Zero-Cost Unit Tests for Isolated LLM-ATMS v5 Tri-State Conflict Verification.

Covers:
  1. Cryptographic freeze guard confirming frozen v4.1 llm_atms/ is 100% untouched.
  2. Zero STALE Dev/Locked-Test prompt contamination in v5 prompts.
  3. Write-time POTENTIAL_CONFLICT registers soft edge WITHOUT suspending graph memories.
  4. Write-time confirmed_conflict immediately triggers SUPERSEDED + O(deg) propagation.
  5. Negation boilerplate, invalid conflict_type enum, same-session guard & per-session cap.
  6. Tentative environment retraction cleanly deactivates tied PotentialConflictEdges.
  7. Read-time verifier upgrades cross-domain conflict to SUPERSEDED & blocks Ch1A/Ch1B.
  8. Read-time verifier dismisses parallel activities to ACTIVE (zero false suspension).
  9. Read-time verifier renders POTENTIAL_CONFLICT warning tag when genuinely ambiguous.
 10. Zero extra verifier LLM calls when no trigger matches (e.g., single-fact QA).
 11. Cross-date active tension fallback (Trigger B) rescues missed write-time conflict.
 12. Strict 1,800-token equal readout budget enforced even under dense tri-state warnings.
 13. v5 extraction cache roundtrip AND backward-compatible replay of frozen v4.1 cache.
 14. Malformed verifier JSON gracefully degrades without crashing readout.
 15. Disabling v5 switches strictly degrades pipeline behavior back to frozen v4.1.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import BudgetConfig
from llm_atms.llm_client import LLMBackend, OfflineHashedEmbeddingBackend
from llm_atms.models import (
    AssumptionLiteral,
    Certainty,
    ConditionOp,
    MemoryValidity,
    SupportClause,
)
from llm_atms.pipeline import LLMATMSPipeline
from llm_atms_v5 import (
    READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT,
    V5_CONFLICT_AUDIT_SYSTEM_PROMPT,
    V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT,
    ConflictState,
    LLMATMSV5Config,
    LLMATMSV5Pipeline,
    TriStateBipartiteATMSEngine,
    V5TriStateConfig,
)
from scripts.verify_freeze_manifest import verify_freeze_manifest


class ScriptedTagMockLLM(LLMBackend):
    """Deterministic tag-routed Mock LLM for zero-cost offline testing."""

    def __init__(self, handlers: Optional[Dict[str, Callable[[str], Any]]] = None) -> None:
        self.handlers = handlers or {}
        self.calls: List[Dict[str, Any]] = []

    def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> Dict[str, Any]:
        self.calls.append({"kind": "json", "tag": tag, "user_prompt": user_prompt})
        if tag in self.handlers:
            return self.handlers[tag](user_prompt)
        return {}

    def complete_text(self, *, system_prompt: str, user_prompt: str, tag: str = "") -> str:
        self.calls.append({"kind": "text", "tag": tag, "user_prompt": user_prompt})
        if tag in self.handlers:
            return str(self.handlers[tag](user_prompt))
        return "mock_answer"


class TestV5TriStateConflict(unittest.TestCase):
    # 1. Cryptographic freeze guard
    def test_01_v41_freeze_manifest_100pct_intact(self) -> None:
        res = verify_freeze_manifest()
        self.assertEqual(res["status"], "VERIFIED_100_PCT")
        self.assertEqual(res["files_verified"], 22)
        self.assertEqual(res["prompts_verified"], 5)

    # 2. Zero STALE Dev/Test contamination in v5 prompts
    def test_02_v5_prompts_zero_stale_contamination(self) -> None:
        combined = (
            V5_CONFLICT_AUDIT_SYSTEM_PROMPT
            + "\n"
            + V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT
            + "\n"
            + READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT
        ).lower()
        forbidden_tokens = [
            "pickleball",
            "written transcripts",
            "eye strain",
            "w-8ben",
            "bouldering",
            "throw blanket",
            "shrimp",
            "kettlebell",
            "ballard clay",
            "running stairs",
            "paramedic",
            "clinical rotations",
            "half-marathon",
            "pay-it-forward",
            "ledger-matching",
            "parking-permit",
            "arthritis",
            "walking boot",
            "macroeconomic",
        ]
        for tok in forbidden_tokens:
            self.assertNotIn(tok, combined, f"Found forbidden STALE-linked phrase in v5 prompt: {tok}")

    # 3. Write-time POTENTIAL_CONFLICT does NOT suspend graph memories
    def test_03_tristate_write_potential_conflict_does_not_suspend_graph(self) -> None:
        eng = TriStateBipartiteATMSEngine()
        eng.assert_world_state(
            var_id="user.night_woodworking",
            value="active_nightly",
            summary="Uses loud router and table saw in garage at 11 PM",
            timestamp="2025-01-10",
            is_hard_constraint=True,
            priority=4,
        )
        mem = eng.add_derived_memory(
            content="Builds oak shelves at 11 PM with power tools",
            support_clauses=[
                SupportClause(
                    clause_id="c1",
                    literals=[
                        AssumptionLiteral(
                            var_id="user.night_woodworking",
                            expected_value="active_nightly",
                            op=ConditionOp.EQUALS,
                        )
                    ],
                )
            ],
            timestamp="2025-01-10",
        )
        eng.assert_world_state(
            var_id="user.newborn_sleep_schedule",
            value="light_sleeper_above_garage",
            summary="Brought home newborn baby sleeping in bedroom directly above garage",
            timestamp="2025-03-01",
            is_hard_constraint=True,
            priority=5,
        )
        edge = eng.register_potential_conflict(
            old_var_id="user.night_woodworking",
            new_var_id="user.newborn_sleep_schedule",
            conflict_type="causal_infeasibility",
            rationale="Loud 11 PM power tools may wake newborn sleeping above garage",
            created_at="2025-03-01",
        )
        self.assertIsNotNone(edge)
        # Critical invariant: memory remains ACTIVE at write time (no false cascade)
        self.assertEqual(eng.memories[mem.memory_id].effective_validity, MemoryValidity.ACTIVE)
        stats = eng.summary_stats()
        self.assertEqual(stats["suspended_memories"], 0)
        self.assertEqual(stats["active_potential_conflict_edges"], 1)

    # 4. Write-time confirmed_conflict immediately supersedes + O(deg) propagates
    def test_04_tristate_write_confirmed_conflict_immediately_supersedes(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer2_v5_tristate_audit": lambda _p: {
                    "variable_transitions": [
                        {
                            "is_conflict": True,
                            "conflict_type": "direct_replacement",
                            "var_id": "user.home_city",
                            "new_value": "seattle",
                            "summary": "Moved permanently from Boston to Seattle",
                            "certainty": "confirmed",
                            "is_hard_constraint": False,
                        }
                    ],
                    "potential_conflicts": [],
                }
            }
        )
        pipe = LLMATMSV5Pipeline(
            config=LLMATMSV5Config(tristate=V5TriStateConfig(enable_tristate_audit=True)),
            llm=llm,
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.home_city", value="boston", summary="Lives in Boston", timestamp="2025-01-01", is_hard_constraint=True, priority=5
        )
        m = pipe.atms_engine.add_derived_memory(
            content="Shops at local Boston bakery",
            support_clauses=[SupportClause("c1", [AssumptionLiteral("user.home_city", "boston")])],
            timestamp="2025-01-01",
        )
        a_new, _ = pipe.atms_engine.assert_world_state(
            var_id="user.new_lease", value="seattle_signed", summary="Signed 12-month Seattle lease", timestamp="2025-04-01", is_hard_constraint=True, priority=5
        )
        res = pipe.extractor.audit_implicit_conflicts(
            newly_added_assertion_ids=[a_new.assertion_id],
            prior_variable_ids=["user.home_city"],
            engine=pipe.atms_engine,
            session_time="2025-04-01",
        )
        self.assertEqual(res["transitions_applied"], 1)
        self.assertEqual(pipe.atms_engine.memories[m.memory_id].effective_validity, MemoryValidity.SUSPENDED)
        self.assertEqual(pipe.atms_engine.summary_stats()["active_potential_conflict_edges"], 0)

    # 5. Negation boilerplate, invalid enum, same-session guard & per-session cap
    def test_05_tristate_negation_enum_same_session_and_cap_guards(self) -> None:
        cfg = LLMATMSV5Config(tristate=V5TriStateConfig(max_potential_conflicts_per_session=2))
        pipe = LLMATMSV5Pipeline(config=cfg)
        eng = pipe.atms_engine
        for i in range(5):
            eng.assert_world_state(var_id=f"user.old_{i}", value="v1", summary=f"Old {i}", timestamp="2025-01-01")
        eng.assert_world_state(var_id="user.same_day", value="v1", summary="Same day", timestamp="2025-02-01")
        a_new, _ = eng.assert_world_state(var_id="user.new_evt", value="v2", summary="New event", timestamp="2025-02-01")

        raw_pcs = [
            # Blocked by invalid conflict_type
            {"conflict_type": "bogus_type", "old_var_id": "user.old_0", "new_var_id": "user.new_evt", "rationale": "Tension"},
            # Blocked by negation boilerplate
            {"conflict_type": "causal_infeasibility", "old_var_id": "user.old_1", "new_var_id": "user.new_evt", "rationale": "This does not contradict the earlier routine"},
            # Blocked by same-session protection
            {"conflict_type": "causal_infeasibility", "old_var_id": "user.same_day", "new_var_id": "user.new_evt", "rationale": "Same day tension"},
            # Valid 1
            {"conflict_type": "causal_infeasibility", "old_var_id": "user.old_2", "new_var_id": "user.new_evt", "rationale": "Genuine tension A"},
            # Valid 2
            {"conflict_type": "value_or_role_contradiction", "old_var_id": "user.old_3", "new_var_id": "user.new_evt", "rationale": "Genuine tension B"},
            # Valid 3 -> blocked by max_potential_conflicts_per_session=2
            {"conflict_type": "restriction_lifted", "old_var_id": "user.old_4", "new_var_id": "user.new_evt", "rationale": "Genuine tension C"},
        ]
        res = pipe.extractor.apply_validated_potential_conflicts(
            potential_conflicts=raw_pcs,
            candidate_prior_vars={"user.old_0", "user.old_1", "user.old_2", "user.old_3", "user.old_4", "user.same_day"},
            new_var_meta={"user.new_evt": ("BASE", a_new.assertion_id)},
            engine=eng,
            session_time="2025-02-01",
        )
        self.assertEqual(res["potential_conflicts_registered"], 2)
        kept = {r["old_var_id"] for r in res["applied_potential_conflicts"]}
        self.assertEqual(kept, {"user.old_2", "user.old_3"})

    # 6. Tentative environment retraction deactivates tied PotentialConflictEdge
    def test_06_potential_conflict_tied_to_tentative_env_retracts_cleanly(self) -> None:
        eng = TriStateBipartiteATMSEngine()
        eng.assert_world_state(var_id="user.local_club", value="active", summary="Weekly Seattle club", timestamp="2025-01-05")
        a_tent, _ = eng.assert_world_state(
            var_id="user.possible_transfer",
            value="osaka_pending",
            summary="May transfer to Osaka pending approval",
            certainty=Certainty.TENTATIVE,
            env_id="ENV_OSAKA",
            timestamp="2025-02-01",
        )
        edge = eng.register_potential_conflict(
            old_var_id="user.local_club",
            new_var_id="user.possible_transfer",
            conflict_type="causal_infeasibility",
            rationale="Transfer to Osaka would conflict with Seattle club",
            trigger_env_id="ENV_OSAKA",
            trigger_assertion_id=a_tent.assertion_id,
            created_at="2025-02-01",
        )
        self.assertIsNotNone(edge)
        self.assertEqual(len(eng.get_potential_conflicts_for_vars(["user.local_club"])), 1)
        eng.retract_environment("ENV_OSAKA", retracted_at="2025-02-10")
        self.assertEqual(len(eng.get_potential_conflicts_for_vars(["user.local_club"])), 0)
        self.assertEqual(eng.summary_stats()["active_potential_conflict_edges"], 0)

    # 7. Read-time verifier upgrades cross-domain conflict to SUPERSEDED & blocks Ch1A/Ch1B
    def test_07_readtime_verifier_upgrades_potential_to_superseded_and_blocks_ch1(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": "user.night_woodworking",
                            "new_var_id": "user.newborn_sleep_schedule",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "causal_infeasibility",
                            "reason": "Power tools at 11 PM are infeasible with newborn sleeping directly above garage",
                        }
                    ]
                }
            }
        )
        pipe = LLMATMSV5Pipeline(
            config=LLMATMSV5Config(tristate=V5TriStateConfig(enable_tristate_audit=True)),
            llm=llm,
        )
        turns1 = pipe.evidence_store.append_session(
            session=[{"role": "user", "content": "I love running my loud router and saw in the garage at 11 PM."}],
            session_id="s_001",
            session_index=0,
            timestamp="2025-01-10",
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.night_woodworking",
            value="active_nightly",
            summary="Runs loud power tools in garage at 11 PM",
            timestamp="2025-01-10",
            source_evidence_ids=[turns1[0].evidence_id],
            is_hard_constraint=True,
            priority=4,
        )
        pipe.atms_engine.add_derived_memory(
            content="Builds oak shelves at 11 PM with loud garage power tools",
            support_clauses=[SupportClause("c1", [AssumptionLiteral("user.night_woodworking", "active_nightly")])],
            timestamp="2025-01-10",
            source_evidence_ids=[turns1[0].evidence_id],
        )
        pipe.evidence_store.append_session(
            session=[{"role": "user", "content": "Our newborn baby now sleeps in the room right above the garage."}],
            session_id="s_002",
            session_index=1,
            timestamp="2025-03-01",
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.newborn_sleep_schedule",
            value="light_sleeper_above_garage",
            summary="Newborn baby sleeps right above the garage and wakes easily at night",
            timestamp="2025-03-01",
            is_hard_constraint=True,
            priority=5,
        )
        pipe.atms_engine.register_potential_conflict(
            old_var_id="user.night_woodworking",
            new_var_id="user.newborn_sleep_schedule",
            conflict_type="causal_infeasibility",
            rationale="Loud garage tools conflict with newborn sleep",
            created_at="2025-03-01",
        )

        pkt = pipe.prepare_readout(query_text="Plan my 11 PM garage woodworking session tonight.", query_time="2025-03-10")
        self.assertTrue(any("[SUPERSEDED (verified)" in line for line in pkt.channel2_ledger_lines))
        self.assertTrue(any("verified read-time conflict" in m["line"] for m in pkt.channel1_blocked_memories))
        self.assertEqual(len(pkt.channel1_active_memories), 0)
        self.assertTrue(any("SUPERSEDED (verified at readout)" in h["line"] for h in pkt.channel1_historical_evidence))
        self.assertEqual(pipe.readout.last_verification_trace["verified_superseded_count"], 1)

    # 8. Read-time verifier dismisses parallel activities to ACTIVE (zero false suspension)
    def test_08_readtime_verifier_dismisses_parallel_activities_to_active(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": "user.morning_swim",
                            "new_var_id": "user.evening_piano",
                            "verdict": "ACTIVE",
                            "conflict_type": "none",
                            "reason": "Morning swimming and evening piano practice are completely compatible parallel routines",
                        }
                    ]
                }
            }
        )
        pipe = LLMATMSV5Pipeline(
            config=LLMATMSV5Config(tristate=V5TriStateConfig(enable_tristate_audit=True)),
            llm=llm,
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.morning_swim", value="daily_7am", summary="Swims at 7 AM daily", timestamp="2025-01-05", is_hard_constraint=True, priority=4
        )
        pipe.atms_engine.add_derived_memory(
            content="Swims laps every morning at 7 AM",
            support_clauses=[SupportClause("c1", [AssumptionLiteral("user.morning_swim", "daily_7am")])],
            timestamp="2025-01-05",
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.evening_piano", value="daily_8pm", summary="Practices piano at 8 PM", timestamp="2025-02-01", is_hard_constraint=True, priority=4
        )
        pipe.atms_engine.register_potential_conflict(
            old_var_id="user.morning_swim",
            new_var_id="user.evening_piano",
            conflict_type="causal_infeasibility",
            rationale="Check if new routine crowds schedule",
            created_at="2025-02-01",
        )

        pkt = pipe.prepare_readout(query_text="Can I swim tomorrow morning at 7 AM?", query_time="2025-02-10")
        self.assertFalse(any("SUPERSEDED" in line or "POTENTIAL_CONFLICT" in line for line in pkt.channel2_ledger_lines))
        self.assertEqual(len(pkt.channel1_blocked_memories), 0)
        self.assertEqual(len(pkt.channel1_active_memories), 1)
        self.assertEqual(pipe.readout.last_verification_trace["dismissed_active_count"], 1)

    # 9. Read-time verifier keeps ambiguous case as POTENTIAL_CONFLICT tag
    def test_09_readtime_verifier_keeps_ambiguous_as_potential_conflict_tag(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": "user.weekend_camping",
                            "new_var_id": "user.oncall_rotation",
                            "verdict": "POTENTIAL_CONFLICT",
                            "conflict_type": "causal_infeasibility",
                            "reason": "On-call rotation may fall on this weekend; ask user whether they are on call",
                        }
                    ]
                }
            }
        )
        pipe = LLMATMSV5Pipeline(
            config=LLMATMSV5Config(tristate=V5TriStateConfig(enable_tristate_audit=True)),
            llm=llm,
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.weekend_camping", value="off_grid", summary="Camps off-grid on weekends", timestamp="2025-01-10", is_hard_constraint=True, priority=4
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.oncall_rotation", value="biweekly_pager", summary="Joined biweekly engineering on-call rotation", timestamp="2025-02-10", is_hard_constraint=True, priority=5
        )
        pipe.atms_engine.register_potential_conflict(
            old_var_id="user.weekend_camping",
            new_var_id="user.oncall_rotation",
            conflict_type="causal_infeasibility",
            rationale="Biweekly on-call may block off-grid camping",
            created_at="2025-02-10",
        )

        pkt = pipe.prepare_readout(query_text="Should I head out for off-grid camping this Saturday?", query_time="2025-02-15")
        self.assertTrue(any("[POTENTIAL_CONFLICT | CHECK BEFORE USING" in line for line in pkt.channel2_ledger_lines))
        self.assertEqual(pipe.readout.last_verification_trace["kept_potential_count"], 1)

    # 10. Zero extra verifier calls when untriggered
    def test_10_readtime_verifier_zero_extra_calls_when_untriggered(self) -> None:
        llm = ScriptedTagMockLLM()
        pipe = LLMATMSV5Pipeline(
            config=LLMATMSV5Config(tristate=V5TriStateConfig(enable_tristate_audit=True)),
            llm=llm,
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.fav_book", value="dune", summary="Favorite sci-fi book is Dune", timestamp="2025-01-10", is_hard_constraint=False, priority=2
        )
        pipe.prepare_readout(query_text="What is my favorite sci-fi book?", query_time="2025-02-01")
        verify_calls = [c for c in llm.calls if c["tag"] == "layer4_readtime_conflict_verify"]
        self.assertEqual(len(verify_calls), 0)
        self.assertFalse(pipe.readout.last_verification_trace["triggered"])

    # 11. Cross-date active tension fallback (Trigger B) rescues missed write-time conflict
    def test_11_cross_date_tension_fallback_rescues_missed_write_conflict(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": "user.commute_car",
                            "new_var_id": "user.license_suspended",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "causal_infeasibility",
                            "reason": "Suspended license renders solo driving commute infeasible",
                        }
                    ]
                }
            }
        )
        pipe = LLMATMSV5Pipeline(
            config=LLMATMSV5Config(tristate=V5TriStateConfig(enable_tristate_audit=True)),
            llm=llm,
        )
        # Note: NO write-time PotentialConflictEdge registered! (Simulates v4.1 missed write-time audit)
        pipe.atms_engine.assert_world_state(
            var_id="user.commute_car", value="drives_sedan", summary="Drives sedan daily to work", timestamp="2025-01-05", is_hard_constraint=True, priority=4
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.license_suspended", value="medical_bar_90d", summary="Doctor barred driving for 90 days", timestamp="2025-02-20", is_hard_constraint=True, priority=5
        )
        pkt = pipe.prepare_readout(query_text="Plan my commute tomorrow morning.", query_time="2025-03-01")
        self.assertTrue(pipe.readout.last_verification_trace["triggered"])
        self.assertTrue(any("[SUPERSEDED (verified)" in line for line in pkt.channel2_ledger_lines))

    # 12. Strict 1,800-token equal budget enforced
    def test_12_v5_strict_equal_budget_1800_tokens_enforced(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "channel2_constraint_router": lambda _p: {"selected_var_ids": [f"user.v_{i}" for i in range(8)]},
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": f"user.v_{i}",
                            "new_var_id": f"user.v_{i+1}",
                            "verdict": "POTENTIAL_CONFLICT",
                            "conflict_type": "causal_infeasibility",
                            "reason": "Very long rationale " * 20,
                        }
                        for i in range(0, 6, 2)
                    ]
                },
            }
        )
        cfg = LLMATMSV5Config(budget=BudgetConfig(total_readout_token_budget=1800, max_ledger_token_budget=550))
        pipe = LLMATMSV5Pipeline(config=cfg, llm=llm)
        for i in range(16):
            pipe.evidence_store.append_session(
                session=[{"role": "user", "content": f"Detailed personal log {i}: " + ("context detail " * 50)}],
                session_id=f"s_{i:03d}",
                session_index=i,
                timestamp=f"2025-01-{i+1:02d}",
            )
            pipe.atms_engine.assert_world_state(
                var_id=f"user.v_{i}",
                value=f"val_{i}",
                summary=f"Constraint summary {i}: " + ("important constraint details " * 8),
                timestamp=f"2025-01-{i+1:02d}",
                is_hard_constraint=True,
                priority=4,
            )
            pipe.atms_engine.add_derived_memory(
                content=f"Derived routine {i}: " + ("habit detail " * 15),
                timestamp=f"2025-01-{i+1:02d}",
            )
        pkt = pipe.prepare_readout(query_text="Detailed personal log constraint routine plan", query_time="2025-02-01")
        self.assertLessEqual(pkt.estimated_tokens_total, 1800)
        self.assertLessEqual(pkt.estimated_tokens_channel2, 550)

    # 13. v5 cache roundtrip AND backward-compatible replay of frozen v4.1 cache
    def test_13_v5_extraction_cache_roundtrip_and_v41_cache_compatibility(self) -> None:
        # Build a v4.1 cache first using frozen LLMATMSPipeline
        v4_llm = ScriptedTagMockLLM(
            handlers={
                "layer2_extract": lambda p: {
                    "world_state_updates": [
                        {
                            "canonical_name": "user.diet_mode" if "2025-01" in p else "user.medical_note",
                            "domain": "diet" if "2025-01" in p else "health",
                            "value": "omnivore" if "2025-01" in p else "no_solid_food",
                            "summary": "Eats regular meals" if "2025-01" in p else "Liquid diet after jaw procedure",
                            "certainty": "confirmed",
                            "is_hard_constraint": True,
                            "priority": 4,
                        }
                    ],
                    "derived_memories": [],
                    "retracted_env_ids": [],
                },
                "layer2_conflict_audit": lambda _p: {"variable_transitions": []},
            }
        )
        sessions = {
            0: [{"role": "user", "content": "I eat regular solid meals."}],
            1: [{"role": "user", "content": "Just had jaw surgery, liquid diet only."}],
        }
        v4_pipe = LLMATMSPipeline(llm=v4_llm, embedder=OfflineHashedEmbeddingBackend())
        v4_pipe.process_session(session=sessions[0], session_index=0, session_time="2025-01-10")
        v4_pipe.process_session(session=sessions[1], session_index=1, session_time="2025-02-15")
        v4_cache = v4_pipe.export_extraction_cache()

        # Replay frozen v4.1 cache inside v5 with ZERO Layer 2 LLM calls!
        v5_llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": "user.diet_mode",
                            "new_var_id": "user.medical_note",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "causal_infeasibility",
                            "reason": "Liquid diet post jaw procedure supersedes regular solid meals",
                        }
                    ]
                }
            }
        )
        v5_pipe = LLMATMSV5Pipeline(config=LLMATMSV5Config(), llm=v5_llm, embedder=OfflineHashedEmbeddingBackend())
        v5_pipe.replay_from_extraction_cache(sessions_by_index=sessions, cache_snapshot=v4_cache)
        layer2_calls = [c for c in v5_llm.calls if c["tag"].startswith("layer2")]
        self.assertEqual(len(layer2_calls), 0)
        pkt = v5_pipe.prepare_readout(query_text="What should I eat tonight?", query_time="2025-02-20")
        self.assertTrue(any("[SUPERSEDED (verified)" in line for line in pkt.channel2_ledger_lines))

        # Roundtrip v5 cache as well
        v5_cache = v5_pipe.export_extraction_cache()
        self.assertEqual(v5_cache["schema_version"], "v5_tristate_cache_1.0")
        v5_pipe2 = LLMATMSV5Pipeline(config=LLMATMSV5Config(), llm=ScriptedTagMockLLM(), embedder=OfflineHashedEmbeddingBackend())
        v5_pipe2.replay_from_extraction_cache(sessions_by_index=sessions, cache_snapshot=v5_cache)
        self.assertEqual(v5_pipe2.atms_engine.summary_stats()["world_state_variables"], 2)

    # 14. Malformed verifier JSON gracefully degrades without crashing
    def test_14_v5_malformed_verifier_json_graceful_fallback(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": "not_a_list",
                    "_raw_parse_error": "{broken json",
                }
            }
        )
        pipe = LLMATMSV5Pipeline(
            config=LLMATMSV5Config(tristate=V5TriStateConfig(enable_tristate_audit=True)),
            llm=llm,
        )
        pipe.atms_engine.assert_world_state(var_id="user.a", value="1", summary="Older state A", timestamp="2025-01-01", is_hard_constraint=True, priority=4)
        pipe.atms_engine.assert_world_state(var_id="user.b", value="2", summary="Newer state B", timestamp="2025-02-01", is_hard_constraint=True, priority=4)
        pipe.atms_engine.register_potential_conflict(
            old_var_id="user.a", new_var_id="user.b", conflict_type="causal_infeasibility", rationale="Soft edge", created_at="2025-02-01"
        )
        pkt = pipe.prepare_readout(query_text="Help me decide between A and B", query_time="2025-02-10")
        # Falls back cleanly to surfacing the write-time POTENTIAL_CONFLICT warning without raising
        self.assertTrue(any("[POTENTIAL_CONFLICT" in line for line in pkt.channel2_ledger_lines))

    # 15. Disabling v5 switches strictly degrades behavior back to frozen v4.1
    def test_15_v5_ablation_switches_disable_tristate_and_verifier(self) -> None:
        llm = ScriptedTagMockLLM()
        cfg = LLMATMSV5Config(
            tristate=V5TriStateConfig(
                enable_tristate_audit=False,
                enable_readtime_verifier=False,
                enable_cross_date_tension_trigger=False,
            )
        )
        pipe = LLMATMSV5Pipeline(config=cfg, llm=llm)
        pipe.atms_engine.assert_world_state(var_id="user.x", value="1", summary="State X", timestamp="2025-01-01", is_hard_constraint=True, priority=4)
        a_y, _ = pipe.atms_engine.assert_world_state(var_id="user.y", value="2", summary="State Y", timestamp="2025-02-01", is_hard_constraint=True, priority=4)
        pipe.extractor.audit_implicit_conflicts(
            newly_added_assertion_ids=[a_y.assertion_id],
            prior_variable_ids=["user.x"],
            engine=pipe.atms_engine,
            session_time="2025-02-01",
        )
        pipe.prepare_readout(query_text="Plan around X and Y", query_time="2025-02-10")
        tags = [c["tag"] for c in llm.calls]
        # Must call frozen v4.1 conflict audit tag, never v5 audit or v5 readtime verifier
        self.assertIn("layer2_conflict_audit", tags)
        self.assertNotIn("layer2_v5_tristate_audit", tags)
        self.assertNotIn("layer4_readtime_conflict_verify", tags)

    # 16. LongMemEval sample runner + backward-compatible cache replay
    def test_16_v5_longmemeval_sample_and_cache_replay(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer2_extract": lambda _p: {
                    "world_state_updates": [
                        {
                            "var_id": "user.commute_mode",
                            "value": "train",
                            "summary": "Commutes by train daily",
                            "domain": "transport",
                            "certainty": "confirmed",
                            "is_hard_constraint": True,
                            "priority": 4,
                        }
                    ],
                    "derived_memories": [],
                    "retracted_env_ids": [],
                },
                "answer_single-session-user": lambda _p: "You commute by train.",
            }
        )
        pipe = LLMATMSV5Pipeline(config=LLMATMSV5Config(), llm=llm, embedder=OfflineHashedEmbeddingBackend())
        item = {
            "question_id": "q_test_001",
            "question_type": "single-session-user",
            "question": "How do I commute?",
            "question_date": "2025/05/01 (Thu) 10:00",
            "haystack_sessions": [[{"role": "user", "content": "I commute by train every day."}]],
            "haystack_dates": ["2025/04/01 (Tue) 09:00"],
        }
        out = pipe.run_longmemeval_sample(item)
        self.assertEqual(out["question_id"], "q_test_001")
        self.assertIn("train", out["hypothesis"].lower())
        cache = pipe.export_extraction_cache()
        llm2 = ScriptedTagMockLLM(handlers={"answer_single-session-user": lambda _p: "By train (replayed)."})
        pipe2 = LLMATMSV5Pipeline(config=LLMATMSV5Config(), llm=llm2, embedder=OfflineHashedEmbeddingBackend())
        out2 = pipe2.run_longmemeval_sample(item, extraction_cache=cache)
        self.assertTrue(out2["llm_atms_trace"]["replayed_from_cache"])
        self.assertEqual([c["tag"] for c in llm2.calls], ["answer_single-session-user"])

    # 17. Trigger B prioritizes router-ranked variables over earliest distractor
    def test_17_trigger_b_prioritizes_router_rank_over_earliest_date(self) -> None:
        cfg = LLMATMSV5Config(tristate=V5TriStateConfig(max_readtime_verify_pairs=2))
        pipe = LLMATMSV5Pipeline(config=cfg)
        eng = pipe.atms_engine
        # Add 4 older distractors (2024) + 2 top-relevant variables (2025-02 and 2025-04)
        for i in range(4):
            eng.assert_world_state(var_id=f"user.dist_{i}", value="x", summary=f"Dist {i}", timestamp=f"2024-0{i+1}-01")
        eng.assert_world_state(var_id="user.rel_old", value="a", summary="Relevant old", timestamp="2025-02-01")
        eng.assert_world_state(var_id="user.rel_new", value="b", summary="Relevant new", timestamp="2025-04-01")
        # Router returns relevant vars first
        routed = ["user.rel_new", "user.rel_old", "user.dist_0", "user.dist_1", "user.dist_2", "user.dist_3"]
        pairs = pipe.readout._collect_candidate_pairs(var_ids=routed, engine=eng, current_time="2025-05-01")
        self.assertEqual(len(pairs), 2)
        self.assertEqual((pairs[0][0], pairs[0][1]), ("user.rel_old", "user.rel_new"))

    # 18. Incident write-time soft edge still renders SUPERSEDED even if only new_var_id was routed
    def test_18_incident_edge_renders_even_if_old_var_not_routed(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_constraint_router": lambda _p: {"selected_var_ids": ["user.new_injury"]},
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": "user.old_hobby",
                            "new_var_id": "user.new_injury",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "causal_infeasibility",
                            "reason": "Injury blocks old hobby",
                        }
                    ]
                },
            }
        )
        cfg = LLMATMSV5Config(budget=BudgetConfig(max_ledger_entries=2))
        pipe = LLMATMSV5Pipeline(config=cfg, llm=llm, embedder=OfflineHashedEmbeddingBackend())
        eng = pipe.atms_engine
        eng.assert_world_state(var_id="user.old_hobby", value="active", summary="Old high-impact hobby", timestamp="2025-01-01", is_hard_constraint=True, priority=4)
        eng.assert_world_state(var_id="user.new_injury", value="active", summary="Severe knee injury", timestamp="2025-03-01", is_hard_constraint=True, priority=5)
        eng.assert_world_state(var_id="user.other_fact", value="active", summary="Other fact", timestamp="2025-02-01", is_hard_constraint=True, priority=2)
        eng.register_potential_conflict(
            old_var_id="user.old_hobby",
            new_var_id="user.new_injury",
            conflict_type="causal_infeasibility",
            rationale="Knee injury conflicts with high-impact hobby",
            created_at="2025-03-01",
        )
        pkt = pipe.prepare_readout(query_text="Can I do weekend sports?", query_time="2025-04-01")
        self.assertTrue(any("[SUPERSEDED (verified)" in line and "Old high-impact hobby" in line for line in pkt.channel2_ledger_lines))

    # 19. Unified v5.1 auditor catches derived-memory (M:) updates and QUERY_PREMISE invalidations
    def test_19_v51_unified_auditor_catches_dm_and_query_premise(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            "old_var_id": "M:M_00001",
                            "new_var_id": "V:user.new_commitment",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "causal_infeasibility",
                            "outdated_summary": "Older exclusive evening study plan",
                            "current_summary": "Started intensive evening shift commitment",
                            "reason": "Full-time evening shift makes exclusive evening self-study infeasible",
                        },
                        {
                            "old_var_id": "QUERY_PREMISE",
                            "new_var_id": "V:user.new_commitment",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "direct_replacement",
                            "outdated_summary": "Assumed free evenings",
                            "current_summary": "Started intensive evening shift commitment",
                            "reason": "Query assumes free evenings which are now taken",
                        },
                    ]
                }
            }
        )
        pipe = LLMATMSV5Pipeline(config=LLMATMSV5Config(), llm=llm, embedder=OfflineHashedEmbeddingBackend())
        pipe.atms_engine.add_derived_memory(
            content="Dedicates every evening exclusively to self-study textbooks",
            support_clauses=[],
            timestamp="2025-01-01",
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.new_commitment",
            value="evening_shift",
            summary="Started intensive evening shift commitment",
            timestamp="2025-06-01",
            is_hard_constraint=True,
            priority=5,
        )
        pkt = pipe.prepare_readout(query_text="Since I still have free evenings, schedule my textbooks.", query_time="2025-07-01")
        self.assertTrue(any("[SUPERSEDED (verified)" in l for l in pkt.channel2_ledger_lines))
        self.assertEqual(len(pkt.channel1_active_memories), 0)
        self.assertEqual(len(pkt.channel1_blocked_memories), 1)
        self.assertIn("verified read-time conflict", pkt.channel1_blocked_memories[0]["line"])

    # 20. Strict forward temporal arrow guard rejects backwards supersession and boilerplate reasons
    def test_20_v51_rejects_backwards_supersession_and_boilerplate(self) -> None:
        llm = ScriptedTagMockLLM(
            handlers={
                "layer4_readtime_conflict_verify": lambda _p: {
                    "decisions": [
                        {
                            # Backwards: newer (2025-06) marked superseded by older (2025-01) -> MUST BE REJECTED
                            "old_var_id": "V:user.newer_state",
                            "new_var_id": "V:user.older_state",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "direct_replacement",
                            "reason": "Bogus backwards claim",
                        },
                        {
                            # Boilerplate negation reason -> MUST BE REJECTED
                            "old_var_id": "V:user.older_state",
                            "new_var_id": "V:user.newer_state",
                            "verdict": "SUPERSEDED",
                            "conflict_type": "direct_replacement",
                            "reason": "This does not imply a change; prior state remains active.",
                        },
                    ]
                }
            }
        )
        pipe = LLMATMSV5Pipeline(config=LLMATMSV5Config(), llm=llm, embedder=OfflineHashedEmbeddingBackend())
        pipe.atms_engine.assert_world_state(var_id="user.older_state", value="a", summary="Older state A", timestamp="2025-01-01", is_hard_constraint=True, priority=4)
        pipe.atms_engine.assert_world_state(var_id="user.newer_state", value="b", summary="Newer state B", timestamp="2025-06-01", is_hard_constraint=True, priority=5)
        pkt = pipe.prepare_readout(query_text="Plan around A and B", query_time="2025-07-01")
        self.assertFalse(any("[SUPERSEDED (verified)" in l for l in pkt.channel2_ledger_lines))
        self.assertEqual(pipe.readout.last_verification_trace["verified_superseded_count"], 0)

    # 21. Private same-domain newer lookahead rescues unrouted update without polluting Ch2 when ACTIVE
    def test_21_v52_private_lookahead_zero_ch2_pollution_when_active(self) -> None:
        seen_prompts: List[str] = []

        def _auditor(prompt: str) -> Dict[str, Any]:
            seen_prompts.append(prompt)
            return {"temporal_check": "Compatible parallel routines.", "decisions": []}

        llm = ScriptedTagMockLLM(
            handlers={
                "channel2_constraint_router": lambda _p: {"selected_var_ids": ["user.health_old"]},
                "layer4_readtime_conflict_verify": _auditor,
            }
        )
        cfg = LLMATMSV5Config(budget=BudgetConfig(max_ledger_entries=2))
        pipe = LLMATMSV5Pipeline(config=cfg, llm=llm, embedder=OfflineHashedEmbeddingBackend())
        eng = pipe.atms_engine
        eng.assert_world_state(var_id="user.health_old", value="a", summary="Old health note", timestamp="2025-01-01", constraint_domain="health_pain", is_hard_constraint=True, priority=4)
        eng.assert_world_state(var_id="user.health_new", value="b", summary="Newer health capability", timestamp="2025-06-01", constraint_domain="health_fitness", is_hard_constraint=True, priority=4)
        for i in range(12):
            eng.assert_world_state(var_id=f"user.bg_{i}", value="x", summary=f"Background {i}", timestamp=f"2024-{(i%9)+1:02d}-01", constraint_domain="misc", is_hard_constraint=False, priority=1)
        pkt = pipe.prepare_readout(query_text="Still have that old health note?", query_time="2025-07-01")
        # Private lookahead showed user.health_new to the auditor...
        self.assertTrue(seen_prompts and "user.health_new" in seen_prompts[0])
        # ...yet Channel 2 stayed 100% clean (did NOT pollute Ch2 with user.health_new when ACTIVE)
        self.assertEqual(len(pkt.channel2_ledger_lines), 1)
        self.assertIn("Old health note", pkt.channel2_ledger_lines[0])


if __name__ == "__main__":
    unittest.main()
