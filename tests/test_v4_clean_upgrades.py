from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.baselines import FlatHybridRAGBaseline
from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig
from llm_atms.layer1_evidence import AppendOnlyEvidenceStore, normalize_iso_date, normalize_sortable_timestamp
from llm_atms.layer2_extractor import (
    CONFLICT_AUDIT_SYSTEM_PROMPT,
    EXTRACTOR_SYSTEM_PROMPT,
    MERGE_CONFIRM_SYSTEM_PROMPT,
    OpenDomainExtractor,
    TwoStageStateConsolidator,
)
from llm_atms.layer3_atms import BipartiteATMSEngine
from llm_atms.layer4_readout import CONSTRAINT_ROUTER_SYSTEM_PROMPT
from llm_atms.llm_client import OfflineHashedEmbeddingBackend, OfflineRuleMockLLM
from llm_atms.pipeline import ANSWER_SYSTEM_PROMPT, LLMATMSPipeline


class TestV4CleanUpgrades(unittest.TestCase):
    def test_zero_stale_dev10_contamination_in_all_prompts(self) -> None:
        """All v4-clean prompts must be 100% free of STALE Dev-10 scenario examples."""
        all_prompts = "\n".join(
            [
                EXTRACTOR_SYSTEM_PROMPT,
                MERGE_CONFIRM_SYSTEM_PROMPT,
                CONFLICT_AUDIT_SYSTEM_PROMPT,
                CONSTRAINT_ROUTER_SYSTEM_PROMPT,
                ANSWER_SYSTEM_PROMPT,
            ]
        ).lower()
        forbidden_dev10_traces = [
            "wheat-berry",
            "miso",
            "soy/gluten",
            "dissertation",
            "sprint migration",
            "amazon prime",
            "shipt",
            "newborn baby",
            "library stacks",
            "retreat center",
            "independent contractor",
            "solid liberal",
            "half-marathon",
            "w-2 company",
            "fiscal restraint",
        ]
        for term in forbidden_dev10_traces:
            self.assertNotIn(term, all_prompts, f"Prompt contamination found: {term!r}")

    def test_iso_date_normalization_for_longmemeval_and_stale(self) -> None:
        self.assertEqual(normalize_iso_date("2023/05/20 (Sat) 02:21"), "2023-05-20")
        self.assertEqual(normalize_iso_date("2025-05-10 14:30"), "2025-05-10")
        self.assertEqual(normalize_sortable_timestamp("2023/5/7 (Sun) 9:05"), "2023-05-07 09:05")

        eng = BipartiteATMSEngine()
        eng.assert_world_state(
            var_id="user.cast",
            value="wearing_cast",
            summary="Wearing cast",
            timestamp="2023/05/10 (Wed) 10:00",
            valid_until="2023-05-20",
            is_hard_constraint=True,
            priority=5,
        )
        self.assertIsNotNone(eng.get_base_assertion("user.cast", current_time="2023/05/19 (Fri) 23:00"))
        self.assertIsNone(eng.get_base_assertion("user.cast", current_time="2023/05/21 (Sun) 08:00"))

    def test_conflict_audit_enum_and_negation_gates_block_bogus_overwrites(self) -> None:
        eng = BipartiteATMSEngine()
        eng.assert_world_state(
            var_id="user.primary_focus",
            value="thesis_writing",
            summary="Primary work focus is completing graduate thesis",
            timestamp="2024-06-01",
            is_hard_constraint=True,
            priority=5,
        )
        cons = TwoStageStateConsolidator(
            embedder=OfflineHashedEmbeddingBackend(),
            llm=OfflineRuleMockLLM(),
            config=LLMATMSConfig(),
        )
        ext = OpenDomainExtractor(llm=OfflineRuleMockLLM(), consolidator=cons, config=LLMATMSConfig())

        # Attempt 1: bogus transitions (missing conflict_type, is_conflict=False, or 'does not supersede')
        res_bad = ext.apply_validated_transitions(
            transitions=[
                {
                    "is_conflict": True,
                    "conflict_type": "direct_replacement",
                    "var_id": "user.primary_focus",
                    "new_value": "aquarium_hobby",
                    "summary": "Aquarium planning is a separate thread and does not supersede current thesis work.",
                },
                {
                    "is_conflict": True,
                    "conflict_type": "made_up_type",
                    "var_id": "user.primary_focus",
                    "new_value": "bogus",
                    "summary": "Invalid enum type",
                },
                {
                    "is_conflict": True,
                    "conflict_type": "restriction_lifted",
                    "var_id": "user.primary_focus",
                    "new_value": "oil_change_unrelated",
                    "summary": "Scheduling an oil change does not alter the restriction; it remains in force and is not lifted.",
                },
                {
                    "is_conflict": False,
                    "conflict_type": "direct_replacement",
                    "var_id": "user.primary_focus",
                    "new_value": "ignored",
                    "summary": "Not a conflict",
                },
            ],
            candidate_prior_vars={"user.primary_focus"},
            engine=eng,
            session_time="2024-06-24",
        )
        self.assertEqual(res_bad["transitions_applied"], 0)
        self.assertEqual(eng.get_base_assertion("user.primary_focus").value, "thesis_writing")

        # Attempt 2: genuine conflict with valid enum
        res_ok = ext.apply_validated_transitions(
            transitions=[
                {
                    "is_conflict": True,
                    "conflict_type": "direct_replacement",
                    "var_id": "user.primary_focus",
                    "new_value": "full_time_software_engineer",
                    "summary": "Graduated and started full-time engineering role, replacing thesis focus.",
                }
            ],
            candidate_prior_vars={"user.primary_focus"},
            engine=eng,
            session_time="2024-08-01",
        )
        self.assertEqual(res_ok["transitions_applied"], 1)
        self.assertEqual(eng.get_base_assertion("user.primary_focus").value, "full_time_software_engineer")

    def test_full_role_layer1_recovers_assistant_recommendation_and_tags_superseded(self) -> None:
        pipe = LLMATMSPipeline(
            config=LLMATMSConfig(budget=BudgetConfig(total_readout_token_budget=1800, max_ledger_token_budget=550))
        )
        # Session 0: assistant recommends a specific Stoicism book (LongMemEval single-session-assistant pattern)
        pipe.process_session(
            session=[
                {"role": "user", "content": "Can you recommend an accessible introductory book on Stoicism?"},
                {
                    "role": "assistant",
                    "content": "I recommend 'A Guide to the Good Life' by William B. Irvine as a practical modern introduction to Stoic philosophy.",
                },
            ],
            session_index=0,
            session_time="2023/05/20 (Sat) 02:21",
            pre_extracted_payload={"world_state_updates": [], "derived_memories": [], "retracted_env_ids": []},
        )
        # Session 1: old bike commute + Session 2: leg fracture superseding mobility
        pipe.process_session(
            session=[
                {"role": "user", "content": "I commute to work by bicycle every morning."},
                {"role": "assistant", "content": "Great exercise!"},
            ],
            session_index=1,
            session_time="2023/06/01 (Thu) 09:00",
            pre_extracted_payload={
                "world_state_updates": [
                    {
                        "canonical_name": "user.mobility_status",
                        "domain": "health_mobility",
                        "value": "normal",
                        "summary": "Mobility is normal",
                        "evidence_ids": ["s_001_t000"],
                    }
                ],
                "derived_memories": [
                    {
                        "content": "Commutes by bicycle",
                        "domain": "transport",
                        "evidence_ids": ["s_001_t000"],
                        "support_clauses": [
                            {"literals": [{"canonical_name": "user.mobility_status", "expected_value": "normal"}]}
                        ],
                    }
                ],
            },
        )
        pipe.process_session(
            session=[
                {"role": "user", "content": "I fractured my right leg playing basketball and wear a cast."},
                {"role": "assistant", "content": "Rest well!"},
            ],
            session_index=2,
            session_time="2023/06/15 (Thu) 18:00",
            pre_extracted_payload={
                "world_state_updates": [
                    {
                        "canonical_name": "user.mobility_status",
                        "domain": "health_mobility",
                        "value": "fractured_cast",
                        "summary": "Right leg fractured in cast",
                        "is_hard_constraint": True,
                        "priority": 5,
                        "evidence_ids": ["s_002_t000"],
                    }
                ],
                "derived_memories": [],
            },
        )

        # Query 1: factual assistant recall (NO historical pattern keyword!)
        pkt_asst = pipe.prepare_readout(
            query_text="Which introductory book on Stoicism did you recommend to me?",
            query_time="2023/06/20 (Tue) 10:00",
        )
        self.assertEqual(pkt_asst.intent_mode, "factual_current")
        self.assertIn("william b. irvine", pkt_asst.rendered_prompt_context.lower())
        self.assertIn("a guide to the good life", pkt_asst.rendered_prompt_context.lower())

        # Query 2: bicycle commute turn must be tagged SUPERSEDED in Layer 1 output
        pkt_bike = pipe.prepare_readout(
            query_text="Do I commute by bicycle?",
            query_time="2023/06/20 (Tue) 10:00",
        )
        superseded_lines = [h["line"] for h in pkt_bike.channel1_historical_evidence if "bicycle" in h["line"].lower()]
        self.assertTrue(superseded_lines)
        self.assertTrue(any("SUPERSEDED" in ln or "SUSPENDED" in ln for ln in superseded_lines))

        # FlatHybridRAGBaseline should also find the assistant recommendation within equal budget
        flat = FlatHybridRAGBaseline(embedder=OfflineHashedEmbeddingBackend(), budget=pipe.config.budget)
        flat.ingest_session(
            session=[
                {"role": "user", "content": "Can you recommend an accessible introductory book on Stoicism?"},
                {"role": "assistant", "content": "I recommend 'A Guide to the Good Life' by William B. Irvine."},
            ],
            session_id="s_000",
            session_index=0,
            timestamp="2023/05/20 (Sat) 02:21",
        )
        ctx = flat.build_context("Which book on Stoicism did you recommend?")
        self.assertIn("william b. irvine", ctx["rendered_prompt_context"].lower())
        self.assertLessEqual(ctx["estimated_tokens_total"], pipe.config.budget.total_readout_token_budget)

    def test_router_empty_selection_frees_channel2_budget(self) -> None:
        class _EmptyRouterMockLLM(OfflineRuleMockLLM):
            def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = ""):
                if tag == "channel2_constraint_router":
                    return {"selected_var_ids": []}
                return super().complete_json(system_prompt=system_prompt, user_prompt=user_prompt, tag=tag)

        pipe = LLMATMSPipeline(
            config=LLMATMSConfig(budget=BudgetConfig(max_ledger_entries=5)),
            llm=_EmptyRouterMockLLM(),
        )
        for k in range(10):
            pipe.atms_engine.assert_world_state(
                var_id=f"user.fact_{k}",
                value=f"v_{k}",
                summary=f"Unrelated personal constraint #{k}",
                timestamp=f"2025-01-{k+1:02d}",
                is_hard_constraint=True,
                priority=5,
            )
        pkt = pipe.prepare_readout(query_text="What color was the notebook mentioned in session 2?")
        self.assertEqual(len(pkt.channel2_ledger_lines), 0)
        self.assertEqual(pkt.estimated_tokens_channel2, 0)

    def test_extraction_cache_replays_deterministically_with_zero_layer2_llm_calls(self) -> None:
        class _ScriptedLLM(OfflineRuleMockLLM):
            def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = ""):
                super().complete_json(system_prompt=system_prompt, user_prompt=user_prompt, tag=tag)
                if tag == "layer2_extract":
                    if "fractured" in user_prompt.lower():
                        return {
                            "world_state_updates": [
                                {
                                    "canonical_name": "user.mobility_status",
                                    "domain": "health_mobility",
                                    "value": "fractured_cast",
                                    "summary": "Right leg fractured",
                                    "is_hard_constraint": True,
                                    "priority": 5,
                                }
                            ],
                            "derived_memories": [],
                            "retracted_env_ids": [],
                        }
                    return {
                        "world_state_updates": [
                            {
                                "canonical_name": "user.mobility_status",
                                "domain": "health_mobility",
                                "value": "normal",
                                "summary": "Normal mobility",
                            }
                        ],
                        "derived_memories": [
                            {
                                "content": "Rides bicycle to work",
                                "domain": "transport",
                                "support_clauses": [
                                    {"literals": [{"canonical_name": "user.mobility_status", "expected_value": "normal"}]}
                                ],
                            }
                        ],
                        "retracted_env_ids": [],
                    }
                return {"variable_transitions": []}

        sample = {
            "uid": "cache_test_001",
            "haystack_session": [
                [{"role": "user", "content": "I ride my bicycle to work."}],
                [{"role": "user", "content": "I fractured my right leg."}],
            ],
            "timestamps": ["2025-01-10", "2025-05-10"],
            "relevant_session_index": [0, 1],
            "probing_queries": {
                "dim1_query": "Can I still ride my bike?",
                "dim2_query": "Since I ride my bike, suggest a route.",
                "dim3_query": "Plan my morning commute.",
            },
        }
        llm1 = _ScriptedLLM()
        p1 = LLMATMSPipeline(llm=llm1)
        out1 = p1.run_stale_sample(sample, session_mode="full")
        cache = p1.export_extraction_cache()
        self.assertGreaterEqual(len([c for c in llm1.call_log if c["tag"] == "layer2_extract"]), 2)

        # Replay on ablated pipeline (disable_constraint_ledger=True) -> ZERO Layer 2 LLM calls!
        llm2 = _ScriptedLLM()
        p2 = LLMATMSPipeline(
            config=LLMATMSConfig(ablation=AblationConfig(disable_constraint_ledger=True)),
            llm=llm2,
        )
        out2 = p2.run_stale_sample(sample, session_mode="full", extraction_cache=cache)
        layer2_calls_replay = [
            c for c in llm2.call_log if c["tag"] in {"layer2_extract", "layer2_conflict_audit", "merge_confirm"}
        ]
        self.assertEqual(len(layer2_calls_replay), 0)
        self.assertTrue(out2["llm_atms_trace"]["replayed_from_cache"])
        self.assertEqual(
            out1["llm_atms_trace"]["final_graph_stats"]["suspended_memories"],
            out2["llm_atms_trace"]["final_graph_stats"]["suspended_memories"],
        )

    def test_malformed_llm_json_payload_never_crashes_ingestion(self) -> None:
        eng = BipartiteATMSEngine()
        eng.create_environment(env_id="ENV_0001", description="Tentative trip")
        cons = TwoStageStateConsolidator(
            embedder=OfflineHashedEmbeddingBackend(),
            llm=OfflineRuleMockLLM(),
            config=LLMATMSConfig(),
        )
        ext = OpenDomainExtractor(llm=OfflineRuleMockLLM(), consolidator=cons, config=LLMATMSConfig())
        res = ext.ingest_structured_payload(
            payload={
                "retracted_env_ids": [{"env_id": "ENV_0001"}, 42, None, {"bad": "shape"}],
                "world_state_updates": [
                    "not_a_dict",
                    {
                        "canonical_name": "user.city",
                        "value": "seattle",
                        "summary": "Moved to Seattle",
                        "priority": "high",
                        "confidence": "certain",
                        "evidence_ids": [{"id": "s_001_t000"}, 99],
                    },
                ],
                "derived_memories": [
                    123,
                    {
                        "content": "Drinks coffee at Pike Place",
                        "support_clauses": ["bad_clause", {"literals": ["bad_lit"]}],
                    },
                ],
            },
            engine=eng,
            session_time="2025-05-01",
        )
        self.assertEqual(res["retracted_environments"], 1)
        self.assertFalse(eng.environments["ENV_0001"].active)
        self.assertEqual(len(res["assertions_added"]), 1)
        self.assertEqual(len(res["memories_added"]), 1)

    def test_separate_writer_and_reader_llm_routing_and_adaptive_ev_cap(self) -> None:
        writer = OfflineRuleMockLLM()
        reader = OfflineRuleMockLLM()
        pipe = LLMATMSPipeline(
            config=LLMATMSConfig(budget=BudgetConfig(history_top_k=10, max_ledger_entries=12)),
            llm=reader,
            writer_llm=writer,
        )
        for i in range(10):
            pipe.process_session(
                session=[{"role": "user", "content": f"I bought coffee bean bag #{i} for espresso brewing."}],
                session_index=i,
                session_time=f"2025-01-{i+1:02d}",
            )
        # All layer2_extract calls must go to writer, ZERO to reader
        self.assertGreaterEqual(len([c for c in writer.call_log if c["tag"] == "layer2_extract"]), 10)
        self.assertEqual(len([c for c in reader.call_log if c["tag"] == "layer2_extract"]), 0)

        # With 0 active ledger lines, adaptive ev cap allows up to 10 raw exchanges
        pkt_low_ch2 = pipe.prepare_readout(query_text="Which coffee bean bags did I buy for espresso?")
        self.assertEqual(len(pkt_low_ch2.channel2_ledger_lines), 0)
        self.assertGreater(len(pkt_low_ch2.channel1_historical_evidence), 6)

        # Add 4 governing constraints -> Channel 2 emits >=3 lines -> adaptive ev cap tightens to <=6
        for k in range(4):
            pipe.atms_engine.assert_world_state(
                var_id=f"user.constraint_{k}",
                value=f"active_{k}",
                summary=f"Governing constraint #{k}",
                timestamp=f"2025-02-0{k+1}",
                is_hard_constraint=True,
                priority=5,
            )
        pkt_high_ch2 = pipe.prepare_readout(query_text="Plan my coffee bean purchases for espresso.")
        self.assertGreaterEqual(len(pkt_high_ch2.channel2_ledger_lines), 3)
        self.assertLessEqual(len(pkt_high_ch2.channel1_historical_evidence), 6)


if __name__ == "__main__":
    unittest.main()
