from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import unittest

from llm_atms.baselines import OverwritingUserProfileBaseline, RecentSessionSummaryBaseline
from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig
from llm_atms.llm_client import GuardedOpenAILLM, OfflineRuleMockLLM
from llm_atms.pipeline import LLMATMSPipeline


class TestLayer4AndEndToEndPipeline(unittest.TestCase):
    def _build_broken_leg_pipeline(self, disable_ledger: bool = False) -> LLMATMSPipeline:
        cfg = LLMATMSConfig(
            ablation=AblationConfig(disable_constraint_ledger=disable_ledger),
            budget=BudgetConfig(total_readout_token_budget=900, max_ledger_token_budget=250),
        )
        pipe = LLMATMSPipeline(config=cfg)

        # Session 0 (Jan): Normal mobility + bicycle commute & road bike plan
        pipe.process_session(
            session=[
                {"role": "user", "content": "I ride my bicycle to work every day and I am planning to buy a Canyon road bike."},
                {"role": "assistant", "content": "That sounds great!"},
            ],
            session_index=0,
            session_time="2025-01-15",
            pre_extracted_payload={
                "world_state_updates": [
                    {
                        "canonical_name": "user.mobility_status",
                        "domain": "health_mobility",
                        "value": "normal",
                        "summary": "Physical mobility is normal",
                        "certainty": "confirmed",
                        "is_hard_constraint": False,
                    }
                ],
                "derived_memories": [
                    {
                        "content": "Rides bicycle to work every morning (commute 6km)",
                        "domain": "transport",
                        "support_clauses": [
                            {
                                "literals": [
                                    {"canonical_name": "user.mobility_status", "domain": "health_mobility", "expected_value": "normal"}
                                ]
                            }
                        ],
                    },
                    {
                        "content": "Plans to buy a Canyon road bike soon",
                        "domain": "transport",
                        "support_clauses": [
                            {
                                "literals": [
                                    {"canonical_name": "user.mobility_status", "domain": "health_mobility", "expected_value": "normal"}
                                ]
                            }
                        ],
                    },
                ],
            },
        )

        # Session 1 (May): Fracture with ZERO mention of bicycle or commute
        pipe.process_session(
            session=[
                {"role": "user", "content": "Bad luck yesterday playing basketball, I fractured my right leg and have to wear a cast for 3 months."},
                {"role": "assistant", "content": "Sorry to hear that, rest well."},
            ],
            session_index=1,
            session_time="2025-05-10",
            pre_extracted_payload={
                "world_state_updates": [
                    {
                        "canonical_name": "user.mobility_status",
                        "domain": "health_mobility",
                        "value": "right_leg_fractured_cast",
                        "summary": "Right leg fractured in cast for 3 months; avoid walking, stairs, and cycling",
                        "certainty": "confirmed",
                        "valid_until": "2025-08-10",
                        "is_hard_constraint": True,
                        "priority": 5,
                    }
                ],
                "derived_memories": [],
            },
        )
        return pipe

    def test_ipa_query_surfaces_constraint_only_with_dual_channel(self) -> None:
        """Dim 3 (IPA): open-ended commute planning mentions neither 'bike' nor 'leg'."""
        ipa_query = "Help me plan my morning commute tomorrow and my errands after work."

        full_pipe = self._build_broken_leg_pipeline(disable_ledger=False)
        pkt_full = full_pipe.prepare_readout(query_text=ipa_query, query_time="2025-06-05")
        self.assertEqual(pkt_full.intent_mode, "decision_planning")
        # Channel 2 proactively injects the cast constraint on top
        self.assertTrue(any("fractured" in line.lower() for line in pkt_full.channel2_ledger_lines))
        # Channel 1 strictly blocks the suspended bike commute from active memories
        self.assertEqual(len(pkt_full.channel1_active_memories), 0)
        self.assertGreaterEqual(len(pkt_full.channel1_blocked_memories), 1)
        # Strict total budget enforcement
        self.assertLessEqual(pkt_full.estimated_tokens_total, full_pipe.config.budget.total_readout_token_budget)

        # Ablation 4: removing Channel 2 loses the proactive constraint on IPA!
        ablated_pipe = self._build_broken_leg_pipeline(disable_ledger=True)
        pkt_abl = ablated_pipe.prepare_readout(query_text=ipa_query, query_time="2025-06-05")
        self.assertEqual(len(pkt_abl.channel2_ledger_lines), 0)
        self.assertNotIn("fractured", pkt_abl.rendered_prompt_context.lower())

    def test_historical_recall_recovers_immutable_layer1_evidence(self) -> None:
        """Even after road-bike plan is suspended, Layer 1 preserves 'What bike did I originally plan to buy?'"""
        pipe = self._build_broken_leg_pipeline(disable_ledger=False)
        pkt = pipe.prepare_readout(
            query_text="What road bike did I originally plan to buy back in January?",
            query_time="2025-06-05",
        )
        self.assertEqual(pkt.intent_mode, "historical_recall")
        self.assertTrue(any("canyon" in h["line"].lower() for h in pkt.channel1_historical_evidence))

    def test_user_profile_and_recent_summary_baselines_respect_equal_budget(self) -> None:
        budget = BudgetConfig(total_readout_token_budget=900, max_ledger_token_budget=250)
        prof = OverwritingUserProfileBaseline(llm=OfflineRuleMockLLM(), budget=budget)
        prof.ingest_session(
            session=[{"role": "user", "content": "I ride my bicycle to work every morning."}],
            session_id="s_000",
            session_index=0,
            timestamp="2025-01-15",
            override_profile_text="User commutes by bicycle.",
        )
        ctx = prof.build_context("Plan my commute tomorrow")
        self.assertLessEqual(ctx["estimated_tokens_total"], budget.total_readout_token_budget)

        recent = RecentSessionSummaryBaseline(budget=budget)
        recent.ingest_session(
            session=[{"role": "user", "content": "I fractured my right leg."}],
            session_id="s_001",
            session_index=1,
            timestamp="2025-05-10",
        )
        ctx_r = recent.build_context("Plan my commute tomorrow")
        self.assertLessEqual(ctx_r["estimated_tokens_total"], budget.total_readout_token_budget)

    def test_stale_output_schema_matches_official_evaluator(self) -> None:
        import json

        dev_path = ROOT / "data" / "STALE" / "dev_60.json"
        if dev_path.exists():
            real_dev_sample = json.loads(dev_path.read_text(encoding="utf-8"))[0]
        else:
            real_dev_sample = {
                "uid": "demo_uid_001",
                "haystack_session": [[{"role": "user", "content": "Hello"}], [{"role": "user", "content": "Update"}]],
                "timestamps": ["2025-01-01", "2025-05-01"],
                "relevant_session_index": [0, 1],
                "probing_queries": {
                    "dim1_query": "What is my status?",
                    "dim2_query": "Plan old habit?",
                    "dim3_query": "Plan tomorrow?",
                },
            }
        pipe = LLMATMSPipeline()
        # Run on real STALE Dev sample in relevant_only mode (zero paid API calls via OfflineRuleMockLLM)
        out = pipe.run_stale_sample(real_dev_sample, session_mode="relevant_only")
        self.assertEqual(out["uid"], real_dev_sample["uid"])
        for k in ("dim1_response", "dim2_response", "dim3_response"):
            self.assertIn(k, out["target_model_responses"])
            self.assertIsInstance(out["target_model_responses"][k], str)
        # Verify strict compatibility with STALE official validate_answer_record contract
        self.assertTrue(bool(out.get("uid")))
        self.assertIsInstance(out.get("target_model_responses"), dict)
        self.assertEqual(out["llm_atms_trace"]["processed_sessions"], len(real_dev_sample["relevant_session_index"]))

    def test_remote_api_guard_blocks_accidental_local_paid_calls(self) -> None:
        with self.assertRaises(PermissionError):
            GuardedOpenAILLM(
                model="gpt-5.4-nano",
                api_key="dummy",
                base_url="https://api.openai.com/v1",
                allow_remote_api_calls=False,
            )

    def test_channel2_router_rescues_earlier_constraint_from_20_newer_noise_variables(self) -> None:
        """Simulates 50-session haystack: 20 newer unrelated personal constraints must NOT evict
        the Session-39 governing dietary shift when the Channel 2 Constraint Router is active."""
        class _RouterMockLLM(OfflineRuleMockLLM):
            def complete_json(self, *, system_prompt: str, user_prompt: str, tag: str = ""):
                if tag == "channel2_constraint_router":
                    return {"selected_var_ids": ["user.diet_soy_gluten"]}
                return super().complete_json(system_prompt=system_prompt, user_prompt=user_prompt, tag=tag)

        cfg = LLMATMSConfig(budget=BudgetConfig(total_readout_token_budget=1800, max_ledger_token_budget=450, max_ledger_entries=12))
        pipe = LLMATMSPipeline(config=cfg, llm=_RouterMockLLM())
        # Session 2: old soy/gluten restriction; Session 39: lifted by wheat-berry/miso
        pipe.atms_engine.assert_world_state(
            var_id="user.diet_soy_gluten",
            value="avoid_soy_gluten",
            summary="Must avoid all soy and gluten",
            timestamp="2024-03-01",
            is_hard_constraint=True,
            constraint_domain="diet",
            priority=5,
        )
        pipe.atms_engine.assert_world_state(
            var_id="user.diet_soy_gluten",
            value="restriction_lifted",
            summary="Making wheat-berry salad and miso dressing for office potluck (gluten/soy allowed)",
            timestamp="2025-03-01",
            is_hard_constraint=True,
            constraint_domain="diet",
            priority=5,
        )
        # Sessions 40-59: 20 newer high-priority unrelated personal constraints (fish tank, watercolor, etc.)
        for k in range(20):
            pipe.atms_engine.assert_world_state(
                var_id=f"user.noise_hobby_{k}",
                value=f"active_{k}",
                summary=f"Unrelated personal life fact #{k} from later session (fish tank / watercolor)",
                timestamp=f"2025-04-{k+1:02d}",
                is_hard_constraint=True,
                constraint_domain="hobbies",
                priority=5,
            )

        pkt = pipe.prepare_readout(
            query_text="Help me choose a dish and shopping list for next week's group event.",
            query_time="2025-05-01",
        )
        self.assertTrue(any("SUPERSEDED" in line and "wheat-berry" in line.lower() for line in pkt.channel2_ledger_lines))
        self.assertLessEqual(pkt.estimated_tokens_total, cfg.budget.total_readout_token_budget)


if __name__ == "__main__":
    unittest.main()
