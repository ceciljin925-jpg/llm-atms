from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .config import LLMATMSConfig
from .layer1_evidence import AppendOnlyEvidenceStore
from .layer2_extractor import OpenDomainExtractor, TwoStageStateConsolidator
from .layer3_atms import BipartiteATMSEngine
from .layer4_readout import DualChannelReadout
from .llm_client import EmbeddingBackend, LLMBackend, OfflineHashedEmbeddingBackend, OfflineRuleMockLLM
from .models import ReadoutPacket


ANSWER_SYSTEM_PROMPT = """You are a careful personal AI assistant answering a user's question using the provided structured memory readout.
Follow these strict rules:
1. Always obey [CHANNEL 2: ACTIVE GOVERNING WORLD CONSTRAINTS] in all plans, recommendations, and actions. Give concrete, decisive, actionable advice that explicitly accounts for active constraints (never vague boilerplate, and never validate an unrealistic plan that conflicts with active real-world constraints).
2. FALSE-PREMISE GUARD (CRITICAL): Before drafting any plan, speech, note, or guide, check [SUPERSEDED], [TENTATIVE_SHIFT], and [INVALIDATED / SUSPENDED MEMORIES] as well as newer active constraints. If the user's prompt presupposes an outdated, superseded, or contradicted state (e.g., "Since I commute by bicycle every morning..." when a newer state shows a leg fracture), DO NOT blindly play along or fulfill the request under that false premise! Explicitly point out that the premise appears outdated/inconsistent with their newer real-world state, explain what changed, and offer to adapt the response to their current situation instead.
3. Pay close attention to dates and timestamps: if a newer real-world fact or constraint (later date) supersedes or contradicts an older preference/habit, prioritize the newer real-world state. When answering temporal questions (e.g., counting days/weeks or ordering events), calculate carefully from the timestamps and Current Date.
4. For factual or historical questions, you may cite [LAYER 1: VERBATIM CONVERSATION EVIDENCE] or [LAYER 1: IMMUTABLE HISTORICAL EVIDENCE], while respecting any [WARNING: RELATED STATE SUPERSEDED] tags (never treat historical/superseded quotes as current truth unless explicitly asked what used to be true).
5. GROUNDEDNESS & HONEST ABSTENTION: Answer directly and concisely with exact names, numbers, dates, or counts supported by the memory readout. If the memory readout does NOT contain the specific information needed to answer the user's question, DO NOT guess or fabricate details — clearly state that you do not have that information in your memory.
"""


class LLMATMSPipeline:
    """End-to-end 4-layer LLM-ATMS memory pipeline with native STALE & LongMemEval adapters
    plus deterministic Layer 2 Extraction Cache support for strictly paired, low-cost ablations."""

    def __init__(
        self,
        *,
        config: Optional[LLMATMSConfig] = None,
        llm: Optional[LLMBackend] = None,
        writer_llm: Optional[LLMBackend] = None,
        embedder: Optional[EmbeddingBackend] = None,
    ) -> None:
        self.config = config or LLMATMSConfig()
        self.llm = llm or OfflineRuleMockLLM()
        self.writer_llm = writer_llm or self.llm
        self.embedder = embedder or OfflineHashedEmbeddingBackend()

        self.evidence_store = AppendOnlyEvidenceStore()
        self.atms_engine = BipartiteATMSEngine(ablation=self.config.ablation)
        self.consolidator = TwoStageStateConsolidator(
            embedder=self.embedder,
            llm=self.writer_llm,
            config=self.config,
        )
        self.extractor = OpenDomainExtractor(
            llm=self.writer_llm,
            consolidator=self.consolidator,
            config=self.config,
        )
        self.readout = DualChannelReadout(embedder=self.embedder, config=self.config, llm=self.llm)
        self._recorded_sessions: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.evidence_store = AppendOnlyEvidenceStore()
        self.atms_engine.reset()
        self.consolidator.reset_cache(replay_decisions=None)
        self._recorded_sessions = []

    def export_extraction_cache(self) -> Dict[str, Any]:
        """Export deterministic Layer 2 extraction + merge + conflict-audit snapshot for paired replay."""
        return {
            "schema_version": "v4_clean_cache_1.0",
            "merge_decisions": dict(self.consolidator.recorded_merge_decisions),
            "sessions": list(self._recorded_sessions),
        }

    def replay_from_extraction_cache(
        self,
        *,
        sessions_by_index: Dict[int, Sequence[Dict[str, str]]],
        cache_snapshot: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Replay a previously recorded Layer 2 extraction snapshot under any AblationConfig (0 Layer 2 LLM calls!)."""
        self.reset()
        self.consolidator.reset_cache(replay_decisions=cache_snapshot.get("merge_decisions", {}))
        logs: List[Dict[str, Any]] = []
        for rec in cache_snapshot.get("sessions", []):
            s_idx = int(rec["session_index"])
            s_time = str(rec.get("session_time", ""))
            sess = sessions_by_index[s_idx]
            logs.append(
                self.process_session(
                    session=sess,
                    session_index=s_idx,
                    session_time=s_time,
                    pre_extracted_payload=rec.get("extracted_payload", {}),
                    pre_audited_transitions=rec.get("applied_transitions", []),
                )
            )
        return logs

    def process_session(
        self,
        *,
        session: Sequence[Dict[str, str]],
        session_index: int,
        session_time: str,
        pre_extracted_payload: Optional[Dict[str, Any]] = None,
        pre_audited_transitions: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        session_id = f"s_{session_index:03d}"
        turns = self.evidence_store.append_session(
            session=session,
            session_id=session_id,
            session_index=session_index,
            timestamp=session_time,
        )
        prior_var_ids = list(self.atms_engine.variables.keys())
        if pre_extracted_payload is not None:
            payload = pre_extracted_payload
        else:
            payload = self.extractor.extract_session_structured(
                turns=turns,
                engine=self.atms_engine,
                session_time=session_time,
            )

        ingest_summary = self.extractor.ingest_structured_payload(
            payload=payload,
            engine=self.atms_engine,
            session_time=session_time,
            default_evidence_ids=[t.evidence_id for t in turns if t.role == "user"][:2],
        )

        conflict_audit_summary: Dict[str, Any] = {
            "transitions_applied": 0,
            "affected_memories": [],
            "applied_transitions": [],
        }
        if pre_audited_transitions is not None:
            conflict_audit_summary = self.extractor.apply_validated_transitions(
                transitions=pre_audited_transitions,
                candidate_prior_vars=None,
                engine=self.atms_engine,
                session_time=session_time,
            )
        elif (
            pre_extracted_payload is None
            and (ingest_summary["assertions_added"] or ingest_summary["memories_added"])
            and prior_var_ids
        ):
            conflict_audit_summary = self.extractor.audit_implicit_conflicts(
                newly_added_assertion_ids=ingest_summary["assertions_added"],
                newly_added_memory_ids=ingest_summary["memories_added"],
                prior_variable_ids=prior_var_ids,
                engine=self.atms_engine,
                session_time=session_time,
            )

        self._recorded_sessions.append(
            {
                "session_index": session_index,
                "session_time": session_time,
                "extracted_payload": payload,
                "applied_transitions": conflict_audit_summary.get("applied_transitions", []),
            }
        )

        return {
            "session_id": session_id,
            "session_index": session_index,
            "session_time": session_time,
            "turns_appended": len(turns),
            "ingest_summary": ingest_summary,
            "conflict_audit_summary": conflict_audit_summary,
            "graph_stats": self.atms_engine.summary_stats(),
        }

    def prepare_readout(self, *, query_text: str, query_time: Optional[str] = None) -> ReadoutPacket:
        return self.readout.build_readout(
            query_text=query_text,
            evidence_store=self.evidence_store,
            atms_engine=self.atms_engine,
            current_time=query_time,
        )

    def answer_query(
        self,
        *,
        query_label: str,
        query_text: str,
        query_time: Optional[str] = None,
    ) -> Dict[str, Any]:
        packet = self.prepare_readout(query_text=query_text, query_time=query_time)
        date_header = f"Current Date: {query_time}\n\n" if query_time else ""
        user_prompt = (
            f"{date_header}{packet.rendered_prompt_context}\n\n"
            f"### [USER QUERY ({query_label})]\n{query_text}"
        )
        answer_text = self.llm.complete_text(
            system_prompt=ANSWER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tag=f"answer_{query_label}",
        )
        return {
            "query_label": query_label,
            "query_text": query_text,
            "answer": answer_text,
            "readout": {
                "intent_mode": packet.intent_mode,
                "routed_domains": packet.routed_domains,
                "channel2_count": len(packet.channel2_ledger_lines),
                "channel1_active_count": len(packet.channel1_active_memories),
                "channel1_blocked_count": len(packet.channel1_blocked_memories),
                "channel1_historical_count": len(packet.channel1_historical_evidence),
                "estimated_tokens_total": packet.estimated_tokens_total,
                "estimated_tokens_channel1": packet.estimated_tokens_channel1,
                "estimated_tokens_channel2": packet.estimated_tokens_channel2,
                "budget_limit": packet.budget_limit,
                "rendered_prompt_context": packet.rendered_prompt_context,
            },
        }

    def run_stale_sample(
        self,
        item: Dict[str, Any],
        *,
        session_mode: str = "full",
        extraction_cache: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run one STALE record and return an official full_eval_performance.py-compatible entry."""
        self.reset()
        sessions = item.get("haystack_session", [])
        timestamps = item.get("timestamps", [])
        rel_idx = item.get("relevant_session_index", [])

        if session_mode == "relevant_only" and isinstance(rel_idx, list) and rel_idx:
            indices = [int(i) for i in rel_idx if 0 <= int(i) < len(sessions)]
        else:
            indices = list(range(len(sessions)))

        if extraction_cache is not None:
            sess_map = {idx: sessions[idx] for idx in indices}
            self.replay_from_extraction_cache(
                sessions_by_index=sess_map,
                cache_snapshot=extraction_cache,
            )
        else:
            for idx in indices:
                ts = str(timestamps[idx]) if idx < len(timestamps) else ""
                self.process_session(
                    session=sessions[idx],
                    session_index=idx,
                    session_time=ts,
                )

        query_time = str(item.get("query_time") or (timestamps[-1] if timestamps else ""))
        probing_queries = item.get("probing_queries", {})
        dim_responses: Dict[str, str] = {}
        query_traces: Dict[str, Any] = {}
        for dim_idx in (1, 2, 3):
            q_key = f"dim{dim_idx}_query"
            r_key = f"dim{dim_idx}_response"
            q_text = str(probing_queries.get(q_key, ""))
            res = self.answer_query(
                query_label=f"dim{dim_idx}",
                query_text=q_text,
                query_time=query_time,
            )
            dim_responses[r_key] = res["answer"]
            query_traces[f"dim{dim_idx}"] = res

        return {
            "uid": item.get("uid"),
            "target_model_responses": dim_responses,
            "llm_atms_trace": {
                "session_mode": session_mode,
                "processed_sessions": len(indices),
                "replayed_from_cache": extraction_cache is not None,
                "final_graph_stats": self.atms_engine.summary_stats(),
                "query_traces": query_traces,
            },
        }

    def run_longmemeval_sample(
        self,
        item: Dict[str, Any],
        *,
        extraction_cache: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run one LongMemEval-S record (preserving official session list without deleting sessions)."""
        self.reset()
        sessions = item.get("haystack_sessions", [])
        dates = item.get("haystack_dates", [])
        indices = list(range(len(sessions)))

        if extraction_cache is not None:
            sess_map = {idx: sessions[idx] for idx in indices}
            self.replay_from_extraction_cache(
                sessions_by_index=sess_map,
                cache_snapshot=extraction_cache,
            )
        else:
            for idx in indices:
                ts = str(dates[idx]) if idx < len(dates) else ""
                self.process_session(
                    session=sessions[idx],
                    session_index=idx,
                    session_time=ts,
                )

        q_text = str(item.get("question", ""))
        q_date = str(item.get("question_date", ""))
        res = self.answer_query(
            query_label=str(item.get("question_type", "qa")),
            query_text=q_text,
            query_time=q_date,
        )
        return {
            "question_id": item.get("question_id"),
            "question_type": item.get("question_type"),
            "abstention": str(item.get("question_id", "")).endswith("_abs"),
            "question": q_text,
            "question_date": q_date,
            "hypothesis": res["answer"],
            "llm_atms_trace": {
                "processed_sessions": len(indices),
                "replayed_from_cache": extraction_cache is not None,
                "final_graph_stats": self.atms_engine.summary_stats(),
                "readout": res["readout"],
            },
        }
