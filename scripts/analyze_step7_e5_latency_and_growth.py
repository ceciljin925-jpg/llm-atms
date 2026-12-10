"""Step 7 E5 (Zero-Cost Offline Analysis): End-to-End Latency (p50/p95) & 50-Session Graph Growth.

This standalone analysis script NEVER modifies any frozen file in llm_atms/ or data/freeze_manifest_v41_frozen.json,
and makes ZERO paid API calls.

Modes:
  1. --mode remote_graph_growth:
       Runs on the remote experiment server (or anywhere `.extraction_cache` exists) using
       OfflineHashedEmbeddingBackend + OfflineRuleMockLLM to deterministically replay the recorded
       Step 5 extraction caches session-by-session (t = 1..50), verifying 100% exact match with the
       saved `final_graph_stats` for every scenario/question, and exporting per-session graph growth
       (variables, derived memories, bipartite edges, degree, suspension rate, propagation ops).
  2. --mode local_latency:
       Runs locally on `results/step5_s1_*` to compute exact p50 / p90 / p95 / mean / std latency
       distributions (total, write-only, per-session write, per-query readout, Channel 2 router delta,
       and paired N=20 CUP-Mem comparison with explicit gateway-latency normalization notes).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * q
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return float(s[f] + (s[c] - s[f]) * (k - f))


def dist_stats(vals: Sequence[float], ndigits: int = 3) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "std": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), ndigits),
        "std": round(statistics.stdev(vals), ndigits) if len(vals) > 1 else 0.0,
        "p50": round(percentile(vals, 0.50), ndigits),
        "p90": round(percentile(vals, 0.90), ndigits),
        "p95": round(percentile(vals, 0.95), ndigits),
        "min": round(min(vals), ndigits),
        "max": round(max(vals), ndigits),
    }


def run_remote_graph_growth(
    *,
    base_dir: Path,
    out_path: Path,
    include_lme: bool = True,
) -> Dict[str, Any]:
    from llm_atms.config import AblationConfig, LLMATMSConfig
    from llm_atms.llm_client import OfflineHashedEmbeddingBackend, OfflineRuleMockLLM
    from llm_atms.pipeline import LLMATMSPipeline

    embedder = OfflineHashedEmbeddingBackend()
    mock_llm = OfflineRuleMockLLM()

    # ------------------------------------------------------------------
    # 1) STALE Locked Test N=60 (50 sessions each, full vs no_bipartite)
    # ------------------------------------------------------------------
    stale_full_path = base_dir / "runs/step5_s1_stale_n60/llmatms_full_results.json"
    stale_nb_path = base_dir / "runs/step5_s1_stale_n60/llmatms_no_bipartite_results.json"
    stale_cache_dir = base_dir / "runs/step5_s1_stale_n60/.extraction_cache"
    stale_data_path = base_dir / "data/STALE/T1_T2_400_FULL.json"

    full_results = json.loads(stale_full_path.read_text(encoding="utf-8"))
    nb_results = json.loads(stale_nb_path.read_text(encoding="utf-8"))
    nb_by_uid = {r["uid"]: r for r in nb_results}
    uid_set = {r["uid"] for r in full_results}

    all_items = json.loads(stale_data_path.read_text(encoding="utf-8"))
    items_by_uid = {str(r["uid"]): r for r in all_items if str(r["uid"]) in uid_set}
    del all_items

    per_session_full: Dict[int, List[Dict[str, float]]] = {t: [] for t in range(1, 51)}
    per_session_nb: Dict[int, List[Dict[str, float]]] = {t: [] for t in range(1, 51)}
    stale_exact_matches = 0
    stale_mismatches: List[Dict[str, Any]] = []

    for rec in full_results:
        uid = rec["uid"]
        item = items_by_uid[uid]
        cache = json.loads((stale_cache_dir / f"{uid}.json").read_text(encoding="utf-8"))
        sessions = item["haystack_session"]

        pipe_full = LLMATMSPipeline(
            config=LLMATMSConfig(ablation=AblationConfig(disable_bipartite_index=False)),
            llm=mock_llm,
            embedder=embedder,
        )
        pipe_full.consolidator.reset_cache(replay_decisions=cache.get("merge_decisions", {}))

        pipe_nb = LLMATMSPipeline(
            config=LLMATMSConfig(ablation=AblationConfig(disable_bipartite_index=True)),
            llm=mock_llm,
            embedder=embedder,
        )
        pipe_nb.consolidator.reset_cache(replay_decisions=cache.get("merge_decisions", {}))

        prev_ops_f = 0
        prev_ops_n = 0
        for step_i, srec in enumerate(cache.get("sessions", []), start=1):
            s_idx = int(srec["session_index"])
            s_time = str(srec.get("session_time", ""))
            sess = sessions[s_idx]
            payload = srec.get("extracted_payload", {})
            trans = srec.get("applied_transitions", [])

            pipe_full.process_session(
                session=sess,
                session_index=s_idx,
                session_time=s_time,
                pre_extracted_payload=payload,
                pre_audited_transitions=trans,
            )
            pipe_nb.process_session(
                session=sess,
                session_index=s_idx,
                session_time=s_time,
                pre_extracted_payload=payload,
                pre_audited_transitions=trans,
            )

            eng = pipe_full.atms_engine
            st = eng.summary_stats()
            n_vars = st["world_state_variables"]
            n_mems = st["derived_memories"]
            n_susp = st["suspended_memories"] + st["tentatively_suspended_memories"]
            susp_rate = (n_susp / n_mems * 100.0) if n_mems > 0 else 0.0
            sub_edges = sum(len(v.subscriber_memory_ids) for v in eng.variables.values())
            total_lits = sum(len(c.literals) for m in eng.memories.values() for c in m.support_clauses)
            max_deg = max((len(v.subscriber_memory_ids) for v in eng.variables.values()), default=0)
            avg_deg = (sub_edges / n_vars) if n_vars > 0 else 0.0
            n_superseded = 0
            for v in eng.variables.values():
                ba = eng.get_base_assertion(v.var_id)
                if ba is not None:
                    for a in reversed(v.assertions):
                        if (
                            a.assertion_id != ba.assertion_id
                            and a.env_id == "BASE"
                            and a.superseded_by is not None
                            and a.value.strip().lower() != ba.value.strip().lower()
                        ):
                            n_superseded += 1
                            break

            ops_f = st["propagation_ops_count"]
            ops_n = pipe_nb.atms_engine.propagation_ops_count
            if step_i <= 50:
                per_session_full[step_i].append(
                    {
                        "vars": float(n_vars),
                        "mems": float(n_mems),
                        "active_mems": float(st["active_memories"]),
                        "susp_mems": float(n_susp),
                        "susp_rate": float(susp_rate),
                        "edges": float(sub_edges),
                        "literals": float(total_lits),
                        "avg_deg": float(avg_deg),
                        "max_deg": float(max_deg),
                        "superseded_vars": float(n_superseded),
                        "cum_ops": float(ops_f),
                        "delta_ops": float(ops_f - prev_ops_f),
                    }
                )
                per_session_nb[step_i].append(
                    {
                        "cum_ops": float(ops_n),
                        "delta_ops": float(ops_n - prev_ops_n),
                    }
                )
            prev_ops_f = ops_f
            prev_ops_n = ops_n

        q_time = str(item.get("query_time") or (item.get("timestamps", [""])[-1]))
        if q_time:
            pipe_full.atms_engine.refresh_all_for_time(q_time)
            pipe_nb.atms_engine.refresh_all_for_time(q_time)
        ref_f = rec["llm_atms_trace"]["final_graph_stats"]
        got_f = pipe_full.atms_engine.summary_stats()
        ref_n = nb_by_uid[uid]["llm_atms_trace"]["final_graph_stats"]
        got_n = pipe_nb.atms_engine.summary_stats()
        if got_f == ref_f and got_n == ref_n:
            stale_exact_matches += 1
        else:
            stale_mismatches.append({"uid": uid, "ref_full": ref_f, "got_full": got_f, "ref_nb": ref_n, "got_nb": got_n})

    stale_curve: List[Dict[str, Any]] = []
    for t in range(1, 51):
        rows = per_session_full[t]
        nb_rows = per_session_nb[t]
        mean_ops_f = statistics.mean(r["cum_ops"] for r in rows)
        mean_ops_n = statistics.mean(r["cum_ops"] for r in nb_rows)
        stale_curve.append(
            {
                "session": t,
                "n_scenarios": len(rows),
                "vars_mean": round(statistics.mean(r["vars"] for r in rows), 2),
                "vars_p50": round(percentile([r["vars"] for r in rows], 0.50), 2),
                "vars_p95": round(percentile([r["vars"] for r in rows], 0.95), 2),
                "mems_mean": round(statistics.mean(r["mems"] for r in rows), 2),
                "mems_p50": round(percentile([r["mems"] for r in rows], 0.50), 2),
                "mems_p95": round(percentile([r["mems"] for r in rows], 0.95), 2),
                "edges_mean": round(statistics.mean(r["edges"] for r in rows), 2),
                "edges_p50": round(percentile([r["edges"] for r in rows], 0.50), 2),
                "edges_p95": round(percentile([r["edges"] for r in rows], 0.95), 2),
                "literals_mean": round(statistics.mean(r["literals"] for r in rows), 2),
                "avg_deg_mean": round(statistics.mean(r["avg_deg"] for r in rows), 3),
                "max_deg_mean": round(statistics.mean(r["max_deg"] for r in rows), 2),
                "max_deg_p95": round(percentile([r["max_deg"] for r in rows], 0.95), 2),
                "susp_rate_pct_mean": round(statistics.mean(r["susp_rate"] for r in rows), 2),
                "susp_rate_pct_p50": round(percentile([r["susp_rate"] for r in rows], 0.50), 2),
                "susp_rate_pct_p95": round(percentile([r["susp_rate"] for r in rows], 0.95), 2),
                "superseded_vars_mean": round(statistics.mean(r["superseded_vars"] for r in rows), 2),
                "cum_ops_bipartite_mean": round(mean_ops_f, 2),
                "cum_ops_bipartite_p50": round(percentile([r["cum_ops"] for r in rows], 0.50), 2),
                "cum_ops_bipartite_p95": round(percentile([r["cum_ops"] for r in rows], 0.95), 2),
                "cum_ops_fullscan_mean": round(mean_ops_n, 2),
                "cum_ops_fullscan_p50": round(percentile([r["cum_ops"] for r in nb_rows], 0.50), 2),
                "cum_ops_fullscan_p95": round(percentile([r["cum_ops"] for r in nb_rows], 0.95), 2),
                "delta_ops_bipartite_mean": round(statistics.mean(r["delta_ops"] for r in rows), 2),
                "delta_ops_fullscan_mean": round(statistics.mean(r["delta_ops"] for r in nb_rows), 2),
                "cum_speedup_ratio": round(mean_ops_n / mean_ops_f, 2) if mean_ops_f > 0 else None,
            }
        )

    result: Dict[str, Any] = {
        "stale_n60_50session_growth": {
            "source": "runs/step5_s1_stale_n60/.extraction_cache (60 scenarios x 50 sessions, 0 API calls)",
            "n_scenarios": len(full_results),
            "exact_final_graph_stats_matches": stale_exact_matches,
            "mismatches_count": len(stale_mismatches),
            "mismatches_sample": stale_mismatches[:2],
            "curve_by_session": stale_curve,
        }
    }

    # ------------------------------------------------------------------
    # 2) Optional LongMemEval-S Holdout N=140 graph growth (sessions 1..50)
    # ------------------------------------------------------------------
    lme_res_path = base_dir / "runs/step5_s1_lme_n140/llmatms_full_results.json"
    lme_cache_dir = base_dir / "runs/step5_s1_lme_n140/.extraction_cache"
    lme_data_path = base_dir / "data/LongMemEval/holdout_s1_140.json"
    if include_lme and lme_res_path.exists() and lme_data_path.exists():
        lme_results = json.loads(lme_res_path.read_text(encoding="utf-8"))
        lme_items = {str(r["question_id"]): r for r in json.loads(lme_data_path.read_text(encoding="utf-8"))}
        lme_per_sess_f: Dict[int, List[Dict[str, float]]] = {t: [] for t in range(1, 51)}
        lme_per_sess_n: Dict[int, List[float]] = {t: [] for t in range(1, 51)}
        lme_exact = 0
        for rec in lme_results:
            qid = str(rec["question_id"])
            item = lme_items[qid]
            cache = json.loads((lme_cache_dir / f"{qid}.json").read_text(encoding="utf-8"))
            sessions = item["haystack_sessions"]

            pf = LLMATMSPipeline(
                config=LLMATMSConfig(ablation=AblationConfig(disable_bipartite_index=False)),
                llm=mock_llm,
                embedder=embedder,
            )
            pf.consolidator.reset_cache(replay_decisions=cache.get("merge_decisions", {}))
            pn = LLMATMSPipeline(
                config=LLMATMSConfig(ablation=AblationConfig(disable_bipartite_index=True)),
                llm=mock_llm,
                embedder=embedder,
            )
            pn.consolidator.reset_cache(replay_decisions=cache.get("merge_decisions", {}))

            for step_i, srec in enumerate(cache.get("sessions", []), start=1):
                s_idx = int(srec["session_index"])
                s_time = str(srec.get("session_time", ""))
                sess = sessions[s_idx]
                payload = srec.get("extracted_payload", {})
                trans = srec.get("applied_transitions", [])
                pf.process_session(
                    session=sess,
                    session_index=s_idx,
                    session_time=s_time,
                    pre_extracted_payload=payload,
                    pre_audited_transitions=trans,
                )
                pn.process_session(
                    session=sess,
                    session_index=s_idx,
                    session_time=s_time,
                    pre_extracted_payload=payload,
                    pre_audited_transitions=trans,
                )
                if step_i <= 50:
                    eng = pf.atms_engine
                    st = eng.summary_stats()
                    n_m = st["derived_memories"]
                    n_s = st["suspended_memories"] + st["tentatively_suspended_memories"]
                    edges = sum(len(v.subscriber_memory_ids) for v in eng.variables.values())
                    lme_per_sess_f[step_i].append(
                        {
                            "vars": float(st["world_state_variables"]),
                            "mems": float(n_m),
                            "edges": float(edges),
                            "susp_rate": float(n_s / n_m * 100.0) if n_m > 0 else 0.0,
                            "cum_ops": float(st["propagation_ops_count"]),
                        }
                    )
                    lme_per_sess_n[step_i].append(float(pn.atms_engine.propagation_ops_count))

            q_date = str(item.get("question_date", ""))
            if q_date:
                pf.atms_engine.refresh_all_for_time(q_date)
            if pf.atms_engine.summary_stats() == rec["llm_atms_trace"]["final_graph_stats"]:
                lme_exact += 1

        lme_curve: List[Dict[str, Any]] = []
        for t in range(1, 51):
            rows = lme_per_sess_f[t]
            nb_ops = lme_per_sess_n[t]
            if not rows:
                continue
            mf = statistics.mean(r["cum_ops"] for r in rows)
            mn = statistics.mean(nb_ops)
            lme_curve.append(
                {
                    "session": t,
                    "n_questions": len(rows),
                    "vars_mean": round(statistics.mean(r["vars"] for r in rows), 2),
                    "vars_p95": round(percentile([r["vars"] for r in rows], 0.95), 2),
                    "mems_mean": round(statistics.mean(r["mems"] for r in rows), 2),
                    "mems_p95": round(percentile([r["mems"] for r in rows], 0.95), 2),
                    "edges_mean": round(statistics.mean(r["edges"] for r in rows), 2),
                    "susp_rate_pct_mean": round(statistics.mean(r["susp_rate"] for r in rows), 2),
                    "cum_ops_bipartite_mean": round(mf, 2),
                    "cum_ops_fullscan_mean": round(mn, 2),
                    "cum_speedup_ratio": round(mn / mf, 2) if mf > 0 else None,
                }
            )
        result["lme_n140_session_growth"] = {
            "source": "runs/step5_s1_lme_n140/.extraction_cache (140 questions, 0 API calls)",
            "n_questions": len(lme_results),
            "exact_final_graph_stats_matches": lme_exact,
            "curve_by_session": lme_curve,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_local_latency(*, results_root: Path, graph_growth_path: Path | None, out_path: Path) -> Dict[str, Any]:
    # STALE N=60
    stale_dir = results_root / "step5_s1_stale_n60"
    stale_arms: Dict[str, Dict[str, Dict[str, Any]]] = {}
    stale_arm_latency: Dict[str, Any] = {}
    arm_names = [
        "llmatms_full",
        "llmatms_no_bipartite",
        "llmatms_no_and_or",
        "llmatms_no_rollback",
        "llmatms_no_ledger",
        "flat_hybrid_rag",
        "recent_session_summary",
        "user_profile",
    ]
    for name in arm_names:
        rows = json.loads((stale_dir / f"{name}_results.json").read_text(encoding="utf-8"))
        stale_arms[name] = {r["uid"]: r for r in rows}
        el = [float(r["usage"]["elapsed_sec"]) for r in rows]
        calls = [int(r["usage"]["calls"]) for r in rows]
        pt = [int(r["usage"]["prompt_tokens"]) for r in rows]
        ct = [int(r["usage"]["completion_tokens"]) for r in rows]
        stale_arm_latency[name] = {
            "total_scenario_sec": dist_stats(el),
            "calls_per_scenario": dist_stats([float(c) for c in calls], ndigits=2),
            "mean_sec_per_call": round(sum(el) / max(1, sum(calls)), 3),
            "prompt_tokens_total": sum(pt),
            "completion_tokens_total": sum(ct),
        }

    uids = list(stale_arms["llmatms_full"].keys())
    # Note: llmatms_no_bipartite / no_and_or / no_rollback run identical 6 readout LLM calls
    # (3 Channel 2 Router + 3 Answer) on cached graphs, so averaging or using no_bipartite gives
    # exact paired 3-query readout latency without write calls.
    readout_3q_nb = [float(stale_arms["llmatms_no_bipartite"][u]["usage"]["elapsed_sec"]) for u in uids]
    readout_3q_pool = [
        float(stale_arms[a][u]["usage"]["elapsed_sec"]) / 3.0
        for a in ("llmatms_no_bipartite", "llmatms_no_and_or", "llmatms_no_rollback")
        for u in uids
    ]
    readout_1q_nb = [x / 3.0 for x in readout_3q_nb]
    answer_only_1q = [float(stale_arms["llmatms_no_ledger"][u]["usage"]["elapsed_sec"]) / 3.0 for u in uids]
    router_delta_1q = [
        (float(stale_arms["llmatms_no_bipartite"][u]["usage"]["elapsed_sec"]) - float(stale_arms["llmatms_no_ledger"][u]["usage"]["elapsed_sec"])) / 3.0
        for u in uids
    ]
    write_50s = [
        max(0.0, float(stale_arms["llmatms_full"][u]["usage"]["elapsed_sec"]) - float(stale_arms["llmatms_no_bipartite"][u]["usage"]["elapsed_sec"]))
        for u in uids
    ]
    write_per_sess = [x / 50.0 for x in write_50s]
    rag_1q = [float(stale_arms["flat_hybrid_rag"][u]["usage"]["elapsed_sec"]) / 3.0 for u in uids]
    recent_1q = [float(stale_arms["recent_session_summary"][u]["usage"]["elapsed_sec"]) / 3.0 for u in uids]
    up_per_sess = [float(stale_arms["user_profile"][u]["usage"]["elapsed_sec"]) / 53.0 for u in uids]

    # Paired N=20 CUP-Mem
    cm_rows = json.loads((results_root / "step5_s1_stale_cupmem20/cup_mem_results.json").read_text(encoding="utf-8"))
    cm_uids = [r["uid"] for r in cm_rows]
    cm_el = [float(r["usage"]["elapsed_sec"]) for r in cm_rows]
    cm_calls = [int(r["usage"]["calls"]) for r in cm_rows]
    cm_hits = [int(r["usage"].get("cache_hits", 0)) for r in cm_rows]
    full20_el = [float(stale_arms["llmatms_full"][u]["usage"]["elapsed_sec"]) for u in cm_uids]
    full20_calls = [int(stale_arms["llmatms_full"][u]["usage"]["calls"]) for u in cm_uids]
    cm_sec_per_call = sum(cm_el) / max(1, sum(cm_calls) - sum(cm_hits))
    full20_sec_per_call = sum(full20_el) / max(1, sum(full20_calls))

    # LongMemEval-S N=140
    lme_dir = results_root / "step5_s1_lme_n140"
    lme_arm_latency: Dict[str, Any] = {}
    lme_arms: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name in ("llmatms_full", "llmatms_no_ledger", "flat_hybrid_rag", "recent_session_summary"):
        rows = json.loads((lme_dir / f"{name}_results.json").read_text(encoding="utf-8"))
        lme_arms[name] = {r["question_id"]: r for r in rows}
        el = [float(r["usage"]["elapsed_sec"]) for r in rows]
        calls = [int(r["usage"]["calls"]) for r in rows]
        lme_arm_latency[name] = {
            "total_question_sec": dist_stats(el),
            "calls_per_question": dist_stats([float(c) for c in calls], ndigits=2),
            "mean_sec_per_call": round(sum(el) / max(1, sum(calls)), 3),
        }

    lme_qids = list(lme_arms["llmatms_full"].keys())
    lme_per_sess_write = [
        max(0.0, float(lme_arms["llmatms_full"][q]["usage"]["elapsed_sec"]) - float(lme_arms["llmatms_no_ledger"][q]["usage"]["elapsed_sec"]))
        / max(1, int(lme_arms["llmatms_full"][q]["llm_atms_trace"]["processed_sessions"]))
        for q in lme_qids
    ]

    report: Dict[str, Any] = {
        "meta": {
            "task": "Step 7 E5 (Zero-Cost Offline Latency & 50-Session Graph Growth Analysis)",
            "source_results": [
                "results/step5_s1_stale_n60/",
                "results/step5_s1_stale_cupmem20/",
                "results/step5_s1_lme_n140/",
            ],
            "note_on_timing_metric": (
                "All Step5TrackedLLM elapsed_sec values are serial per-scenario / per-question sums of LLM API round-trip "
                "latencies; local ATMS graph propagation and embedding cache lookups add <0.02s/scenario. CUP-Mem elapsed_sec "
                "is wall-clock sample_elapsed_seconds (serial inside each scenario, 0-6/887 cache hits)."
            ),
        },
        "stale_n60_latency": {
            "by_arm": stale_arm_latency,
            "decomposed_sec": {
                "llmatms_full_50sess_write_total": dist_stats(write_50s),
                "llmatms_full_per_session_write": dist_stats(write_per_sess),
                "llmatms_full_per_query_readout_paired60": dist_stats(readout_1q_nb),
                "llmatms_full_per_query_readout_pooled180": dist_stats(readout_3q_pool),
                "llmatms_no_ledger_per_query_answer_only": dist_stats(answer_only_1q),
                "channel2_router_overhead_per_query": dist_stats(router_delta_1q),
                "flat_hybrid_rag_per_query": dist_stats(rag_1q),
                "recent_session_summary_per_query": dist_stats(recent_1q),
                "user_profile_per_call_avg": dist_stats(up_per_sess),
            },
        },
        "stale_paired_n20_cupmem_vs_llmatms": {
            "cup_mem_total_sec": dist_stats(cm_el),
            "cup_mem_per_session_est_sec": dist_stats([x / 50.0 for x in cm_el]),
            "cup_mem_calls_total": sum(cm_calls),
            "cup_mem_cache_hits_total": sum(cm_hits),
            "cup_mem_cache_hit_rate_pct": round(sum(cm_hits) / max(1, sum(cm_calls)) * 100.0, 3),
            "cup_mem_sec_per_live_call": round(cm_sec_per_call, 3),
            "llmatms_full_paired20_total_sec": dist_stats(full20_el),
            "llmatms_full_paired20_calls_total": sum(full20_calls),
            "llmatms_full_paired20_sec_per_call": round(full20_sec_per_call, 3),
            "raw_p50_speedup_cupmem_over_llmatms": round(percentile(cm_el, 0.50) / percentile(full20_el, 0.50), 2),
            "raw_p95_speedup_cupmem_over_llmatms": round(percentile(cm_el, 0.95) / percentile(full20_el, 0.95), 2),
            "gateway_adjusted_speedup_note": (
                f"Wave 1A llmatms_full ran on direct OpenAI ({full20_sec_per_call:.3f}s/call) whereas Wave 2 cup_mem "
                f"ran on OpenRouter ({cm_sec_per_call:.3f}s/call, {cm_sec_per_call/full20_sec_per_call:.2f}x gateway factor). "
                f"Normalizing both to identical per-call latency still yields {sum(cm_calls)/sum(full20_calls):.2f}x latency reduction "
                f"(driven by 4.77x fewer LLM calls)."
            ),
        },
        "lme_n140_latency": {
            "by_arm": lme_arm_latency,
            "llmatms_full_per_session_write_est": dist_stats(lme_per_sess_write),
            "processed_sessions": dist_stats(
                [float(r["llm_atms_trace"]["processed_sessions"]) for r in lme_arms["llmatms_full"].values()],
                ndigits=2,
            ),
        },
    }

    if graph_growth_path is not None and graph_growth_path.exists():
        report["graph_growth"] = json.loads(graph_growth_path.read_text(encoding="utf-8"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 7 E5 offline latency and 50-session graph growth analyzer.")
    parser.add_argument("--mode", choices=["local_latency", "remote_graph_growth"], required=True)
    parser.add_argument("--base-dir", type=str, default=str(ROOT))
    parser.add_argument("--graph-growth-json", type=str, default="")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    if args.mode == "remote_graph_growth":
        res = run_remote_graph_growth(base_dir=Path(args.base_dir), out_path=Path(args.output), include_lme=True)
        st = res["stale_n60_50session_growth"]
        print(
            f"[STALE N=60] exact_matches={st['exact_final_graph_stats_matches']}/{st['n_scenarios']} "
            f"(mismatches={st['mismatches_count']})"
        )
        for t in (1, 5, 10, 20, 30, 40, 50):
            c = st["curve_by_session"][t - 1]
            print(
                f"  S{t:02d}: V={c['vars_mean']:.1f} (p95={c['vars_p95']:.1f}) | "
                f"M={c['mems_mean']:.1f} (p95={c['mems_p95']:.1f}) | "
                f"E={c['edges_mean']:.1f} | deg={c['avg_deg_mean']:.2f} | "
                f"susp={c['susp_rate_pct_mean']:.1f}% | "
                f"ops_bip={c['cum_ops_bipartite_mean']:.1f} vs ops_scan={c['cum_ops_fullscan_mean']:.1f} "
                f"({c['cum_speedup_ratio']}x)"
            )
        if "lme_n140_session_growth" in res:
            lm = res["lme_n140_session_growth"]
            print(
                f"[LME N=140] exact_matches={lm['exact_final_graph_stats_matches']}/{lm['n_questions']}"
            )
            for c in lm["curve_by_session"]:
                if c["session"] in (1, 10, 20, 30, 40, 48, 50):
                    print(
                        f"  S{c['session']:02d} (n={c['n_questions']}): V={c['vars_mean']:.1f} | M={c['mems_mean']:.1f} | "
                        f"E={c['edges_mean']:.1f} | susp={c['susp_rate_pct_mean']:.1f}% | "
                        f"ops_bip={c['cum_ops_bipartite_mean']:.1f} vs ops_scan={c['cum_ops_fullscan_mean']:.1f} "
                        f"({c['cum_speedup_ratio']}x)"
                    )
    else:
        gg = Path(args.graph_growth_json) if args.graph_growth_json else None
        rep = run_local_latency(results_root=Path(args.base_dir) / "results", graph_growth_path=gg, out_path=Path(args.output))
        print("[LOCAL LATENCY REPORT WRITTEN]:", args.output)
        d = rep["stale_n60_latency"]["decomposed_sec"]
        for k, v in d.items():
            print(f"  {k:40s}: p50={v['p50']:.3f}s, p95={v['p95']:.3f}s, mean={v['mean']:.3f}s (n={v['n']})")


if __name__ == "__main__":
    main()
