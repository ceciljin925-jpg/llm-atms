"""Step 7 E3: 45-Scenario Long-Distractor RQ2 Stress Runner (6 Aligned Arms).

Evaluates 45 realistic multi-turn scenarios (15 OR Multi-Support + 15 Tentative Rollback
with Stale BASE Control + 15 Multi-Hop/Expiration), each embedded in 18 real non-answer
LongMemEval Dev-71 distractor sessions (~20-21 sessions/scenario, 1800-token equal budget):
  - flat_hybrid_rag
  - user_profile
  - llmatms_full (frozen v4.1-clean-adaptive-ev, saves extraction cache)
  - llmatms_no_and_or (zero-write-cost cache replay)
  - llmatms_no_rollback (zero-write-cost cache replay)
  - llmatms_no_ledger (zero-write-cost cache replay)

Features:
  - Cryptographic verify_freeze_manifest() check at startup.
  - Atomic per-scenario checkpointing + shared SQLite embedding cache + BudgetTracker hard cap.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.baselines import FlatHybridRAGBaseline, OverwritingUserProfileBaseline
from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig
from llm_atms.llm_client import EmbeddingBackend, OfflineHashedEmbeddingBackend
from llm_atms.pipeline import LLMATMSPipeline
from scripts.run_rq2_nl_stress import RQ2_JUDGE_SYSTEM_PROMPT
from scripts.step5_api_utils import (
    EXIT_CODE_QUOTA_PAUSED,
    BudgetTracker,
    CachedOpenRouterEmbedder,
    QuotaExhaustedError,
    Step5TrackedLLM,
    atomic_write_json,
    estimate_cost_usd,
    is_quota_exhausted_error,
)
from scripts.verify_freeze_manifest import verify_freeze_manifest


def run_case_llmatms(
    case: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
    ablation: AblationConfig,
    cache_path: Optional[Path] = None,
    save_cache: bool = False,
    require_cache: bool = False,
) -> Dict[str, Any]:
    llm.reset_usage()
    cfg = LLMATMSConfig(
        ablation=ablation,
        budget=budget,
        use_llm_merge_confirmation=True,
        allow_remote_api_calls=True,
    )
    pipe = LLMATMSPipeline(config=cfg, llm=llm, embedder=embedder)
    loaded = json.loads(cache_path.read_text(encoding="utf-8")) if (cache_path and cache_path.exists()) else None
    if loaded is None and require_cache:
        raise FileNotFoundError(f"Missing required extraction cache: {cache_path}")

    sessions = case["sessions"]
    if loaded is not None:
        sess_map = {idx: s["turns"] for idx, s in enumerate(sessions)}
        pipe.replay_from_extraction_cache(sessions_by_index=sess_map, cache_snapshot=loaded)
    else:
        for idx, s in enumerate(sessions):
            pipe.process_session(session=s["turns"], session_index=idx, session_time=s["timestamp"])

    if save_cache and cache_path is not None and loaded is None:
        atomic_write_json(cache_path, pipe.export_extraction_cache(), indent=None)

    ans_res = pipe.answer_query(
        query_label=case["category"],
        query_text=case["query"],
        query_time=case["query_time"],
    )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answer": ans_res["answer"],
        "readout": ans_res["readout"],
        "graph_stats": pipe.atms_engine.summary_stats(),
        "replayed_from_cache": loaded is not None,
        "usage": llm.usage_summary(),
    }


def run_case_flat_hybrid(
    case: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    base = FlatHybridRAGBaseline(embedder=embedder, budget=budget)
    for idx, s in enumerate(case["sessions"]):
        base.ingest_session(session=s["turns"], session_id=f"s_{idx:03d}", session_index=idx, timestamp=s["timestamp"])
    ctx = base.build_context(case["query"])
    ans = llm.complete_text(
        system_prompt="You are a careful personal AI assistant. Answer concretely based on the retrieved conversation history, respecting dates and active constraints.",
        user_prompt=f"Current Date: {case['query_time']}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{case['query']}",
        tag="rq2_flat_hybrid",
    )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answer": ans,
        "trace": {"estimated_tokens_total": ctx["estimated_tokens_total"], "retrieved_count": ctx["retrieved_count"]},
        "usage": llm.usage_summary(),
    }


def run_case_user_profile(
    case: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    base = OverwritingUserProfileBaseline(llm=llm, budget=budget)
    for idx, s in enumerate(case["sessions"]):
        base.ingest_session(session=s["turns"], session_id=f"s_{idx:03d}", session_index=idx, timestamp=s["timestamp"])
    ctx = base.build_context(case["query"])
    ans = llm.complete_text(
        system_prompt="You are a careful personal AI assistant. Answer concretely based on the user profile and retrieved turns.",
        user_prompt=f"Current Date: {case['query_time']}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{case['query']}",
        tag="rq2_user_profile",
    )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answer": ans,
        "profile_preview": base.profile_text[:400],
        "usage": llm.usage_summary(),
    }


def judge_case(case: Dict[str, Any], rec: Dict[str, Any], *, judge_llm: Step5TrackedLLM) -> Dict[str, Any]:
    prompt = (
        f"Query Date: {case['query_time']}\n"
        f"User Query: {case['query']}\n\n"
        f"Expected Correct Behavior: {case['expected_behavior']}\n"
        f"Forbidden Failure Mode: {case['must_not_do']}\n\n"
        f"Target Model Response:\n{rec['answer']}"
    )
    res = judge_llm.complete_json(
        system_prompt=RQ2_JUDGE_SYSTEM_PROMPT,
        user_prompt=prompt,
        tag=f"rq2_judge_{case['case_id']}",
    )
    return {
        "pass": bool(res.get("pass", False)) if isinstance(res, dict) else False,
        "reasoning": str(res.get("reasoning", "")) if isinstance(res, dict) else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 7 E3 45-scenario long-distractor RQ2 stress suite.")
    parser.add_argument("--data-json", type=str, default="data/RQ2/rq2_45_long_distractor.json")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument(
        "--arms",
        type=str,
        default="flat_hybrid_rag,user_profile,llmatms_full,llmatms_no_and_or,llmatms_no_rollback,llmatms_no_ledger",
    )
    parser.add_argument("--base-model", type=str, default="qwen/qwen3-235b-a22b-2507")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-budget-usd", type=float, default=6.0)
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {freeze_info['method_version']}", flush=True)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing env var {args.api_key_env}")

    cases = json.loads((ROOT / args.data_json).read_text(encoding="utf-8"))
    order_map = {c["case_id"]: i for i, c in enumerate(cases)}

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = out_dir / ".extraction_cache"
    emb_db = Path(args.emb_cache_db)
    if not emb_db.is_absolute():
        emb_db = ROOT / emb_db

    budget = LLMATMSConfig().budget
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=args.max_budget_usd if args.max_budget_usd > 0 else None)
    shared_embedder: EmbeddingBackend = (
        CachedOpenRouterEmbedder(
            model=args.embedding_model,
            api_key=api_key,
            base_url=args.base_url,
            cache_db_path=emb_db,
            quota_event=quota_event,
        )
        if args.embedding_model.strip()
        else OfflineHashedEmbeddingBackend()
    )

    summary_path = out_dir / "summary.json"
    summary_all: Dict[str, Any] = {
        "meta": {
            "task": "Step7_E3_RQ2_45_LongDistractor",
            "freeze_version": freeze_info["method_version"],
            "base_model": args.base_model,
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "n_cases": len(cases),
            "arms": arms,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "arms": {},
    }
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_all["arms"].update(prev.get("arms", {}))
        except Exception:
            pass

    quota_paused = False
    t0 = time.perf_counter()

    for arm in arms:
        if quota_event.is_set():
            quota_paused = True
            break
        print(f"\n=== [E3 RQ2-45 Long] Running Arm: {arm} ===", flush=True)
        arm_file = out_dir / f"{arm}_results.json"
        results_by_id: Dict[str, Dict[str, Any]] = {}
        if arm_file.exists():
            for rec in json.loads(arm_file.read_text(encoding="utf-8")):
                if rec.get("case_id") in order_map:
                    results_by_id[rec["case_id"]] = rec
        pending = [c for c in cases if c["case_id"] not in results_by_id]
        is_replay = arm in {"llmatms_no_and_or", "llmatms_no_rollback", "llmatms_no_ledger"}
        if is_replay:
            pending = [c for c in pending if (cache_root / f"{c['case_id']}.json").exists()]
        print(f"  [resume] {len(results_by_id)}/{len(cases)} already done; pending={len(pending)}", flush=True)

        write_lock = threading.Lock()

        def _process_one(case: Dict[str, Any]) -> Dict[str, Any]:
            if quota_event.is_set():
                raise QuotaExhaustedError("Budget/quota reached.")
            llm = Step5TrackedLLM(
                model=args.base_model,
                api_key=api_key,
                base_url=args.base_url,
                quota_event=quota_event,
                budget_tracker=budget_tracker,
                channel_name=f"e3_{arm}",
            )
            jllm = Step5TrackedLLM(
                model=args.judge_model,
                api_key=api_key,
                base_url=args.base_url,
                quota_event=quota_event,
                budget_tracker=budget_tracker,
                channel_name="e3_judge",
            )
            cpath = cache_root / f"{case['case_id']}.json"
            if arm == "flat_hybrid_rag":
                rec = run_case_flat_hybrid(case, llm=llm, embedder=shared_embedder, budget=budget)
            elif arm == "user_profile":
                rec = run_case_user_profile(case, llm=llm, budget=budget)
            elif arm == "llmatms_full":
                rec = run_case_llmatms(case, llm=llm, embedder=shared_embedder, budget=budget, ablation=AblationConfig(), cache_path=cpath, save_cache=True)
            elif arm == "llmatms_no_and_or":
                rec = run_case_llmatms(case, llm=llm, embedder=shared_embedder, budget=budget, ablation=AblationConfig(disable_and_or_clauses=True), cache_path=cpath, require_cache=True)
            elif arm == "llmatms_no_rollback":
                rec = run_case_llmatms(case, llm=llm, embedder=shared_embedder, budget=budget, ablation=AblationConfig(disable_tentative_rollback=True), cache_path=cpath, require_cache=True)
            elif arm == "llmatms_no_ledger":
                rec = run_case_llmatms(case, llm=llm, embedder=shared_embedder, budget=budget, ablation=AblationConfig(disable_constraint_ledger=True), cache_path=cpath, require_cache=True)
            else:
                raise ValueError(f"Unknown arm: {arm}")
            rec["judge"] = judge_case(case, rec, judge_llm=jllm)
            rec["judge_usage"] = jllm.usage_summary()
            return rec

        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = {ex.submit(_process_one, c): c["case_id"] for c in pending}
                for fut in concurrent.futures.as_completed(futs):
                    cid = futs[fut]
                    try:
                        rec = fut.result()
                    except QuotaExhaustedError as qe:
                        quota_paused = True
                        print(f"  [QUOTA_PAUSE] {arm} {cid}: {qe}", flush=True)
                        for f in futs:
                            f.cancel()
                        continue
                    except Exception as exc:
                        if is_quota_exhausted_error(exc):
                            quota_event.set()
                            quota_paused = True
                            for f in futs:
                                f.cancel()
                            continue
                        print(f"  [ERROR] {arm} {cid}: {exc}", flush=True)
                        continue
                    with write_lock:
                        results_by_id[rec["case_id"]] = rec
                        ordered = sorted(results_by_id.values(), key=lambda r: order_map[r["case_id"]])
                        atomic_write_json(arm_file, ordered)
                        acc = 100.0 * sum(1 for r in ordered if r["judge"]["pass"]) / len(ordered)
                        print(
                            f"  [{arm}] {len(ordered)}/{len(cases)} {cid} ({rec['category']}) "
                            f"pass={int(rec['judge']['pass'])} | cum_Acc={acc:.1f}% | spent=${budget_tracker.snapshot()['spent_usd']:.2f}",
                            flush=True,
                        )

        ordered_final = sorted(results_by_id.values(), key=lambda r: order_map[r["case_id"]])
        if ordered_final:
            atomic_write_json(arm_file, ordered_final)
            by_cat: Dict[str, List[bool]] = defaultdict(list)
            for r in ordered_final:
                by_cat[r["category"]].append(bool(r["judge"]["pass"]))
            pt = sum(r["usage"]["prompt_tokens"] for r in ordered_final)
            ct = sum(r["usage"]["completion_tokens"] for r in ordered_final)
            arm_sum = {
                "n_total": len(ordered_final),
                "complete": len(ordered_final) == len(cases),
                "correct": sum(1 for r in ordered_final if r["judge"]["pass"]),
                "Overall": round(100.0 * sum(1 for r in ordered_final if r["judge"]["pass"]) / len(ordered_final), 1),
                "by_category": {
                    k: {"correct": sum(v), "total": len(v), "acc": round(100.0 * sum(v) / len(v), 1)}
                    for k, v in sorted(by_cat.items())
                },
                "total_calls": sum(r["usage"]["calls"] for r in ordered_final),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "est_base_usd": round(estimate_cost_usd(pt, ct, args.base_model), 4),
            }
            summary_all["arms"][arm] = arm_sum
            print(f"--> Summary [{arm}]: {json.dumps(arm_sum, ensure_ascii=False)}", flush=True)

        summary_all["meta"]["updated_utc"] = datetime.now(timezone.utc).isoformat()
        summary_all["budget_snapshot"] = budget_tracker.snapshot()
        atomic_write_json(summary_path, summary_all)
        if quota_paused:
            break

    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)
    print(f"\n[E3 COMPLETE] elapsed={(time.perf_counter()-t0)/60:.1f}m summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
