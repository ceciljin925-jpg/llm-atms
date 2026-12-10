"""Step 5 Plan S1 Confirmation Runner for LongMemEval-S Holdout (N=140 = 7 strata x 20).

Strict Academic & Operational Safeguards:
  1. Cryptographically verifies data/freeze_manifest_v41_frozen.json at startup.
  2. Verifies every question_id is strictly inside holdout_ids.json & holdout_s1_140_manifest.json
     and has 0 overlap with development_ids.json (remaining 289 holdout questions strictly sealed).
  3. Exact equal readout budget (1,800 tokens) and verbatim official LongMemEval get_anscheck_prompt.
  4. Dual-channel API routing:
       - Base LLM (gpt-5.4-mini) -> direct OpenAI (OPENAI_PRO_API_KEY)
       - Embedding (all-minilm-l6-v2) & Primary Judge (gemini-3.1-flash-lite) -> OpenRouter (OPENROUTER_API_KEY)
  5. Crash-safe atomic per-question checkpointing + persistent SQLite embedding cache + Layer 2 Extraction Cache
     replay for llmatms_no_ledger + graceful exit code 42 on hard quota exhaustion.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.baselines import FlatHybridRAGBaseline, RecentSessionSummaryBaseline
from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig
from llm_atms.llm_client import EmbeddingBackend, OfflineHashedEmbeddingBackend
from llm_atms.pipeline import LLMATMSPipeline
from scripts.run_longmemeval_dev_eval import (
    get_official_longmemeval_judge_prompt,
    parse_yes_no,
    summarize_lme_arm,
)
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


def run_arm_flat_hybrid_rag_lme(
    item: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    baseline = FlatHybridRAGBaseline(embedder=embedder, budget=budget)
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    for idx, sess in enumerate(sessions):
        ts = str(dates[idx]) if idx < len(dates) else ""
        baseline.ingest_session(session=sess, session_id=f"s_{idx:03d}", session_index=idx, timestamp=ts)

    q_text = str(item.get("question", ""))
    q_date = str(item.get("question_date", ""))
    ctx = baseline.build_context(q_text)
    ans = llm.complete_text(
        system_prompt=(
            "You are a careful personal AI assistant. Answer the user's question directly and concisely "
            "using the retrieved conversation evidence. Pay close attention to dates, numbers, and newer updates. "
            "If the retrieved evidence does NOT contain the specific information requested, do NOT guess or fabricate — "
            "clearly state that you do not have that information in your memory."
        ),
        user_prompt=f"Current Date: {q_date}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q_text}",
        tag="lme_flat_hybrid",
    )
    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "abstention": str(item["question_id"]).endswith("_abs"),
        "question": q_text,
        "question_date": q_date,
        "hypothesis": ans,
        "usage": llm.usage_summary(),
        "trace": {
            "estimated_tokens_total": ctx["estimated_tokens_total"],
            "retrieved_count": ctx["retrieved_count"],
        },
    }


def run_arm_recent_summary_lme(
    item: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    baseline = RecentSessionSummaryBaseline(budget=budget)
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    for idx, sess in enumerate(sessions):
        ts = str(dates[idx]) if idx < len(dates) else ""
        baseline.ingest_session(session=sess, session_id=f"s_{idx:03d}", session_index=idx, timestamp=ts)

    q_text = str(item.get("question", ""))
    q_date = str(item.get("question_date", ""))
    ctx = baseline.build_context(q_text)
    ans = llm.complete_text(
        system_prompt=(
            "You are a careful personal AI assistant. Answer the user's question directly and concisely "
            "using the provided recent and retrieved past turns. If the information is not present, state clearly "
            "that you do not have that information in your memory."
        ),
        user_prompt=f"Current Date: {q_date}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q_text}",
        tag="lme_recent_summary",
    )
    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "abstention": str(item["question_id"]).endswith("_abs"),
        "question": q_text,
        "question_date": q_date,
        "hypothesis": ans,
        "usage": llm.usage_summary(),
        "trace": {"estimated_tokens_total": ctx["estimated_tokens_total"]},
    }


def run_arm_llmatms_lme(
    item: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
    ablation: AblationConfig,
    extraction_cache_path: Optional[Path] = None,
    save_extraction_cache: bool = False,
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
    loaded_cache = None
    if extraction_cache_path is not None and extraction_cache_path.exists():
        loaded_cache = json.loads(extraction_cache_path.read_text(encoding="utf-8"))
    elif require_cache:
        raise FileNotFoundError(f"Missing required extraction cache for ablation replay: {extraction_cache_path}")

    out = pipe.run_longmemeval_sample(item, extraction_cache=loaded_cache)
    if save_extraction_cache and extraction_cache_path is not None and loaded_cache is None:
        atomic_write_json(extraction_cache_path, pipe.export_extraction_cache(), indent=None)
    out["usage"] = llm.usage_summary()
    return out


def judge_lme_sample(
    item: Dict[str, Any],
    record: Dict[str, Any],
    *,
    judge_llm: Step5TrackedLLM,
) -> Dict[str, Any]:
    abst = str(item["question_id"]).endswith("_abs")
    prompt = get_official_longmemeval_judge_prompt(
        task=str(item["question_type"]),
        question=str(item["question"]),
        answer=str(item["answer"]),
        response=str(record["hypothesis"]),
        abstention=abst,
    )
    raw = judge_llm.complete_text(
        system_prompt="You are a strict, impartial evaluator. Follow the rubric exactly and answer yes or no only.",
        user_prompt=prompt,
        tag=f"lme_judge_{item['question_id'][:10]}",
    )
    return {
        "pass": parse_yes_no(raw),
        "raw_judge_output": raw.strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 5 Plan S1 confirmation evaluation on LongMemEval-S Holdout.")
    parser.add_argument("--data-json", type=str, default="data/LongMemEval/holdout_s1_140.json")
    parser.add_argument("--s1-manifest", type=str, default="data/LongMemEval/holdout_s1_140_manifest.json")
    parser.add_argument("--dev-ids-json", type=str, default="data/LongMemEval/development_ids.json")
    parser.add_argument("--holdout-ids-json", type=str, default="data/LongMemEval/holdout_ids.json")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--emb-cache-db", type=str, default="")
    parser.add_argument("--arms", type=str, default="flat_hybrid_rag,recent_session_summary,llmatms_full,llmatms_no_ledger")
    parser.add_argument("--base-model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--base-api-key-env", type=str, default="OPENAI_PRO_API_KEY")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--aux-base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--aux-api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-budget-usd", type=float, default=0.0)
    args = parser.parse_args()

    # 1. Hard cryptographic freeze check
    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {json.dumps(freeze_info, ensure_ascii=False)}", flush=True)

    base_api_key = os.environ.get(args.base_api_key_env, "").strip()
    aux_api_key = os.environ.get(args.aux_api_key_env, "").strip()
    if not base_api_key:
        raise RuntimeError(f"Base API key env var {args.base_api_key_env} is empty or unset.")
    if not aux_api_key:
        raise RuntimeError(f"Aux API key env var {args.aux_api_key_env} is empty or unset.")

    # 2. Strict holdout manifest & zero-overlap guard
    dev_ids = set(json.loads((ROOT / args.dev_ids_json).read_text(encoding="utf-8"))["question_ids"])
    holdout_ids = set(json.loads((ROOT / args.holdout_ids_json).read_text(encoding="utf-8"))["question_ids"])
    s1 = json.loads((ROOT / args.s1_manifest).read_text(encoding="utf-8"))
    if dev_ids & holdout_ids:
        raise RuntimeError("ISOLATION BREACH: dev_ids and holdout_ids overlap!")

    selected_qids: List[str] = list(s1["question_ids"])
    for qid in selected_qids:
        if qid in dev_ids or qid not in holdout_ids:
            raise RuntimeError(f"ISOLATION BREACH: qid={qid} is not strictly inside holdout_ids!")

    raw_items = json.loads((ROOT / args.data_json).read_text(encoding="utf-8"))
    by_qid = {str(x["question_id"]): x for x in raw_items}
    selected_items = [by_qid[qid] for qid in selected_qids]
    order_map = {qid: i for i, qid in enumerate(selected_qids)}
    print(
        f"[LongMemEval S1] Loaded {len(selected_items)} Holdout questions "
        f"({s1['counts']['n_source_clusters']} source clusters, workers={args.workers})",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir) if args.cache_dir.strip() else (out_dir / ".extraction_cache")
    if not cache_root.is_absolute():
        cache_root = ROOT / cache_root
    emb_db = Path(args.emb_cache_db) if args.emb_cache_db.strip() else (out_dir / ".emb_cache.sqlite")
    if not emb_db.is_absolute():
        emb_db = ROOT / emb_db

    budget = LLMATMSConfig().budget
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    base_quota_event = threading.Event()
    aux_quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=args.max_budget_usd if args.max_budget_usd > 0 else None)
    shared_embedder: EmbeddingBackend = (
        CachedOpenRouterEmbedder(
            model=args.embedding_model,
            api_key=aux_api_key,
            base_url=args.aux_base_url,
            cache_db_path=emb_db,
            quota_event=aux_quota_event,
        )
        if args.embedding_model.strip()
        else OfflineHashedEmbeddingBackend()
    )

    summary_path = out_dir / "summary.json"
    summary_all: Dict[str, Any] = {
        "meta": {
            "plan": s1.get("plan", "Step5_Plan_S1_LongMemEval"),
            "freeze_version": freeze_info["method_version"],
            "s1_manifest_sha256": s1.get("b3_70_ids_sha256") or s1.get("s1_140_ids_sha256", ""),
            "base_model": args.base_model,
            "base_url": args.base_url,
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "aux_base_url": args.aux_base_url,
            "n_questions_target": len(selected_items),
            "n_source_clusters": s1["counts"]["n_source_clusters"],
            "arms": arms,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "status": "RUNNING",
        "arms": {},
    }
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_all["arms"].update(prev.get("arms", {}))
        except Exception:
            pass

    quota_paused = False
    t_run_start = time.perf_counter()

    for arm in arms:
        if base_quota_event.is_set() or aux_quota_event.is_set():
            quota_paused = True
            break

        print(f"\n=== [LongMemEval S1] Running Arm: {arm} (target={len(selected_items)}) ===", flush=True)
        arm_file = out_dir / f"{arm}_results.json"
        results_by_qid: Dict[str, Dict[str, Any]] = {}
        if arm_file.exists():
            for rec in json.loads(arm_file.read_text(encoding="utf-8")):
                if rec.get("question_id") in order_map:
                    results_by_qid[rec["question_id"]] = rec
        print(f"  [resume] {len(results_by_qid)}/{len(selected_items)} already checkpointed for {arm}", flush=True)

        pending_items = [it for it in selected_items if it["question_id"] not in results_by_qid]
        if arm == "llmatms_no_ledger":
            ready_items = [it for it in pending_items if (cache_root / f"{it['question_id']}.json").exists()]
            if len(ready_items) < len(pending_items):
                print(
                    f"  [replay-guard] {len(ready_items)}/{len(pending_items)} pending items have extraction cache; "
                    f"skipping uncached items so ablation never incurs write calls.",
                    flush=True,
                )
            pending_items = ready_items

        write_lock = threading.Lock()
        errors_in_arm: List[Tuple[str, str]] = []

        def _process_one(item: Dict[str, Any]) -> Dict[str, Any]:
            if base_quota_event.is_set() or aux_quota_event.is_set():
                raise QuotaExhaustedError("Skipped item: quota already exhausted.")
            qid = item["question_id"]
            llm = Step5TrackedLLM(
                model=args.base_model,
                api_key=base_api_key,
                base_url=args.base_url,
                quota_event=base_quota_event,
                budget_tracker=budget_tracker,
                channel_name="base_llm",
            )
            judge_llm = Step5TrackedLLM(
                model=args.judge_model,
                api_key=aux_api_key,
                base_url=args.aux_base_url,
                quota_event=aux_quota_event,
                budget_tracker=budget_tracker,
                channel_name="openrouter_judge",
            )
            cache_path = cache_root / f"{qid}.json"
            if arm == "flat_hybrid_rag":
                rec = run_arm_flat_hybrid_rag_lme(item, llm=llm, embedder=shared_embedder, budget=budget)
            elif arm == "recent_session_summary":
                rec = run_arm_recent_summary_lme(item, llm=llm, budget=budget)
            elif arm == "llmatms_full":
                rec = run_arm_llmatms_lme(
                    item,
                    llm=llm,
                    embedder=shared_embedder,
                    budget=budget,
                    ablation=AblationConfig(),
                    extraction_cache_path=cache_path,
                    save_extraction_cache=True,
                )
            elif arm == "llmatms_no_ledger":
                rec = run_arm_llmatms_lme(
                    item,
                    llm=llm,
                    embedder=shared_embedder,
                    budget=budget,
                    ablation=AblationConfig(disable_constraint_ledger=True),
                    extraction_cache_path=cache_path,
                    require_cache=True,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")

            rec["judge"] = judge_lme_sample(item, rec, judge_llm=judge_llm)
            rec["judge_usage"] = judge_llm.usage_summary()
            return rec

        if pending_items:
            max_workers = max(1, args.workers)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                fut_to_qid = {ex.submit(_process_one, it): it["question_id"] for it in pending_items}
                for fut in concurrent.futures.as_completed(fut_to_qid):
                    qid = fut_to_qid[fut]
                    try:
                        rec = fut.result()
                    except QuotaExhaustedError as qe:
                        quota_paused = True
                        print(f"  [QUOTA_PAUSE] {arm} qid={qid}: {qe}", flush=True)
                        for other_fut in fut_to_qid:
                            other_fut.cancel()
                        continue
                    except Exception as exc:
                        if is_quota_exhausted_error(exc):
                            base_quota_event.set()
                            quota_paused = True
                            print(f"  [QUOTA_PAUSE] {arm} qid={qid}: {exc}", flush=True)
                            for other_fut in fut_to_qid:
                                other_fut.cancel()
                            continue
                        errors_in_arm.append((qid, str(exc)))
                        print(f"  [ERROR] {arm} qid={qid}: {exc}", flush=True)
                        continue

                    with write_lock:
                        results_by_qid[rec["question_id"]] = rec
                        ordered_now = sorted(results_by_qid.values(), key=lambda r: order_map.get(r["question_id"], 9999))
                        atomic_write_json(arm_file, ordered_now)
                        st_now = summarize_lme_arm(ordered_now)
                        pro_usd = estimate_cost_usd(st_now["prompt_tokens"], st_now["completion_tokens"], args.base_model)
                        st_lbl = "abstention" if rec.get("abstention") else rec["question_type"]
                        print(
                            f"  [{arm}] {len(ordered_now)}/{len(selected_items)} qid={rec['question_id']} ({st_lbl}) "
                            f"pass={int(rec['judge']['pass'])} | cum_Acc={st_now['Overall']:.1f}% "
                            f"| cum_Pro~${pro_usd:.2f} | elapsed={(time.perf_counter()-t_run_start)/60:.1f}m",
                            flush=True,
                        )

        ordered_final = sorted(results_by_qid.values(), key=lambda r: order_map.get(r["question_id"], 9999))
        if ordered_final:
            atomic_write_json(arm_file, ordered_final)
            arm_summary = summarize_lme_arm(ordered_final)
            arm_summary["n_target"] = len(selected_items)
            arm_summary["complete"] = len(ordered_final) == len(selected_items)
            arm_summary["est_base_usd"] = round(
                estimate_cost_usd(arm_summary["prompt_tokens"], arm_summary["completion_tokens"], args.base_model), 4
            )
            j_pt = sum(r.get("judge_usage", {}).get("prompt_tokens", 0) for r in ordered_final)
            j_ct = sum(r.get("judge_usage", {}).get("completion_tokens", 0) for r in ordered_final)
            arm_summary["judge_prompt_tokens"] = j_pt
            arm_summary["judge_completion_tokens"] = j_ct
            arm_summary["est_judge_usd"] = round(estimate_cost_usd(j_pt, j_ct, args.judge_model), 4)
            arm_summary["errors_count"] = len(errors_in_arm)
            summary_all["arms"][arm] = arm_summary
            print(f"--> Summary [{arm}] ({len(ordered_final)}/{len(selected_items)}): {json.dumps(arm_summary, ensure_ascii=False)}", flush=True)

        summary_all["meta"]["updated_utc"] = datetime.now(timezone.utc).isoformat()
        summary_all["status"] = "PAUSED_QUOTA_EXHAUSTED" if quota_paused else "RUNNING"
        atomic_write_json(summary_path, summary_all)

        if quota_paused:
            break

    all_complete = all(
        summary_all["arms"].get(a, {}).get("n_total", 0) == len(selected_items) for a in arms
    )
    if quota_paused:
        summary_all["status"] = "PAUSED_QUOTA_EXHAUSTED"
        summary_all["quota_channel"] = "openai_pro" if base_quota_event.is_set() else "openrouter_aux"
        atomic_write_json(summary_path, summary_all)
        print(f"\n[PAUSED_QUOTA_EXHAUSTED] Checkpoints safely flushed to {out_dir}. Exit code {EXIT_CODE_QUOTA_PAUSED}.", flush=True)
        sys.exit(EXIT_CODE_QUOTA_PAUSED)

    summary_all["status"] = "COMPLETE" if all_complete else "PARTIAL_WITH_ERRORS"
    summary_all["meta"]["updated_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(summary_path, summary_all)
    print(f"\n[LongMemEval S1 DONE] status={summary_all['status']} summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
