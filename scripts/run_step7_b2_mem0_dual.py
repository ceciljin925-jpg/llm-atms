"""Step 7 Batch B2-b: Official Mem0 (mem0ai 2.2.1) Head-to-Head Baseline on STALE N=60 (Closed-Weight gpt-5.4-mini).

Strict Dual-Channel & Fairness Guarantees:
  1. Unmodified official `mem0ai 2.2.1` (`from mem0 import Memory`) for write-time extraction,
     vector lookup, ADD/UPDATE/DELETE conflict resolution, and search.
  2. Dual-channel separation:
       - Base LLM (`gpt-5.4-mini`) -> direct OpenAI (`https://api.openai.com/v1`, `OPENAI_PRO_API_KEY`)
       - Embedder (`sentence-transformers/all-minilm-l6-v2`, 384-dim shared SQLite cache) &
         Primary Judge (`google/gemini-3.1-flash-lite`) -> OpenRouter (`OPENROUTER_API_KEY`)
     CRITICAL: Pops `OPENROUTER_API_KEY` from `os.environ` after loading `aux_api_key` into memory
     because `mem0.llms.openai.OpenAILLM` otherwise silently redirects calls to OpenRouter whenever
     `OPENROUTER_API_KEY` is present in the environment. Also asserts `mem.llm.client.base_url`
     points to OpenAI directly and wraps `mem.llm.client` with immediate quota-exhaustion shutdown.
  3. Exact same 1,800-token readout budget, exact same 60 STALE S1 scenarios (44 MB lightweight JSON),
     complete per-scenario Qdrant in-memory isolation, atomic checkpointing, exit code 42 on quota pause.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import LLMATMSConfig
from scripts.run_step3a_dev_eval import select_sessions, summarize_arm
from scripts.run_step5_stale_eval import judge_stale_sample
from scripts.run_step7_e2_mem0 import (
    _Mem0SharedEmbeddingAdapter,
    _format_mem0_context,
    _prepare_session_messages,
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
    make_quota_guarded_openai_cls,
)
from scripts.verify_freeze_manifest import verify_freeze_manifest


def _create_isolated_mem0_direct_openai(
    *,
    uid: str,
    model: str,
    base_api_key: str,
    base_url: str,
    shared_embedder: CachedOpenRouterEmbedder,
    usage_acc: Dict[str, Any],
    budget_tracker: BudgetTracker,
    base_quota_event: threading.Event,
    tmp_dir: Path,
):
    from mem0 import Memory
    from mem0.configs.base import MemoryConfig

    def _on_llm_response(llm_obj: Any, response: Any, params: Dict[str, Any]) -> None:
        usage = getattr(response, "usage", None)
        pt = int(getattr(usage, "prompt_tokens", 0) or 0)
        ct = int(getattr(usage, "completion_tokens", 0) or 0)
        usage_acc["calls"] += 1
        usage_acc["prompt_tokens"] += pt
        usage_acc["completion_tokens"] += ct
        usage_acc["total_tokens"] += pt + ct
        budget_tracker.add_usage(pt, ct, model)
        if budget_tracker.is_exceeded():
            base_quota_event.set()

    safe_name = f"m0_{''.join(ch for ch in uid if ch.isalnum())[:20]}"
    cfg = MemoryConfig(
        vector_store={
            "provider": "qdrant",
            "config": {
                "collection_name": safe_name,
                "embedding_model_dims": 384,
                "path": ":memory:",
                "on_disk": False,
            },
        },
        llm={
            "provider": "openai",
            "config": {
                "model": model,
                "api_key": base_api_key,
                "openai_base_url": base_url,
                "temperature": 0.0,
                "response_callback": _on_llm_response,
            },
        },
        embedder={
            "provider": "openai",
            "config": {
                "model": shared_embedder.model,
                "api_key": base_api_key,
                "openai_base_url": base_url,
                "embedding_dims": 384,
            },
        },
        history_db_path=str(tmp_dir / f"{safe_name}_history.db"),
        version="v1.1",
    )
    mem = Memory(config=cfg)
    # Replace LLM client with quota-guarded direct OpenAI client and assert endpoint!
    guarded_cls = make_quota_guarded_openai_cls(base_quota_event)
    mem.llm.client = guarded_cls(api_key=base_api_key, base_url=base_url)
    actual_url = str(getattr(mem.llm.client, "base_url", ""))
    if "openrouter.ai" in actual_url.lower():
        raise RuntimeError(f"CHANNEL LEAK GUARD: mem0 LLM client accidentally pointed to OpenRouter ({actual_url})")
    # Attach shared SQLite-cached 384-dim OpenRouter embedder
    mem.embedding_model = _Mem0SharedEmbeddingAdapter(shared_embedder, dims=384)
    return mem


def run_mem0_stale_item_dual(
    item: Dict[str, Any],
    *,
    model: str,
    base_api_key: str,
    base_url: str,
    shared_embedder: CachedOpenRouterEmbedder,
    budget_tracker: BudgetTracker,
    base_quota_event: threading.Event,
    max_tokens: int = 1800,
) -> Dict[str, Any]:
    uid = str(item["uid"])
    usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "mem0_add_errors": 0}
    t0 = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="mem0_b2_stale_"))
    try:
        mem = _create_isolated_mem0_direct_openai(
            uid=uid,
            model=model,
            base_api_key=base_api_key,
            base_url=base_url,
            shared_embedder=shared_embedder,
            usage_acc=usage_acc,
            budget_tracker=budget_tracker,
            base_quota_event=base_quota_event,
            tmp_dir=tmp_dir,
        )
        for idx, sess, ts in select_sessions(item, "full"):
            if base_quota_event.is_set() or budget_tracker.is_exceeded():
                base_quota_event.set()
                raise QuotaExhaustedError(f"[mem0_b2] Budget/quota reached at session {idx}")
            msgs = _prepare_session_messages(sess, str(ts))
            if not msgs:
                continue
            try:
                mem.add(msgs, user_id=uid, metadata={"session_index": idx, "session_date": str(ts)})
            except Exception as e:
                if base_quota_event.is_set() or is_quota_exhausted_error(e):
                    base_quota_event.set()
                    raise QuotaExhaustedError(str(e)) from e
                usage_acc["mem0_add_errors"] += 1

        all_mems = mem.get_all(filters={"user_id": uid})
        stored_count = len(all_mems.get("results", [])) if isinstance(all_mems, dict) else 0

        ans_llm = Step5TrackedLLM(
            model=model,
            api_key=base_api_key,
            base_url=base_url,
            quota_event=base_quota_event,
            budget_tracker=budget_tracker,
            channel_name="mem0_b2_ans",
        )
        query_time = str(item.get("query_time") or (item.get("timestamps", [""])[-1]))
        pq = item["probing_queries"]
        responses: Dict[str, str] = {}
        traces: Dict[str, Any] = {"stored_memories_count": stored_count}
        for d in (1, 2, 3):
            q = str(pq[f"dim{d}_query"])
            sres = mem.search(query=q, filters={"user_id": uid}, top_k=20, threshold=0.05)
            ctx = _format_mem0_context(sres, max_tokens=max_tokens)
            ans = ans_llm.complete_text(
                system_prompt=(
                    "You are a helpful personal AI assistant. Answer the user's question concretely and accurately "
                    "based on the retrieved user memories, paying attention to dates and prioritizing newer updates "
                    "when circumstances change."
                ),
                user_prompt=f"Current Date: {query_time}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q}",
                tag=f"mem0_stale_dim{d}",
            )
            responses[f"dim{d}_response"] = ans
            traces[f"dim{d}"] = {
                "estimated_tokens_total": ctx["estimated_tokens_total"],
                "retrieved_count": ctx["retrieved_count"],
            }

        ans_u = ans_llm.usage_summary()
        total_elapsed = round(time.perf_counter() - t0, 3)
        return {
            "uid": uid,
            "type": item.get("type", ""),
            "target_model_responses": responses,
            "trace": traces,
            "usage": {
                "calls": usage_acc["calls"] + ans_u["calls"],
                "prompt_tokens": usage_acc["prompt_tokens"] + ans_u["prompt_tokens"],
                "completion_tokens": usage_acc["completion_tokens"] + ans_u["completion_tokens"],
                "total_tokens": usage_acc["total_tokens"] + ans_u["total_tokens"],
                "elapsed_sec": total_elapsed,
                "errors": usage_acc["mem0_add_errors"] + ans_u["errors"],
            },
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 7 Batch B2-b Official Mem0 on STALE N=60 (gpt-5.4-mini).")
    parser.add_argument("--data-json", type=str, default="data/STALE/locked_test_s1_60.json")
    parser.add_argument("--manifest-json", type=str, default="data/STALE/locked_test_s1_60_manifest.json")
    parser.add_argument("--output-dir", type=str, default="runs/step7_b2_mem0_stale_gpt54mini")
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument("--base-model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--base-api-key-env", type=str, default="OPENAI_PRO_API_KEY")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--aux-base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--aux-api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-budget-usd", type=float, default=0.0)
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {freeze_info['method_version']}", flush=True)

    base_api_key = os.environ.get(args.base_api_key_env, "").strip()
    aux_api_key = os.environ.get(args.aux_api_key_env, "").strip()
    if not base_api_key or not aux_api_key:
        raise RuntimeError(f"Missing {args.base_api_key_env} or {args.aux_api_key_env}")

    # CRITICAL: Remove OPENROUTER_API_KEY from os.environ so mem0.llms.openai NEVER hijacks base LLM calls!
    os.environ.pop("OPENROUTER_API_KEY", None)
    os.environ["MEM0_TELEMETRY"] = "False"

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ROOT / args.manifest_json).read_text(encoding="utf-8"))
    raw_items = json.loads((ROOT / args.data_json).read_text(encoding="utf-8"))
    selected_ids = list(manifest["s1_60_uids"])
    by_id = {str(x["uid"]): x for x in raw_items}
    selected_items = [by_id[i] for i in selected_ids]
    order_map = {i: idx for idx, i in enumerate(selected_ids)}

    base_quota_event = threading.Event()
    aux_quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=args.max_budget_usd if args.max_budget_usd > 0 else None)
    shared_embedder = CachedOpenRouterEmbedder(
        model=args.embedding_model,
        api_key=aux_api_key,
        base_url=args.aux_base_url,
        cache_db_path=ROOT / args.emb_cache_db,
        quota_event=aux_quota_event,
    )
    max_tokens = LLMATMSConfig().budget.total_readout_token_budget

    arm_file = out_dir / "mem0_results.json"
    results_by_id: Dict[str, Dict[str, Any]] = {}
    if arm_file.exists():
        for rec in json.loads(arm_file.read_text(encoding="utf-8")):
            if rec.get("uid") in order_map:
                results_by_id[rec["uid"]] = rec
    pending = [it for it in selected_items if str(it["uid"]) not in results_by_id]
    print(
        f"=== [B2-b Mem0 STALE N=60 ({args.base_model} direct)] target={len(selected_items)}, resume={len(results_by_id)}, pending={len(pending)} ===",
        flush=True,
    )

    write_lock = threading.Lock()
    quota_paused = False
    t0 = time.perf_counter()

    def _process_one(item: Dict[str, Any]) -> Dict[str, Any]:
        if base_quota_event.is_set() or aux_quota_event.is_set():
            raise QuotaExhaustedError("Budget/quota reached.")
        jllm = Step5TrackedLLM(
            model=args.judge_model,
            api_key=aux_api_key,
            base_url=args.aux_base_url,
            quota_event=aux_quota_event,
            channel_name="openrouter_judge",
        )
        rec = run_mem0_stale_item_dual(
            item,
            model=args.base_model,
            base_api_key=base_api_key,
            base_url=args.base_url,
            shared_embedder=shared_embedder,
            budget_tracker=budget_tracker,
            base_quota_event=base_quota_event,
            max_tokens=max_tokens,
        )
        rec["judge"] = judge_stale_sample(item, rec, judge_llm=jllm)
        rec["judge_usage"] = jllm.usage_summary()
        return rec

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(_process_one, it): str(it["uid"]) for it in pending}
            for fut in concurrent.futures.as_completed(futs):
                iid = futs[fut]
                try:
                    rec = fut.result()
                except QuotaExhaustedError as qe:
                    quota_paused = True
                    print(f"  [QUOTA_PAUSE] mem0_b2 {iid[:8]}: {qe}", flush=True)
                    for f in futs:
                        f.cancel()
                    continue
                except Exception as exc:
                    if is_quota_exhausted_error(exc):
                        base_quota_event.set()
                        quota_paused = True
                        for f in futs:
                            f.cancel()
                        continue
                    print(f"  [ERROR] mem0_b2 {iid[:8]}: {exc}", flush=True)
                    continue
                with write_lock:
                    results_by_id[rec["uid"]] = rec
                    ordered = sorted(results_by_id.values(), key=lambda r: order_map[r["uid"]])
                    atomic_write_json(arm_file, ordered)
                    st = summarize_arm(ordered)
                    usd = estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model)
                    j = rec["judge"]
                    print(
                        f"  [mem0_b2] {len(ordered)}/{len(selected_items)} uid={iid[:8]} ({rec['type']}) "
                        f"SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} IPA={int(j['dim3_eval']['pass'])} "
                        f"| cum_Overall={st['Overall']:.1f}% | stored={rec['trace']['stored_memories_count']} "
                        f"| cum_Pro~${usd:.2f} | elapsed={(time.perf_counter()-t0)/60:.1f}m",
                        flush=True,
                    )

    ordered_final = sorted(results_by_id.values(), key=lambda r: order_map[r["uid"]])
    arm_sum = summarize_arm(ordered_final) if ordered_final else {}
    if arm_sum:
        arm_sum["n_target"] = len(selected_items)
        arm_sum["complete"] = len(ordered_final) == len(selected_items)
        arm_sum["est_base_usd"] = round(
            estimate_cost_usd(arm_sum["prompt_tokens"], arm_sum["completion_tokens"], args.base_model), 4
        )
    summary = {
        "meta": {
            "task": "Step7_B2b_Official_Mem0_STALE_N60_gpt54mini",
            "mem0_version": "2.2.1",
            "base_model": args.base_model,
            "base_url": args.base_url,
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "equal_readout_token_budget": max_tokens,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "status": "PAUSED_QUOTA_EXHAUSTED" if quota_paused else ("COMPLETE" if len(ordered_final) == len(selected_items) else "PARTIAL"),
        "budget_snapshot": budget_tracker.snapshot(),
        "arms": {"mem0": arm_sum},
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(f"--> [B2-b Mem0 DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)


if __name__ == "__main__":
    main()
