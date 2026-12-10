"""Step 7 E2: Official Mem0 (mem0ai 2.2.1) Head-to-Head Baseline Runner on STALE N=60 & LongMemEval-S N=140.

Fairness & Academic Integrity Guarantees:
  1. Uses the OFFICIAL `mem0ai` Python package (`from mem0 import Memory`) unmodified for write-time
     fact extraction, vector similarity lookup, ADD/UPDATE/DELETE conflict resolution, and search.
  2. Exact same open-weight base LLM (`qwen/qwen3-235b-a22b-2507` via OpenRouter), exact same embedding
     model (`sentence-transformers/all-minilm-l6-v2`, 384-dim, sharing the 344 MB SQLite cache),
     exact same 1,800-token readout budget, and exact same official STALE & LongMemEval judges.
  3. Complete per-scenario isolation: fresh in-memory Qdrant collection + temporary SQLite history DB
     per scenario/question (zero cross-sample leakage, thread-safe under concurrency).
  4. Full token & latency accounting via Mem0's official `response_callback` hook + BudgetTracker hard cap
     + atomic per-item checkpointing for zero-waste resume.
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
from llm_atms.layer4_readout import estimate_tokens
from scripts.run_longmemeval_dev_eval import summarize_lme_arm
from scripts.run_step3a_dev_eval import select_sessions, summarize_arm
from scripts.run_step5_lme_eval import judge_lme_sample
from scripts.run_step5_stale_eval import judge_stale_sample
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


class _Mem0SharedEmbeddingAdapter:
    """Drop-in EmbeddingBase adapter bridging official mem0.Memory to CachedOpenRouterEmbedder (384-dim)."""

    def __init__(self, shared_embedder: CachedOpenRouterEmbedder, dims: int = 384) -> None:
        from mem0.configs.embeddings.base import BaseEmbedderConfig

        self._emb = shared_embedder
        self.config = BaseEmbedderConfig(model=shared_embedder.model, embedding_dims=dims)

    def embed(self, text: str, memory_action: Optional[str] = None) -> List[float]:
        return self._emb.embed(str(text or "").replace("\n", " "))

    def embed_batch(self, texts: Sequence[str], memory_action: Optional[str] = None) -> List[List[float]]:
        cleaned = [str(t or "").replace("\n", " ") for t in texts]
        return self._emb.embed_batch(cleaned)


def _format_mem0_context(search_res: Any, *, max_tokens: int = 1800, chars_per_token: float = 4.0) -> Dict[str, Any]:
    items = search_res.get("results", []) if isinstance(search_res, dict) else (search_res if isinstance(search_res, list) else [])
    lines: List[str] = []
    used = 0
    header = "### [MEM0 RETRIEVED MEMORIES]"
    used += estimate_tokens(header, chars_per_token)
    for row in items:
        if not isinstance(row, dict):
            continue
        mem_txt = str(row.get("memory", "")).strip()
        if not mem_txt:
            continue
        meta = row.get("metadata") or {}
        sdate = str(meta.get("session_date") or row.get("updated_at") or row.get("created_at") or "")[:19]
        score = row.get("score")
        score_s = f" | score={float(score):.3f}" if isinstance(score, (int, float)) else ""
        date_s = f"{sdate} | " if sdate else ""
        line = f"- [{date_s}mem{score_s}] {mem_txt}"
        cost = estimate_tokens(line, chars_per_token)
        if used + cost <= max_tokens:
            lines.append(line)
            used += cost
        else:
            break
    rendered = f"{header}\n" + "\n".join(lines) if lines else "(No relevant memories retrieved.)"
    return {
        "rendered_prompt_context": rendered,
        "retrieved_count": len(lines),
        "estimated_tokens_total": estimate_tokens(rendered, chars_per_token),
    }


def _create_isolated_mem0(
    *,
    uid: str,
    model: str,
    api_key: str,
    base_url: str,
    shared_embedder: CachedOpenRouterEmbedder,
    usage_acc: Dict[str, Any],
    budget_tracker: BudgetTracker,
    quota_event: threading.Event,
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
            quota_event.set()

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
                "api_key": api_key,
                "openai_base_url": base_url,
                "temperature": 0.0,
                "response_callback": _on_llm_response,
            },
        },
        embedder={
            "provider": "openai",
            "config": {
                "model": shared_embedder.model,
                "api_key": api_key,
                "openai_base_url": base_url,
                "embedding_dims": 384,
            },
        },
        history_db_path=str(tmp_dir / f"{safe_name}_history.db"),
        version="v1.1",
    )
    mem = Memory(config=cfg)
    # Attach shared SQLite-cached 384-dim OpenRouter embedder
    mem.embedding_model = _Mem0SharedEmbeddingAdapter(shared_embedder, dims=384)
    return mem


def _prepare_session_messages(session: Sequence[Dict[str, str]], timestamp: str) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    first_user = True
    for turn in session:
        role = str(turn.get("role", "user")).strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        if first_user and role == "user" and timestamp:
            content = f"[Session Date: {timestamp}] {content}"
            first_user = False
        msgs.append({"role": role, "content": content})
    return msgs


def run_mem0_stale_item(
    item: Dict[str, Any],
    *,
    model: str,
    api_key: str,
    base_url: str,
    shared_embedder: CachedOpenRouterEmbedder,
    budget_tracker: BudgetTracker,
    quota_event: threading.Event,
    max_tokens: int = 1800,
) -> Dict[str, Any]:
    uid = str(item["uid"])
    usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "mem0_add_errors": 0}
    t0 = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="mem0_stale_"))
    try:
        mem = _create_isolated_mem0(
            uid=uid,
            model=model,
            api_key=api_key,
            base_url=base_url,
            shared_embedder=shared_embedder,
            usage_acc=usage_acc,
            budget_tracker=budget_tracker,
            quota_event=quota_event,
            tmp_dir=tmp_dir,
        )
        for idx, sess, ts in select_sessions(item, "full"):
            if quota_event.is_set() or budget_tracker.is_exceeded():
                quota_event.set()
                raise QuotaExhaustedError(f"[mem0_stale] Budget/quota reached at session {idx}")
            msgs = _prepare_session_messages(sess, str(ts))
            if not msgs:
                continue
            try:
                mem.add(msgs, user_id=uid, metadata={"session_index": idx, "session_date": str(ts)})
            except Exception as e:
                if is_quota_exhausted_error(e):
                    quota_event.set()
                    raise QuotaExhaustedError(str(e)) from e
                usage_acc["mem0_add_errors"] += 1

        all_mems = mem.get_all(filters={"user_id": uid})
        stored_count = len(all_mems.get("results", [])) if isinstance(all_mems, dict) else 0

        ans_llm = Step5TrackedLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            quota_event=quota_event,
            budget_tracker=budget_tracker,
            channel_name="mem0_stale_ans",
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


def run_mem0_lme_item(
    item: Dict[str, Any],
    *,
    model: str,
    api_key: str,
    base_url: str,
    shared_embedder: CachedOpenRouterEmbedder,
    budget_tracker: BudgetTracker,
    quota_event: threading.Event,
    max_tokens: int = 1800,
) -> Dict[str, Any]:
    qid = str(item["question_id"])
    usage_acc = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "mem0_add_errors": 0}
    t0 = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="mem0_lme_"))
    try:
        mem = _create_isolated_mem0(
            uid=qid,
            model=model,
            api_key=api_key,
            base_url=base_url,
            shared_embedder=shared_embedder,
            usage_acc=usage_acc,
            budget_tracker=budget_tracker,
            quota_event=quota_event,
            tmp_dir=tmp_dir,
        )
        sessions = item.get("haystack_sessions", [])
        dates = item.get("haystack_dates", [])
        for idx, sess in enumerate(sessions):
            if quota_event.is_set() or budget_tracker.is_exceeded():
                quota_event.set()
                raise QuotaExhaustedError(f"[mem0_lme] Budget/quota reached at session {idx}")
            ts = str(dates[idx]) if idx < len(dates) else ""
            msgs = _prepare_session_messages(sess, ts)
            if not msgs:
                continue
            try:
                mem.add(msgs, user_id=qid, metadata={"session_index": idx, "session_date": ts})
            except Exception as e:
                if is_quota_exhausted_error(e):
                    quota_event.set()
                    raise QuotaExhaustedError(str(e)) from e
                usage_acc["mem0_add_errors"] += 1

        all_mems = mem.get_all(filters={"user_id": qid})
        stored_count = len(all_mems.get("results", [])) if isinstance(all_mems, dict) else 0

        ans_llm = Step5TrackedLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            quota_event=quota_event,
            budget_tracker=budget_tracker,
            channel_name="mem0_lme_ans",
        )
        q_text = str(item.get("question", ""))
        q_date = str(item.get("question_date", ""))
        sres = mem.search(query=q_text, filters={"user_id": qid}, top_k=20, threshold=0.05)
        ctx = _format_mem0_context(sres, max_tokens=max_tokens)
        ans = ans_llm.complete_text(
            system_prompt=(
                "You are a careful personal AI assistant. Answer the user's question directly and concisely "
                "using the retrieved memories. Pay close attention to dates, numbers, and newer updates. "
                "If the retrieved memories do NOT contain the specific information requested, do NOT guess or fabricate — "
                "clearly state that you do not have that information in your memory."
            ),
            user_prompt=f"Current Date: {q_date}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q_text}",
            tag="mem0_lme_ans",
        )
        ans_u = ans_llm.usage_summary()
        total_elapsed = round(time.perf_counter() - t0, 3)
        return {
            "question_id": qid,
            "question_type": item["question_type"],
            "abstention": qid.endswith("_abs"),
            "question": q_text,
            "question_date": q_date,
            "hypothesis": ans,
            "trace": {
                "stored_memories_count": stored_count,
                "estimated_tokens_total": ctx["estimated_tokens_total"],
                "retrieved_count": ctx["retrieved_count"],
            },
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
    parser = argparse.ArgumentParser(description="Run Step 7 E2 Official Mem0 baseline on STALE N=60 or LME N=140.")
    parser.add_argument("--benchmark", choices=["stale_n60", "lme_n140"], required=True)
    parser.add_argument("--data-json", type=str, required=True)
    parser.add_argument("--manifest-json", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument("--base-model", type=str, default="qwen/qwen3-235b-a22b-2507")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-budget-usd", type=float, default=14.0)
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {freeze_info['method_version']}", flush=True)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing env var {args.api_key_env}")

    # Disable Mem0 PostHog telemetry cleanly
    os.environ["MEM0_TELEMETRY"] = "False"

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_db = Path(args.emb_cache_db)
    if not emb_db.is_absolute():
        emb_db = ROOT / emb_db

    manifest = json.loads((ROOT / args.manifest_json).read_text(encoding="utf-8"))
    raw_items = json.loads((ROOT / args.data_json).read_text(encoding="utf-8"))
    if args.benchmark == "stale_n60":
        id_key = "uid"
        selected_ids = list(manifest["s1_60_uids"])
    else:
        id_key = "question_id"
        selected_ids = list(manifest["question_ids"])

    by_id = {str(x[id_key]): x for x in raw_items}
    selected_items = [by_id[i] for i in selected_ids]
    order_map = {i: idx for idx, i in enumerate(selected_ids)}

    quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=args.max_budget_usd if args.max_budget_usd > 0 else None)
    shared_embedder = CachedOpenRouterEmbedder(
        model=args.embedding_model,
        api_key=api_key,
        base_url=args.base_url,
        cache_db_path=emb_db,
        quota_event=quota_event,
    )
    max_tokens = LLMATMSConfig().budget.total_readout_token_budget

    arm_file = out_dir / "mem0_results.json"
    results_by_id: Dict[str, Dict[str, Any]] = {}
    if arm_file.exists():
        for rec in json.loads(arm_file.read_text(encoding="utf-8")):
            if rec.get(id_key) in order_map:
                results_by_id[rec[id_key]] = rec
    pending = [it for it in selected_items if str(it[id_key]) not in results_by_id]
    print(f"=== [E2 Mem0 {args.benchmark}] target={len(selected_items)}, resume={len(results_by_id)}, pending={len(pending)} ===", flush=True)

    write_lock = threading.Lock()
    quota_paused = False
    t0 = time.perf_counter()

    def _process_one(item: Dict[str, Any]) -> Dict[str, Any]:
        if quota_event.is_set():
            raise QuotaExhaustedError("Budget/quota reached.")
        jllm = Step5TrackedLLM(
            model=args.judge_model,
            api_key=api_key,
            base_url=args.base_url,
            quota_event=quota_event,
            budget_tracker=budget_tracker,
            channel_name="mem0_judge",
        )
        if args.benchmark == "stale_n60":
            rec = run_mem0_stale_item(
                item,
                model=args.base_model,
                api_key=api_key,
                base_url=args.base_url,
                shared_embedder=shared_embedder,
                budget_tracker=budget_tracker,
                quota_event=quota_event,
                max_tokens=max_tokens,
            )
            rec["judge"] = judge_stale_sample(item, rec, judge_llm=jllm)
        else:
            rec = run_mem0_lme_item(
                item,
                model=args.base_model,
                api_key=api_key,
                base_url=args.base_url,
                shared_embedder=shared_embedder,
                budget_tracker=budget_tracker,
                quota_event=quota_event,
                max_tokens=max_tokens,
            )
            rec["judge"] = judge_lme_sample(item, rec, judge_llm=jllm)
        rec["judge_usage"] = jllm.usage_summary()
        return rec

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(_process_one, it): str(it[id_key]) for it in pending}
            for fut in concurrent.futures.as_completed(futs):
                iid = futs[fut]
                try:
                    rec = fut.result()
                except QuotaExhaustedError as qe:
                    quota_paused = True
                    print(f"  [QUOTA_PAUSE] mem0 {iid[:10]}: {qe}", flush=True)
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
                    print(f"  [ERROR] mem0 {iid[:10]}: {exc}", flush=True)
                    continue
                with write_lock:
                    results_by_id[rec[id_key]] = rec
                    ordered = sorted(results_by_id.values(), key=lambda r: order_map[r[id_key]])
                    atomic_write_json(arm_file, ordered)
                    st = summarize_arm(ordered) if args.benchmark == "stale_n60" else summarize_lme_arm(ordered)
                    print(
                        f"  [mem0_{args.benchmark}] {len(ordered)}/{len(selected_items)} id={iid[:10]} "
                        f"| cum_Overall={st['Overall']:.1f}% | stored={rec['trace']['stored_memories_count']} "
                        f"| spent=${budget_tracker.snapshot()['spent_usd']:.2f} | elapsed={(time.perf_counter()-t0)/60:.1f}m",
                        flush=True,
                    )

    ordered_final = sorted(results_by_id.values(), key=lambda r: order_map[r[id_key]])
    arm_sum = (summarize_arm(ordered_final) if args.benchmark == "stale_n60" else summarize_lme_arm(ordered_final)) if ordered_final else {}
    if arm_sum:
        arm_sum["n_target"] = len(selected_items)
        arm_sum["complete"] = len(ordered_final) == len(selected_items)
        arm_sum["est_base_usd"] = round(
            estimate_cost_usd(arm_sum["prompt_tokens"], arm_sum["completion_tokens"], args.base_model), 4
        )
    summary = {
        "meta": {
            "task": f"Step7_E2_Official_Mem0_{args.benchmark}",
            "mem0_version": "2.2.1",
            "base_model": args.base_model,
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
    print(f"--> [E2 Mem0 {args.benchmark} DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)


if __name__ == "__main__":
    main()
