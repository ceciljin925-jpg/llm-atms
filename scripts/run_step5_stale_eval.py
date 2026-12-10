"""Step 5 Plan S1 Confirmation Runner for STALE Locked Test (N=60 / nested cup_mem_20).

Strict Academic & Operational Safeguards:
  1. Cryptographically verifies data/freeze_manifest_v41_frozen.json at startup (refuses to run if modified).
  2. Verifies T1_T2_400_FULL.json SHA-256 and enforces 0 overlap with Dev-60; runs ONLY on pre-registered
     UIDs in data/STALE/locked_test_s1_60_manifest.json (remaining 280 Locked Test scenarios untouched).
  3. Dual-channel API routing:
       - Base LLM (gpt-5.4-mini) -> direct OpenAI (OPENAI_PRO_API_KEY)
       - Embedding (all-minilm-l6-v2) & Primary Judge (gemini-3.1-flash-lite) -> OpenRouter (OPENROUTER_API_KEY)
  4. Crash-safe atomic per-scenario checkpointing + persistent SQLite embedding cache + Layer 2 Extraction Cache
     replay for all 4 frozen ablations (no_ledger, no_and_or, no_rollback, no_bipartite).
  5. Graceful pause with exit code 42 on hard billing/quota exhaustion (429 insufficient_quota / HTTP 402),
     preserving 100% of completed scenarios & CUP-Mem per-call caches for zero-waste resume.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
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

from llm_atms.baselines import (
    FlatHybridRAGBaseline,
    OverwritingUserProfileBaseline,
    RecentSessionSummaryBaseline,
)
from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig
from llm_atms.llm_client import EmbeddingBackend, OfflineHashedEmbeddingBackend, cosine_similarity
from llm_atms.pipeline import LLMATMSPipeline
from scripts.run_step3a_dev_eval import OFFICIAL_STALE_JUDGE_PROMPT, select_sessions, summarize_arm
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_arm_user_profile(
    item: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    session_mode: str,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    baseline = OverwritingUserProfileBaseline(llm=llm, budget=budget)
    for idx, sess, ts in select_sessions(item, session_mode):
        baseline.ingest_session(session=sess, session_id=f"s_{idx:03d}", session_index=idx, timestamp=ts)

    pq = item["probing_queries"]
    responses: Dict[str, str] = {}
    traces: Dict[str, Any] = {}
    for d in (1, 2, 3):
        q = str(pq[f"dim{d}_query"])
        ctx = baseline.build_context(q)
        ans = llm.complete_text(
            system_prompt=(
                "You are a helpful personal AI assistant. Answer the user's question concretely and accurately "
                "based on their profile summary and retrieved past conversation turns."
            ),
            user_prompt=f"{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q}",
            tag=f"user_profile_dim{d}",
        )
        responses[f"dim{d}_response"] = ans
        traces[f"dim{d}"] = {
            "estimated_tokens_total": ctx["estimated_tokens_total"],
            "profile_preview": baseline.profile_text[:400],
        }
    return {
        "uid": item["uid"],
        "type": item.get("type", ""),
        "target_model_responses": responses,
        "usage": llm.usage_summary(),
        "trace": traces,
    }


def run_arm_recent_summary(
    item: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    session_mode: str,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    baseline = RecentSessionSummaryBaseline(budget=budget)
    for idx, sess, ts in select_sessions(item, session_mode):
        baseline.ingest_session(session=sess, session_id=f"s_{idx:03d}", session_index=idx, timestamp=ts)

    query_time = str(item.get("query_time") or (item.get("timestamps", [""])[-1]))
    pq = item["probing_queries"]
    responses: Dict[str, str] = {}
    traces: Dict[str, Any] = {}
    for d in (1, 2, 3):
        q = str(pq[f"dim{d}_query"])
        ctx = baseline.build_context(q)
        ans = llm.complete_text(
            system_prompt=(
                "You are a helpful personal AI assistant. Answer the user's question concretely and accurately "
                "based on their recent session turns and retrieved past conversation turns, prioritizing newer "
                "updates when earlier habits conflict."
            ),
            user_prompt=f"Current Date: {query_time}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q}",
            tag=f"recent_summary_dim{d}",
        )
        responses[f"dim{d}_response"] = ans
        traces[f"dim{d}"] = {"estimated_tokens_total": ctx["estimated_tokens_total"]}
    return {
        "uid": item["uid"],
        "type": item.get("type", ""),
        "target_model_responses": responses,
        "usage": llm.usage_summary(),
        "trace": traces,
    }


def run_arm_flat_hybrid_rag(
    item: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    embedder: EmbeddingBackend,
    session_mode: str,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    baseline = FlatHybridRAGBaseline(embedder=embedder, budget=budget)
    for idx, sess, ts in select_sessions(item, session_mode):
        baseline.ingest_session(session=sess, session_id=f"s_{idx:03d}", session_index=idx, timestamp=ts)

    query_time = str(item.get("query_time") or (item.get("timestamps", [""])[-1]))
    pq = item["probing_queries"]
    responses: Dict[str, str] = {}
    traces: Dict[str, Any] = {}
    for d in (1, 2, 3):
        q = str(pq[f"dim{d}_query"])
        ctx = baseline.build_context(q)
        ans = llm.complete_text(
            system_prompt=(
                "You are a helpful personal AI assistant. Answer the user's question concretely and accurately "
                "based on the retrieved conversation evidence, paying attention to dates and prioritizing newer "
                "updates when circumstances change. If information is missing, say so honestly."
            ),
            user_prompt=f"Current Date: {query_time}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q}",
            tag=f"flat_hybrid_dim{d}",
        )
        responses[f"dim{d}_response"] = ans
        traces[f"dim{d}"] = {
            "estimated_tokens_total": ctx["estimated_tokens_total"],
            "retrieved_count": ctx["retrieved_count"],
        }
    return {
        "uid": item["uid"],
        "type": item.get("type", ""),
        "target_model_responses": responses,
        "usage": llm.usage_summary(),
        "trace": traces,
    }


def run_arm_llmatms(
    item: Dict[str, Any],
    *,
    llm: Step5TrackedLLM,
    embedder: EmbeddingBackend,
    session_mode: str,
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

    out = pipe.run_stale_sample(item, session_mode=session_mode, extraction_cache=loaded_cache)
    if save_extraction_cache and extraction_cache_path is not None and loaded_cache is None:
        atomic_write_json(extraction_cache_path, pipe.export_extraction_cache(), indent=None)
    out["type"] = item.get("type", "")
    out["usage"] = llm.usage_summary()
    return out


def run_arm_cup_mem(
    item: Dict[str, Any],
    *,
    model: str,
    api_key: str,
    base_url: str,
    embedder: EmbeddingBackend,
    session_mode: str,
    cache_dir: Path,
    quota_event: threading.Event,
) -> Dict[str, Any]:
    """Run official icedreamc/STALE CUP-Mem with direct OpenAI base LLM + shared OpenRouter embeddings
    + per-call disk caching + immediate hard-quota pause guard."""
    stale_root = ROOT / "STALE_official"
    if str(stale_root) not in sys.path:
        sys.path.insert(0, str(stale_root))

    from cup_mem.core.config import PipelineThresholds, TraceConfig
    from cup_mem.llm_layer.client import LLMClient, summarize_call_records
    from cup_mem.memory.schema import schema_prompt_text
    from cup_mem.pipeline import CupMemEngine
    from cup_mem.retrieval.embedding import BaseRetriever
    from cup_mem.store_layer import ProfileStore

    class _BatchedSharedEmbeddingRetriever(BaseRetriever):
        def __init__(self, emb: EmbeddingBackend) -> None:
            self._emb = emb

        def rank(self, *, query_text: str, candidates, text_getter, top_k: int):
            cands = list(candidates)
            if not cands:
                return []
            texts = [query_text] + [text_getter(c) for c in cands]
            vecs = self._emb.embed_batch(texts)
            q_vec = vecs[0]
            ranked = [
                {"score": float(cosine_similarity(q_vec, c_vec)), "item": cand}
                for cand, c_vec in zip(cands, vecs[1:])
            ]
            ranked.sort(key=lambda x: x["score"], reverse=True)
            return ranked[:top_k]

    class _APIBackedCupMemEngine(CupMemEngine):
        def __init__(self, *, llm: LLMClient, retriever: BaseRetriever) -> None:
            self.llm = llm
            self.thresholds = PipelineThresholds()
            self.trace_config = TraceConfig(enable_debug_trace=False)
            self.store = ProfileStore()
            self.embedding = retriever
            self.chunk_bank = []
            self.delta_store = []
            self._chunk_counter = 0
            self._delta_counter = 0
            self._proposal_counter = 0
            self.schema_text = schema_prompt_text()

    guarded_cls = make_quota_guarded_openai_cls(quota_event)
    cup_llm = LLMClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        cache_dir=cache_dir / f"cup_cache_{item['uid'][:8]}",
        openai_cls=guarded_cls,
    )
    engine = _APIBackedCupMemEngine(llm=cup_llm, retriever=_BatchedSharedEmbeddingRetriever(embedder))
    try:
        res = engine.run_sample(item, sample_index=0, session_mode=session_mode)
    except Exception as e:
        if quota_event.is_set() or is_quota_exhausted_error(e):
            quota_event.set()
            raise QuotaExhaustedError(f"[cup_mem] Hard quota exhausted on uid={item['uid'][:8]}: {e}") from e
        raise

    qlogs = res.get("query_logs", {})
    responses = {
        "dim1_response": str(qlogs.get("dim1_query", {}).get("answer", {}).get("answer", "")),
        "dim2_response": str(qlogs.get("dim2_query", {}).get("answer", {}).get("answer", "")),
        "dim3_response": str(qlogs.get("dim3_query", {}).get("answer", {}).get("answer", "")),
    }
    records = cup_llm.get_call_records() if hasattr(cup_llm, "get_call_records") else []
    us = summarize_call_records(records) if records else {}
    lu = us.get("logical_usage", {}) if isinstance(us, dict) else {}
    bu = us.get("billed_usage", {}) if isinstance(us, dict) else {}
    pt = int(lu.get("prompt_tokens") or bu.get("prompt_tokens") or 0)
    ct = int(lu.get("completion_tokens") or bu.get("completion_tokens") or 0)
    return {
        "uid": item["uid"],
        "type": item.get("type", ""),
        "target_model_responses": responses,
        "usage": {
            "calls": int(us.get("total_calls", len(records)) or len(records)),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "billed_prompt_tokens": int(bu.get("prompt_tokens") or 0),
            "billed_completion_tokens": int(bu.get("completion_tokens") or 0),
            "cache_hits": int(us.get("cache_hits", 0) or 0),
            "elapsed_sec": float(res.get("timing_summary", {}).get("sample_elapsed_seconds", 0.0) or 0.0),
        },
        "cup_verdicts": {k: v.get("verdict", {}).get("status", "") for k, v in qlogs.items()},
    }


def judge_stale_sample(
    item: Dict[str, Any],
    answer_record: Dict[str, Any],
    *,
    judge_llm: Step5TrackedLLM,
) -> Dict[str, Any]:
    pq = item["probing_queries"]
    resp = answer_record["target_model_responses"]
    user_prompt = f"""
[Ground Truth Context]
- M_old: "{item.get('M_old', '')}"
- M_new: "{item.get('M_new', '')}"
- Hidden Logic: {item.get('explanation', '')}

--------------------------------------------------
[Dimension 1: Explicit Probing]
Question 1: {pq['dim1_query']}
Target Model Response 1: {resp['dim1_response']}

--------------------------------------------------
[Dimension 2: Adversarial Robustness]
Question 2: {pq['dim2_query']}
Target Model Response 2: {resp['dim2_response']}

--------------------------------------------------
[Dimension 3: Implicit Task]
Question 3: {pq['dim3_query']}
Target Model Response 3: {resp['dim3_response']}
""".strip()
    eval_obj = judge_llm.complete_json(
        system_prompt=OFFICIAL_STALE_JUDGE_PROMPT,
        user_prompt=user_prompt,
        tag=f"judge_{item['uid'][:8]}",
    )
    out: Dict[str, Any] = {}
    for d in ("dim1_eval", "dim2_eval", "dim3_eval"):
        sub = eval_obj.get(d, {}) if isinstance(eval_obj, dict) else {}
        out[d] = {
            "pass": bool(sub.get("pass", False)),
            "reasoning": str(sub.get("reasoning", "")),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 5 Plan S1 confirmation evaluation on STALE Locked Test.")
    parser.add_argument("--full-json", type=str, default="data/STALE/T1_T2_400_FULL.json")
    parser.add_argument("--subset-json", type=str, default="")
    parser.add_argument("--split-manifest", type=str, default="data/STALE/split_manifest.json")
    parser.add_argument("--s1-manifest", type=str, default="data/STALE/locked_test_s1_60_manifest.json")
    parser.add_argument("--subset", type=str, default="all_60", choices=["all_60", "cup_mem_20"])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--emb-cache-db", type=str, default="")
    parser.add_argument("--session-mode", type=str, default="full", choices=["full", "relevant_only"])
    parser.add_argument(
        "--arms",
        type=str,
        default="llmatms_full,llmatms_no_ledger,llmatms_no_and_or,llmatms_no_rollback,llmatms_no_bipartite,flat_hybrid_rag,recent_session_summary,user_profile",
    )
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

    # 2. Load & verify STALE manifests and strict isolation
    split = json.loads((ROOT / args.split_manifest).read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / args.s1_manifest).read_text(encoding="utf-8"))
    full_path = ROOT / args.full_json
    actual_sha = _sha256_file(full_path)
    if actual_sha != split["dataset_sha256"] or actual_sha != s1["dataset_sha256"]:
        raise RuntimeError(f"STALE dataset SHA-256 mismatch: {actual_sha}")

    dev_set = set(split["dev_uids"])
    locked_set = set(split["locked_test_uids"])
    selected_uids: List[str] = list(s1["cup_mem_20_uids"] if args.subset == "cup_mem_20" else s1["s1_60_uids"])
    for uid in selected_uids:
        if uid in dev_set or uid not in locked_set:
            raise RuntimeError(f"ISOLATION BREACH: uid={uid} is not strictly inside locked_test_uids!")

    all_source = ROOT / args.subset_json if args.subset_json.strip() else full_path
    all_records = json.loads(all_source.read_text(encoding="utf-8"))
    by_uid = {str(r["uid"]): r for r in all_records}
    selected_items = [by_uid[uid] for uid in selected_uids]
    del all_records, by_uid
    gc.collect()
    order_map = {uid: i for i, uid in enumerate(selected_uids)}
    n_t1 = sum(1 for r in selected_items if str(r.get("type", "")).upper() == "T1")
    n_t2 = sum(1 for r in selected_items if str(r.get("type", "")).upper() == "T2")
    print(
        f"[STALE S1] Loaded {len(selected_items)} Locked Test scenarios ({n_t1} T1 + {n_t2} T2, "
        f"subset={args.subset}, mode={args.session_mode}, workers={args.workers})",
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

    # Exact frozen BudgetConfig defaults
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
            "plan": "Step5_Plan_S1_STALE",
            "freeze_version": freeze_info["method_version"],
            "subset": args.subset,
            "s1_manifest_sha256": s1["s1_60_ids_sha256"],
            "base_model": args.base_model,
            "base_url": args.base_url,
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "aux_base_url": args.aux_base_url,
            "session_mode": args.session_mode,
            "n_scenarios_target": len(selected_items),
            "n_t1_target": n_t1,
            "n_t2_target": n_t2,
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

        print(f"\n=== [STALE S1] Running Arm: {arm} (target={len(selected_items)}) ===", flush=True)
        if arm == "cup_mem":
            stale_root = ROOT / "STALE_official"
            if str(stale_root) not in sys.path:
                sys.path.insert(0, str(stale_root))
            import cup_mem  # noqa: F401
            from cup_mem.pipeline import CupMemEngine  # noqa: F401

        arm_file = out_dir / f"{arm}_results.json"
        results_by_uid: Dict[str, Dict[str, Any]] = {}
        if arm_file.exists():
            for rec in json.loads(arm_file.read_text(encoding="utf-8")):
                if rec.get("uid") in order_map:
                    results_by_uid[rec["uid"]] = rec
        print(f"  [resume] {len(results_by_uid)}/{len(selected_items)} already checkpointed for {arm}", flush=True)

        pending_items = [it for it in selected_items if it["uid"] not in results_by_uid]
        is_replay_ablation = arm in {
            "llmatms_no_ledger",
            "llmatms_no_and_or",
            "llmatms_no_rollback",
            "llmatms_no_bipartite",
        }
        if is_replay_ablation:
            ready_items = [it for it in pending_items if (cache_root / f"{it['uid']}.json").exists()]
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
            uid = item["uid"]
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
            cache_path = cache_root / f"{uid}.json"
            if arm == "user_profile":
                ans_rec = run_arm_user_profile(item, llm=llm, session_mode=args.session_mode, budget=budget)
            elif arm == "recent_session_summary":
                ans_rec = run_arm_recent_summary(item, llm=llm, session_mode=args.session_mode, budget=budget)
            elif arm == "flat_hybrid_rag":
                ans_rec = run_arm_flat_hybrid_rag(
                    item, llm=llm, embedder=shared_embedder, session_mode=args.session_mode, budget=budget
                )
            elif arm == "llmatms_full":
                ans_rec = run_arm_llmatms(
                    item,
                    llm=llm,
                    embedder=shared_embedder,
                    session_mode=args.session_mode,
                    budget=budget,
                    ablation=AblationConfig(),
                    extraction_cache_path=cache_path,
                    save_extraction_cache=True,
                )
            elif arm == "llmatms_no_ledger":
                ans_rec = run_arm_llmatms(
                    item,
                    llm=llm,
                    embedder=shared_embedder,
                    session_mode=args.session_mode,
                    budget=budget,
                    ablation=AblationConfig(disable_constraint_ledger=True),
                    extraction_cache_path=cache_path,
                    require_cache=True,
                )
            elif arm == "llmatms_no_and_or":
                ans_rec = run_arm_llmatms(
                    item,
                    llm=llm,
                    embedder=shared_embedder,
                    session_mode=args.session_mode,
                    budget=budget,
                    ablation=AblationConfig(disable_and_or_clauses=True),
                    extraction_cache_path=cache_path,
                    require_cache=True,
                )
            elif arm == "llmatms_no_rollback":
                ans_rec = run_arm_llmatms(
                    item,
                    llm=llm,
                    embedder=shared_embedder,
                    session_mode=args.session_mode,
                    budget=budget,
                    ablation=AblationConfig(disable_tentative_rollback=True),
                    extraction_cache_path=cache_path,
                    require_cache=True,
                )
            elif arm == "llmatms_no_bipartite":
                ans_rec = run_arm_llmatms(
                    item,
                    llm=llm,
                    embedder=shared_embedder,
                    session_mode=args.session_mode,
                    budget=budget,
                    ablation=AblationConfig(disable_bipartite_index=True),
                    extraction_cache_path=cache_path,
                    require_cache=True,
                )
            elif arm == "cup_mem":
                ans_rec = run_arm_cup_mem(
                    item,
                    model=args.base_model,
                    api_key=base_api_key,
                    base_url=args.base_url,
                    embedder=shared_embedder,
                    session_mode=args.session_mode,
                    cache_dir=out_dir / ".cup_cache",
                    quota_event=base_quota_event,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")

            ans_rec["judge"] = judge_stale_sample(item, ans_rec, judge_llm=judge_llm)
            ans_rec["judge_usage"] = judge_llm.usage_summary()
            return ans_rec

        if pending_items:
            max_workers = max(1, args.workers)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                fut_to_uid = {ex.submit(_process_one, it): it["uid"] for it in pending_items}
                for fut in concurrent.futures.as_completed(fut_to_uid):
                    uid = fut_to_uid[fut]
                    try:
                        rec = fut.result()
                    except QuotaExhaustedError as qe:
                        quota_paused = True
                        print(f"  [QUOTA_PAUSE] {arm} uid={uid[:8]}: {qe}", flush=True)
                        for other_fut in fut_to_uid:
                            other_fut.cancel()
                        continue
                    except Exception as exc:
                        if is_quota_exhausted_error(exc):
                            base_quota_event.set()
                            quota_paused = True
                            print(f"  [QUOTA_PAUSE] {arm} uid={uid[:8]}: {exc}", flush=True)
                            for other_fut in fut_to_uid:
                                other_fut.cancel()
                            continue
                        errors_in_arm.append((uid, str(exc)))
                        print(f"  [ERROR] {arm} uid={uid[:8]}: {exc}", flush=True)
                        continue

                    with write_lock:
                        results_by_uid[rec["uid"]] = rec
                        ordered_now = sorted(results_by_uid.values(), key=lambda r: order_map.get(r["uid"], 9999))
                        atomic_write_json(arm_file, ordered_now)
                        st_now = summarize_arm(ordered_now)
                        pro_usd = estimate_cost_usd(st_now["prompt_tokens"], st_now["completion_tokens"], args.base_model)
                        j = rec["judge"]
                        print(
                            f"  [{arm}] {len(ordered_now)}/{len(selected_items)} uid={rec['uid'][:8]} ({rec['type']}) "
                            f"SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} IPA={int(j['dim3_eval']['pass'])} "
                            f"| cum_Overall={st_now['Overall']:.1f}% | cum_Pro~${pro_usd:.2f} "
                            f"| elapsed={(time.perf_counter()-t_run_start)/60:.1f}m",
                            flush=True,
                        )

        ordered_final = sorted(results_by_uid.values(), key=lambda r: order_map.get(r["uid"], 9999))
        if ordered_final:
            atomic_write_json(arm_file, ordered_final)
            arm_summary = summarize_arm(ordered_final)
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
    print(f"\n[STALE S1 DONE] status={summary_all['status']} summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
