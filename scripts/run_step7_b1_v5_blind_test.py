"""Step 7 Batch B1-Test: Frozen v4.1 vs Frozen v5 (System-1 Write / System-2 Read-Time Verification)
Blind Confirmation Runner on Brand-New Sealed STALE Locked Test-B (N=60: 30 T1 + 30 T2 = 180 Questions).

Strict Academic & Operational Safeguards:
  1. Cryptographically verifies BOTH `freeze_manifest_v41_frozen.json` AND `freeze_manifest_v5_frozen.json`.
  2. Enforces 0 overlap with Dev-60 AND 0 overlap with Step 5 S1-60; runs ONLY on pre-registered
     `data/STALE/locked_test_b1_v5_60_manifest.json` (remaining 220 sealed STALE scenarios 100% untouched).
  3. Loads lightweight 44 MB `data/STALE/locked_test_b1_v5_60.json` (RAM-safe on 7.6 GiB / 0 Swap).
  4. Exact zero-confounder paired factorial design on identical 60 frozen extraction graphs:
       - `v41_full`: frozen v4.1 full pipeline (writes `.extraction_cache_v41/` once)
       - `v5_full`: frozen v5 System-2 read-time unified conflict & premise auditor (`reasoning_effort="medium"`)
       - `v5_noreason`: same v5 unified read-time auditor with `reasoning_effort=None` (isolates System-2 reasoning lift)
       - `llmatms_no_ledger`: Channel 2 off ablation on identical cache (replicates H4 on new N=60 set)
       - `flat_hybrid_rag`: equal 1,800-token anchor baseline on the brand-new N=60 set
  5. Dual-channel routing (OpenAI Pro direct for gpt-5.4-mini; OpenRouter for embeddings + judge)
     + atomic per-scenario checkpointing + graceful quota pause (exit code 42, zero silent fallback).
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
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import AblationConfig, LLMATMSConfig
from llm_atms.pipeline import LLMATMSPipeline
from llm_atms_v5 import LLMATMSV5Config, LLMATMSV5Pipeline, V5TriStateConfig
from scripts.generate_freeze_manifest_v5 import verify_v5_freeze_manifest
from scripts.run_step3a_dev_eval import summarize_arm
from scripts.run_step5_stale_eval import judge_stale_sample, run_arm_flat_hybrid_rag
from scripts.run_step7_b1_v5_dev import ReasoningTrackedLLM, _compute_v5_telemetry, _merge_usage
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 7 Batch B1-Test frozen v4.1 vs frozen v5 blind test (N=60).")
    parser.add_argument("--subset-json", type=str, default="data/STALE/locked_test_b1_v5_60.json")
    parser.add_argument("--b1-manifest", type=str, default="data/STALE/locked_test_b1_v5_60_manifest.json")
    parser.add_argument("--split-manifest", type=str, default="data/STALE/split_manifest.json")
    parser.add_argument("--s1-manifest", type=str, default="data/STALE/locked_test_s1_60_manifest.json")
    parser.add_argument("--output-dir", type=str, default="runs/step7_b1_v5_blind_n60_gpt54mini")
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument(
        "--arms",
        type=str,
        default="v41_full,v5_full,v5_noreason,llmatms_no_ledger,flat_hybrid_rag",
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

    # 1. Hard cryptographic verification of BOTH frozen v4.1 and frozen v5
    v5_freeze = verify_v5_freeze_manifest()
    print(f"[FREEZE] Verified BOTH v4.1 & v5 100%: {json.dumps(v5_freeze, ensure_ascii=False)}", flush=True)

    base_api_key = os.environ.get(args.base_api_key_env, "").strip()
    aux_api_key = os.environ.get(args.aux_api_key_env, "").strip()
    if not base_api_key or not aux_api_key:
        raise RuntimeError("Missing base or aux API key environment variable.")

    # 2. Hard isolation verification against Dev-60 & S1-60
    split = json.loads((ROOT / args.split_manifest).read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / args.s1_manifest).read_text(encoding="utf-8"))
    b1 = json.loads((ROOT / args.b1_manifest).read_text(encoding="utf-8"))

    dev_set = set(split["dev_uids"])
    s1_set = set(s1["s1_60_uids"])
    locked_set = set(split["locked_test_uids"])
    selected_uids: List[str] = list(b1["b1_60_uids"])
    for uid in selected_uids:
        if uid in dev_set or uid in s1_set or uid not in locked_set:
            raise RuntimeError(f"ISOLATION BREACH in B1 blind test: uid={uid}")

    records = json.loads((ROOT / args.subset_json).read_text(encoding="utf-8"))
    by_uid = {str(r["uid"]): r for r in records}
    selected_items = [by_uid[u] for u in selected_uids]
    order_map = {u: i for i, u in enumerate(selected_uids)}
    n_t1 = sum(1 for r in selected_items if str(r.get("type", "")).upper() == "T1")
    n_t2 = sum(1 for r in selected_items if str(r.get("type", "")).upper() == "T2")
    print(f"[B1-Test] Loaded {len(selected_items)} brand-new sealed STALE scenarios ({n_t1} T1 + {n_t2} T2)", flush=True)

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_v41 = out_dir / ".extraction_cache_v41"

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
    budget = LLMATMSConfig().budget
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    summary_path = out_dir / "summary.json"
    summary_all: Dict[str, Any] = {
        "meta": {
            "task": "Step7_B1_V5_Blind_STALE_N60",
            "b1_manifest_sha256": b1["b1_60_ids_sha256"],
            "v5_freeze_verified": v5_freeze,
            "base_model": args.base_model,
            "base_url": args.base_url,
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "n_scenarios": len(selected_items),
            "arms": arms,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "status": "RUNNING",
        "arms": {},
    }
    if summary_path.exists():
        try:
            summary_all["arms"].update(json.loads(summary_path.read_text(encoding="utf-8")).get("arms", {}))
        except Exception:
            pass

    quota_paused = False
    t_start = time.perf_counter()

    for arm in arms:
        if base_quota_event.is_set() or aux_quota_event.is_set():
            quota_paused = True
            break
        arm_file = out_dir / f"{arm}_results.json"
        results_by_uid: Dict[str, Dict[str, Any]] = {}
        if arm_file.exists():
            for rec in json.loads(arm_file.read_text(encoding="utf-8")):
                if rec.get("uid") in order_map:
                    results_by_uid[rec["uid"]] = rec
        pending = [it for it in selected_items if str(it["uid"]) not in results_by_uid]
        if arm in {"v5_full", "v5_noreason", "llmatms_no_ledger"}:
            pending = [it for it in pending if (cache_v41 / f"{it['uid']}.json").exists()]
        print(f"\n=== [B1-Test N=60] Arm={arm} resume={len(results_by_uid)}/{len(selected_items)} pending={len(pending)} ===", flush=True)

        write_lock = threading.Lock()

        def _proc(item: Dict[str, Any]) -> Dict[str, Any]:
            if base_quota_event.is_set() or aux_quota_event.is_set():
                raise QuotaExhaustedError("Quota already exhausted.")
            uid = str(item["uid"])
            llm = Step5TrackedLLM(
                model=args.base_model,
                api_key=base_api_key,
                base_url=args.base_url,
                quota_event=base_quota_event,
                budget_tracker=budget_tracker,
                channel_name=f"b1_{arm}",
            )
            jllm = Step5TrackedLLM(
                model=args.judge_model,
                api_key=aux_api_key,
                base_url=args.aux_base_url,
                quota_event=aux_quota_event,
                channel_name="openrouter_judge",
            )

            if arm == "flat_hybrid_rag":
                rec = run_arm_flat_hybrid_rag(
                    item, llm=llm, embedder=shared_embedder, session_mode="full", budget=budget
                )
            elif arm == "v41_full":
                cfg = LLMATMSConfig(
                    ablation=AblationConfig(),
                    budget=budget,
                    use_llm_merge_confirmation=True,
                    allow_remote_api_calls=True,
                )
                pipe = LLMATMSPipeline(config=cfg, llm=llm, embedder=shared_embedder)
                cpath = cache_v41 / f"{uid}.json"
                loaded = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else None
                rec = pipe.run_stale_sample(item, session_mode="full", extraction_cache=loaded)
                if loaded is None:
                    atomic_write_json(cpath, pipe.export_extraction_cache(), indent=None)
                rec["type"] = item.get("type", "")
                rec["usage"] = llm.usage_summary()
            elif arm == "llmatms_no_ledger":
                cfg = LLMATMSConfig(
                    ablation=AblationConfig(disable_constraint_ledger=True),
                    budget=budget,
                    use_llm_merge_confirmation=True,
                    allow_remote_api_calls=True,
                )
                pipe = LLMATMSPipeline(config=cfg, llm=llm, embedder=shared_embedder)
                loaded = json.loads((cache_v41 / f"{uid}.json").read_text(encoding="utf-8"))
                rec = pipe.run_stale_sample(item, session_mode="full", extraction_cache=loaded)
                rec["type"] = item.get("type", "")
                rec["usage"] = llm.usage_summary()
            elif arm in {"v5_full", "v5_noreason"}:
                cfg = LLMATMSV5Config(
                    ablation=AblationConfig(),
                    budget=budget,
                    tristate=V5TriStateConfig(),
                    use_llm_merge_confirmation=True,
                    allow_remote_api_calls=True,
                )
                vllm = (
                    ReasoningTrackedLLM(
                        reasoning_effort=cfg.tristate.verifier_reasoning_effort,
                        model=args.base_model,
                        api_key=base_api_key,
                        base_url=args.base_url,
                        quota_event=base_quota_event,
                        budget_tracker=budget_tracker,
                        channel_name=f"b1_{arm}_verifier",
                    )
                    if arm == "v5_full"
                    else None
                )
                pipe = LLMATMSV5Pipeline(config=cfg, llm=llm, verifier_llm=vllm, embedder=shared_embedder)
                loaded = json.loads((cache_v41 / f"{uid}.json").read_text(encoding="utf-8"))
                rec = pipe.run_stale_sample(item, session_mode="full", extraction_cache=loaded)
                rec["type"] = item.get("type", "")
                rec["usage"] = _merge_usage(llm.usage_summary(), vllm.usage_summary()) if vllm is not None else llm.usage_summary()
                if vllm is not None:
                    rec["verifier_usage"] = vllm.usage_summary()
            else:
                raise ValueError(f"Unknown arm: {arm}")

            rec["judge"] = judge_stale_sample(item, rec, judge_llm=jllm)
            rec["judge_usage"] = jllm.usage_summary()
            return rec

        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = {ex.submit(_proc, it): str(it["uid"]) for it in pending}
                for fut in concurrent.futures.as_completed(futs):
                    uid = futs[fut]
                    try:
                        rec = fut.result()
                    except QuotaExhaustedError as qe:
                        quota_paused = True
                        print(f"  [QUOTA_PAUSE] {arm} {uid[:8]}: {qe}", flush=True)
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
                        print(f"  [ERROR] {arm} {uid[:8]}: {exc}", flush=True)
                        continue
                    with write_lock:
                        results_by_uid[rec["uid"]] = rec
                        ordered = sorted(results_by_uid.values(), key=lambda r: order_map[r["uid"]])
                        atomic_write_json(arm_file, ordered)
                        st = summarize_arm(ordered)
                        usd = estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model)
                        j = rec["judge"]
                        print(
                            f"  [{arm}] {len(ordered)}/{len(selected_items)} uid={uid[:8]} ({rec['type']}) "
                            f"SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} IPA={int(j['dim3_eval']['pass'])} "
                            f"| cum_Overall={st['Overall']:.1f}% | arm_Pro~${usd:.2f} | elapsed={(time.perf_counter()-t_start)/60:.1f}m",
                            flush=True,
                        )

        ordered_final = sorted(results_by_uid.values(), key=lambda r: order_map[r["uid"]])
        if ordered_final:
            atomic_write_json(arm_file, ordered_final)
            arm_sum = summarize_arm(ordered_final)
            arm_sum["n_target"] = len(selected_items)
            arm_sum["complete"] = len(ordered_final) == len(selected_items)
            arm_sum["est_base_usd"] = round(
                estimate_cost_usd(arm_sum["prompt_tokens"], arm_sum["completion_tokens"], args.base_model), 4
            )
            if arm.startswith("v5_") or arm == "v41_full":
                arm_sum["v5_telemetry"] = _compute_v5_telemetry(ordered_final, is_stale=True)
            summary_all["arms"][arm] = arm_sum
            print(f"--> Summary [{arm}]: {json.dumps(arm_sum, ensure_ascii=False)}", flush=True)
        summary_all["meta"]["updated_utc"] = datetime.now(timezone.utc).isoformat()
        summary_all["status"] = "PAUSED_QUOTA_EXHAUSTED" if quota_paused else "RUNNING"
        atomic_write_json(summary_path, summary_all)
        if quota_paused:
            break

    all_complete = all(summary_all["arms"].get(a, {}).get("n_total", 0) == len(selected_items) for a in arms)
    summary_all["status"] = "PAUSED_QUOTA_EXHAUSTED" if quota_paused else ("COMPLETE" if all_complete else "PARTIAL")
    summary_all["budget_snapshot"] = budget_tracker.snapshot()
    atomic_write_json(summary_path, summary_all)
    print(f"\n[B1-Test DONE] status={summary_all['status']} summary={summary_path}", flush=True)
    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)


if __name__ == "__main__":
    main()
