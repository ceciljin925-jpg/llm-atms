"""Step 7 Batch B2-a: Official CUP-Mem Paired Extension N=20 -> N=40 on STALE Locked Test S1.

Strict Pre-Registration & Academic Integrity:
  1. Verifies frozen v4.1 freeze manifest (0 changes to llm_atms/ or STALE_official/).
  2. Selects exact pre-registered s1_60_uids[20:40] (10 T1 + 10 T2, seed 20261130) from
     data/STALE/locked_test_s1_60_manifest.json, verifying 0 overlap with cup_mem_20_uids
     (s1_60_uids[:20]) and 0 overlap with Dev-60.
  3. Loads lightweight 44 MB data/STALE/locked_test_s1_60.json (safe on 7.6 GiB RAM / 0 Swap).
  4. Direct OpenAI (OPENAI_PRO_API_KEY, gpt-5.4-mini) for base LLM; OpenRouter for embeddings + judge.
  5. Per-call disk cache + atomic scenario checkpointing + graceful quota pause (exit code 42).
  6. Automatically merges existing Step 5 cup_mem_20 results with next20 into N=40 combined JSON.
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

from scripts.run_step3a_dev_eval import summarize_arm
from scripts.run_step5_stale_eval import judge_stale_sample, run_arm_cup_mem
from scripts.step5_api_utils import (
    EXIT_CODE_QUOTA_PAUSED,
    CachedOpenRouterEmbedder,
    QuotaExhaustedError,
    Step5TrackedLLM,
    atomic_write_json,
    estimate_cost_usd,
    is_quota_exhausted_error,
)
from scripts.verify_freeze_manifest import verify_freeze_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 7 Batch B2-a CUP-Mem +20 extension (N=20 -> N=40).")
    parser.add_argument("--subset-json", type=str, default="data/STALE/locked_test_s1_60.json")
    parser.add_argument("--split-manifest", type=str, default="data/STALE/split_manifest.json")
    parser.add_argument("--s1-manifest", type=str, default="data/STALE/locked_test_s1_60_manifest.json")
    parser.add_argument("--prev-cupmem20-json", type=str, default="runs/step5_s1_stale_cupmem20/cup_mem_results.json")
    parser.add_argument("--output-dir", type=str, default="runs/step7_b2_cupmem_n40_gpt54mini")
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument("--base-model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--base-api-key-env", type=str, default="OPENAI_PRO_API_KEY")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--aux-base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--aux-api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {freeze_info['method_version']}", flush=True)

    base_api_key = os.environ.get(args.base_api_key_env, "").strip()
    aux_api_key = os.environ.get(args.aux_api_key_env, "").strip()
    if not base_api_key or not aux_api_key:
        raise RuntimeError("Missing base or aux API key environment variable.")

    split = json.loads((ROOT / args.split_manifest).read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / args.s1_manifest).read_text(encoding="utf-8"))
    dev_set = set(split["dev_uids"])
    locked_set = set(split["locked_test_uids"])
    first20 = list(s1["cup_mem_20_uids"])
    next20 = list(s1["s1_60_uids"][20:40])
    all40 = list(s1["s1_60_uids"][:40])
    if len(next20) != 20 or set(first20) & set(next20) or all40 != first20 + next20:
        raise RuntimeError("Pre-registered cup_mem_next20 alignment check failed!")
    for uid in next20:
        if uid in dev_set or uid not in locked_set:
            raise RuntimeError(f"ISOLATION BREACH: uid={uid}")

    # Pre-import CUP-Mem cleanly before spawning threads
    stale_root = ROOT / "STALE_official"
    if str(stale_root) not in sys.path:
        sys.path.insert(0, str(stale_root))
    import cup_mem  # noqa: F401
    from cup_mem.pipeline import CupMemEngine  # noqa: F401

    records = json.loads((ROOT / args.subset_json).read_text(encoding="utf-8"))
    by_uid = {str(r["uid"]): r for r in records}
    selected = [by_uid[u] for u in next20]
    n_t1 = sum(1 for r in selected if str(r.get("type", "")).upper() == "T1")
    n_t2 = sum(1 for r in selected if str(r.get("type", "")).upper() == "T2")
    if n_t1 != 10 or n_t2 != 10:
        raise RuntimeError(f"Expected 10 T1 + 10 T2 in next20, got {n_t1} T1 + {n_t2} T2")
    order_next20 = {u: i for i, u in enumerate(next20)}
    order_all40 = {u: i for i, u in enumerate(all40)}

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    next20_file = out_dir / "cup_mem_next20_results.json"

    base_quota_event = threading.Event()
    aux_quota_event = threading.Event()
    shared_embedder = CachedOpenRouterEmbedder(
        model=args.embedding_model,
        api_key=aux_api_key,
        base_url=args.aux_base_url,
        cache_db_path=ROOT / args.emb_cache_db,
        quota_event=aux_quota_event,
    )

    results_by_uid: Dict[str, Dict[str, Any]] = {}
    if next20_file.exists():
        for rec in json.loads(next20_file.read_text(encoding="utf-8")):
            if rec.get("uid") in order_next20:
                results_by_uid[rec["uid"]] = rec
    pending = [it for it in selected if str(it["uid"]) not in results_by_uid]
    print(
        f"=== [B2-a CUP-Mem +20 -> N=40] target=20 (10 T1 + 10 T2), resume={len(results_by_uid)}, pending={len(pending)}, workers={args.workers} ===",
        flush=True,
    )

    write_lock = threading.Lock()
    quota_paused = False
    t_start = time.perf_counter()

    def _proc(item: Dict[str, Any]) -> Dict[str, Any]:
        if base_quota_event.is_set() or aux_quota_event.is_set():
            raise QuotaExhaustedError("Quota already exhausted.")
        jllm = Step5TrackedLLM(
            model=args.judge_model,
            api_key=aux_api_key,
            base_url=args.aux_base_url,
            quota_event=aux_quota_event,
            channel_name="openrouter_judge",
        )
        rec = run_arm_cup_mem(
            item,
            model=args.base_model,
            api_key=base_api_key,
            base_url=args.base_url,
            embedder=shared_embedder,
            session_mode="full",
            cache_dir=out_dir / ".cup_cache",
            quota_event=base_quota_event,
        )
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
                    print(f"  [QUOTA_PAUSE] cup_mem {uid[:8]}: {qe}", flush=True)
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
                    print(f"  [ERROR] cup_mem {uid[:8]}: {exc}", flush=True)
                    continue
                with write_lock:
                    results_by_uid[rec["uid"]] = rec
                    ordered = sorted(results_by_uid.values(), key=lambda r: order_next20[r["uid"]])
                    atomic_write_json(next20_file, ordered)
                    st = summarize_arm(ordered)
                    usd = estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model)
                    j = rec["judge"]
                    print(
                        f"  [cup_mem_next20] {len(ordered)}/20 uid={uid[:8]} ({rec['type']}) "
                        f"SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} IPA={int(j['dim3_eval']['pass'])} "
                        f"| next20_Overall={st['Overall']:.1f}% | next20_Pro~${usd:.2f} | elapsed={(time.perf_counter()-t_start)/60:.1f}m",
                        flush=True,
                    )

    ordered_next20 = sorted(results_by_uid.values(), key=lambda r: order_next20[r["uid"]])
    next20_sum = summarize_arm(ordered_next20) if ordered_next20 else {}
    if next20_sum:
        next20_sum["n_target"] = 20
        next20_sum["complete"] = len(ordered_next20) == 20
        next20_sum["est_base_usd"] = round(
            estimate_cost_usd(next20_sum["prompt_tokens"], next20_sum["completion_tokens"], args.base_model), 4
        )

    # Merge with existing Step 5 cup_mem_20 into N=40 combined artifact
    prev_path = ROOT / args.prev_cupmem20_json
    merged_sum: Dict[str, Any] = {}
    if prev_path.exists():
        prev_recs = json.loads(prev_path.read_text(encoding="utf-8"))
        merged_map = {r["uid"]: r for r in prev_recs if r.get("uid") in order_all40}
        for r in ordered_next20:
            merged_map[r["uid"]] = r
        merged_ordered = sorted(merged_map.values(), key=lambda r: order_all40[r["uid"]])
        atomic_write_json(out_dir / "cup_mem_n40_merged_results.json", merged_ordered)
        merged_sum = summarize_arm(merged_ordered)
        merged_sum["n_target"] = 40
        merged_sum["complete"] = len(merged_ordered) == 40
        merged_sum["est_base_usd"] = round(
            estimate_cost_usd(merged_sum["prompt_tokens"], merged_sum["completion_tokens"], args.base_model), 4
        )

    summary = {
        "meta": {
            "task": "Step7_B2a_CUPMem_N20_to_N40",
            "base_model": args.base_model,
            "base_url": args.base_url,
            "judge_model": args.judge_model,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "status": "PAUSED_QUOTA_EXHAUSTED" if quota_paused else ("COMPLETE" if len(ordered_next20) == 20 else "PARTIAL"),
        "next20": next20_sum,
        "merged_n40": merged_sum,
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(f"--> [B2-a CUP-Mem DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)


if __name__ == "__main__":
    main()
