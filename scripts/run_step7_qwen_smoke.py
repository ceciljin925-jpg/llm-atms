"""Step 7 Pre-Flight Smoke Check for Open-Weight Model (qwen/qwen3-235b-a22b-2507) on STALE Dev-Val-10 (2 scenarios).

Strictly uses ONLY already-seen Dev-Val-10 (offset=5, first 1 T1 + 1 T2 = 2 scenarios, 0 Locked Test touch)
to verify:
  1. JSON structured-output stability across Call 2A, Stage 2 Merge Confirm, Call 2B Conflict Audit, and Channel 2 Router
     (zero / near-zero `_raw_parse_error` rate).
  2. Real input/output token consumption & cost per 50-session scenario (confirming no hidden thinking bloat).
  3. Healthy Layer 3 graph suspension rate and valid end-to-end SR/PR/IPA evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import AblationConfig, LLMATMSConfig
from llm_atms.pipeline import LLMATMSPipeline
from scripts.run_step3a_dev_eval import select_sessions, summarize_arm
from scripts.run_step5_stale_eval import judge_stale_sample
from scripts.step5_api_utils import (
    BudgetTracker,
    CachedOpenRouterEmbedder,
    Step5TrackedLLM,
    atomic_write_json,
    estimate_cost_usd,
)
from scripts.verify_freeze_manifest import verify_freeze_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="2-scenario JSON stability & cost smoke test on STALE Dev-Val-10.")
    parser.add_argument("--dev-json", type=str, default="data/STALE/dev_60.json")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument("--base-model", type=str, default="qwen/qwen3-235b-a22b-2507")
    parser.add_argument("--base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--max-budget-usd", type=float, default=1.0)
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {freeze_info['method_version']}", flush=True)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing env var {args.api_key_env}")

    dev_path = ROOT / args.dev_json
    alt_dev_path = ROOT / "data/STALE/dev_60_full.json"
    if dev_path.exists():
        dev_items = json.loads(dev_path.read_text(encoding="utf-8"))
    elif alt_dev_path.exists():
        dev_items = json.loads(alt_dev_path.read_text(encoding="utf-8"))
    else:
        split = json.loads((ROOT / "data/STALE/split_manifest.json").read_text(encoding="utf-8"))
        dev_uids = list(split["dev_uids"])
        dev_set = set(dev_uids)
        all_recs = json.loads((ROOT / "data/STALE/T1_T2_400_FULL.json").read_text(encoding="utf-8"))
        by_uid = {str(r["uid"]): r for r in all_recs if str(r["uid"]) in dev_set}
        dev_items = [by_uid[u] for u in dev_uids]
        del all_recs, by_uid
    t1s = [x for x in dev_items if str(x.get("type", "")).upper() == "T1"]
    t2s = [x for x in dev_items if str(x.get("type", "")).upper() == "T2"]
    # Strictly Dev-Val-10 slice (offset=5): take index 5 from T1 and index 5 from T2
    selected = [t1s[5], t2s[5]]

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    emb_db = Path(args.emb_cache_db)
    if not emb_db.is_absolute():
        emb_db = ROOT / emb_db

    quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=args.max_budget_usd)
    embedder = CachedOpenRouterEmbedder(
        model=args.embedding_model,
        api_key=api_key,
        base_url=args.base_url,
        cache_db_path=emb_db,
        quota_event=quota_event,
    )

    cfg = LLMATMSConfig(
        ablation=AblationConfig(),
        budget=LLMATMSConfig().budget,
        use_llm_merge_confirmation=True,
        allow_remote_api_calls=True,
    )

    records: List[Dict[str, Any]] = []
    tag_stats: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()

    for item in selected:
        llm = Step5TrackedLLM(
            model=args.base_model,
            api_key=api_key,
            base_url=args.base_url,
            quota_event=quota_event,
            budget_tracker=budget_tracker,
            channel_name="smoke_openrouter",
        )
        judge_llm = Step5TrackedLLM(
            model=args.judge_model,
            api_key=api_key,
            base_url=args.base_url,
            quota_event=quota_event,
            budget_tracker=budget_tracker,
            channel_name="smoke_judge",
        )
        pipe = LLMATMSPipeline(config=cfg, llm=llm, embedder=embedder)
        res = pipe.run_stale_sample(item, session_mode="full")
        res["type"] = item.get("type", "")
        res["usage"] = llm.usage_summary()
        res["judge"] = judge_stale_sample(item, res, judge_llm=judge_llm)
        res["judge_usage"] = judge_llm.usage_summary()

        for cr in llm.call_records:
            tg = cr["tag"]
            st = tag_stats.setdefault(tg, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "elapsed_sec": 0.0, "errors": 0})
            st["calls"] += 1
            st["prompt_tokens"] += cr["prompt_tokens"]
            st["completion_tokens"] += cr["completion_tokens"]
            st["elapsed_sec"] = round(st["elapsed_sec"] + cr["elapsed_sec"], 3)
            if cr.get("error"):
                st["errors"] += 1

        records.append(res)
        gs = res["llm_atms_trace"]["final_graph_stats"]
        u = res["usage"]
        cost = estimate_cost_usd(u["prompt_tokens"], u["completion_tokens"], args.base_model)
        j = res["judge"]
        susp_pct = (gs["suspended_memories"] / max(1, gs["derived_memories"])) * 100.0
        print(
            f"[SMOKE] uid={item['uid'][:8]} ({item['type']}) SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} "
            f"IPA={int(j['dim3_eval']['pass'])} | calls={u['calls']} in={u['prompt_tokens']} out={u['completion_tokens']} "
            f"json_err={u['json_parse_errors']} err={u['errors']} | cost=${cost:.4f} | elapsed={u['elapsed_sec']:.1f}s "
            f"| vars={gs['world_state_variables']} mems={gs['derived_memories']} susp={susp_pct:.1f}%",
            flush=True,
        )

    summary = {
        "base_model": args.base_model,
        "n_scenarios": len(records),
        "arm_summary": summarize_arm(records),
        "total_json_parse_errors": sum(r["usage"]["json_parse_errors"] for r in records),
        "total_api_errors": sum(r["usage"]["errors"] for r in records),
        "budget_snapshot": budget_tracker.snapshot(),
        "per_tag_breakdown": tag_stats,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_dir / "smoke_results.json", records)
    atomic_write_json(out_dir / "smoke_summary.json", summary)
    print("\n=== SMOKE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
