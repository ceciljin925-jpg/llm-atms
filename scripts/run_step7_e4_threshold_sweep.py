"""Step 7 E4: Controlled Single-Variable Merge-Threshold Sensitivity Sweep on STALE Dev-Val-10.

Academic Integrity & Freeze Compliance:
  - Runs STRICTLY on already-seen STALE Dev-Val-10 (offset=5: 5 T1 + 5 T2 = 10 scenarios, 50 full sessions each).
  - ZERO Locked Test touch; verifies `freeze_manifest_v41_frozen.json` 100% intact at startup.
  - Does NOT modify frozen `llm_atms/config.py`; passes `embedding_merge_threshold=theta` via runtime LLMATMSConfig.
  - Sweeps theta_hi in {0.78, 0.80, 0.86, 0.92, 0.96} on the SAME open-weight model (`qwen/qwen3-235b-a22b-2507`)
    to isolate the exact Precision-Recall & Over-Suspension trade-off curve.
  - Atomic per-scenario checkpointing + BudgetTracker hard USD cap.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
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
from scripts.run_step3a_dev_eval import summarize_arm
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


def load_dev_val_10() -> List[Dict[str, Any]]:
    for cand in (ROOT / "data/STALE/dev_60.json", ROOT / "data/STALE/dev_60_full.json"):
        if cand.exists():
            dev_items = json.loads(cand.read_text(encoding="utf-8"))
            break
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
    return t1s[5:10] + t2s[5:10]


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 7 E4: Merge-threshold sensitivity sweep on STALE Dev-Val-10.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument("--thresholds", type=str, default="0.78,0.80,0.86,0.92,0.96")
    parser.add_argument("--base-model", type=str, default="qwen/qwen3-235b-a22b-2507")
    parser.add_argument("--base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-budget-usd", type=float, default=7.0)
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {freeze_info['method_version']}", flush=True)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing env var {args.api_key_env}")

    selected_items = load_dev_val_10()
    order_map = {str(x["uid"]): i for i, x in enumerate(selected_items)}
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_db = Path(args.emb_cache_db)
    if not emb_db.is_absolute():
        emb_db = ROOT / emb_db

    quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=args.max_budget_usd if args.max_budget_usd > 0 else None)
    embedder = CachedOpenRouterEmbedder(
        model=args.embedding_model,
        api_key=api_key,
        base_url=args.base_url,
        cache_db_path=emb_db,
        quota_event=quota_event,
    )

    summary_path = out_dir / "summary.json"
    summary_all: Dict[str, Any] = {
        "meta": {
            "task": "Step7_E4_MergeThreshold_Sensitivity_DevVal10",
            "freeze_version": freeze_info["method_version"],
            "base_model": args.base_model,
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "n_scenarios": len(selected_items),
            "thresholds": thresholds,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "points": {},
    }
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_all["points"].update(prev.get("points", {}))
        except Exception:
            pass

    quota_paused = False
    t0 = time.perf_counter()

    for theta in thresholds:
        if quota_event.is_set():
            quota_paused = True
            break
        key = f"theta_{theta:.2f}"
        arm_file = out_dir / f"{key}_results.json"
        results_by_uid: Dict[str, Dict[str, Any]] = {}
        if arm_file.exists():
            for rec in json.loads(arm_file.read_text(encoding="utf-8")):
                if rec.get("uid") in order_map:
                    results_by_uid[rec["uid"]] = rec
        pending = [it for it in selected_items if it["uid"] not in results_by_uid]
        print(f"\n=== [E4] Running {key} (done={len(results_by_uid)}/{len(selected_items)}) ===", flush=True)

        write_lock = threading.Lock()

        def _run_one(item: Dict[str, Any]) -> Dict[str, Any]:
            if quota_event.is_set():
                raise QuotaExhaustedError("Budget/quota reached.")
            llm = Step5TrackedLLM(
                model=args.base_model,
                api_key=api_key,
                base_url=args.base_url,
                quota_event=quota_event,
                budget_tracker=budget_tracker,
                channel_name=f"e4_{key}",
            )
            jllm = Step5TrackedLLM(
                model=args.judge_model,
                api_key=api_key,
                base_url=args.base_url,
                quota_event=quota_event,
                budget_tracker=budget_tracker,
                channel_name="e4_judge",
            )
            cfg = LLMATMSConfig(
                ablation=AblationConfig(),
                budget=LLMATMSConfig().budget,
                embedding_merge_threshold=theta,
                use_llm_merge_confirmation=True,
                allow_remote_api_calls=True,
            )
            pipe = LLMATMSPipeline(config=cfg, llm=llm, embedder=embedder)
            out = pipe.run_stale_sample(item, session_mode="full")
            out["type"] = item.get("type", "")
            out["theta_hi"] = theta
            out["usage"] = llm.usage_summary()
            out["merge_confirm_calls"] = sum(1 for c in llm.call_records if c["tag"] == "merge_confirm")
            out["judge"] = judge_stale_sample(item, out, judge_llm=jllm)
            out["judge_usage"] = jllm.usage_summary()
            return out

        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = {ex.submit(_run_one, it): it["uid"] for it in pending}
                for fut in concurrent.futures.as_completed(futs):
                    uid = futs[fut]
                    try:
                        rec = fut.result()
                    except QuotaExhaustedError as qe:
                        quota_paused = True
                        print(f"  [QUOTA_PAUSE] {key} uid={uid[:8]}: {qe}", flush=True)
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
                        print(f"  [ERROR] {key} uid={uid[:8]}: {exc}", flush=True)
                        continue
                    with write_lock:
                        results_by_uid[rec["uid"]] = rec
                        ordered = sorted(results_by_uid.values(), key=lambda r: order_map[r["uid"]])
                        atomic_write_json(arm_file, ordered)
                        gs = rec["llm_atms_trace"]["final_graph_stats"]
                        sr = gs["suspended_memories"] / max(1, gs["derived_memories"]) * 100.0
                        j = rec["judge"]
                        print(
                            f"  [{key}] {len(ordered)}/{len(selected_items)} uid={uid[:8]} "
                            f"SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} IPA={int(j['dim3_eval']['pass'])} "
                            f"| vars={gs['world_state_variables']} mems={gs['derived_memories']} susp={sr:.1f}% "
                            f"| merge_calls={rec['merge_confirm_calls']} | spent=${budget_tracker.snapshot()['spent_usd']:.2f}",
                            flush=True,
                        )

        ordered_final = sorted(results_by_uid.values(), key=lambda r: order_map[r["uid"]])
        if ordered_final:
            atomic_write_json(arm_file, ordered_final)
            st = summarize_arm(ordered_final)
            vars_l = [r["llm_atms_trace"]["final_graph_stats"]["world_state_variables"] for r in ordered_final]
            mems_l = [r["llm_atms_trace"]["final_graph_stats"]["derived_memories"] for r in ordered_final]
            susp_l = [
                r["llm_atms_trace"]["final_graph_stats"]["suspended_memories"]
                / max(1, r["llm_atms_trace"]["final_graph_stats"]["derived_memories"])
                * 100.0
                for r in ordered_final
            ]
            mc_l = [r.get("merge_confirm_calls", 0) for r in ordered_final]
            st["theta_hi"] = theta
            st["vars_mean"] = round(statistics.mean(vars_l), 2)
            st["mems_mean"] = round(statistics.mean(mems_l), 2)
            st["suspension_rate_pct_mean"] = round(statistics.mean(susp_l), 2)
            st["merge_confirm_calls_mean"] = round(statistics.mean(mc_l), 2)
            st["est_base_usd"] = round(estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model), 4)
            st["complete"] = len(ordered_final) == len(selected_items)
            summary_all["points"][key] = st
            print(f"--> Summary [{key}]: Overall={st['Overall']}% (SR={st['All_SR']}/PR={st['All_PR']}/IPA={st['All_IPA']}), vars={st['vars_mean']}, susp={st['suspension_rate_pct_mean']}%, merge_calls={st['merge_confirm_calls_mean']}", flush=True)

        summary_all["meta"]["updated_utc"] = datetime.now(timezone.utc).isoformat()
        summary_all["budget_snapshot"] = budget_tracker.snapshot()
        atomic_write_json(summary_path, summary_all)
        if quota_paused:
            break

    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)
    print(f"\n[E4 COMPLETE] elapsed={(time.perf_counter()-t0)/60:.1f}m summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
