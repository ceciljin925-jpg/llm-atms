"""Step 7 Batch B Bonus-A Runner (Zero-Re-Extraction Cache Replays + B1-Test Cross-Judge).

Runs three fast, high-value confirmation waves sequentially (RAM-safe, ~10 min, ~$2.7 total):
  A1: Frozen `v5_full` (System-2 read-time verification) replay on Step 5 STALE S1-60
      cached v4.1 extraction graphs (`runs/step5_s1_stale_n60/.extraction_cache`).
      Enables exact paired head-to-head comparison of frozen `v5_full` vs:
        - frozen `v4.1` on a second independent N=60 set (total N=120 / 360 questions)
        - official `CUP-Mem` on paired N=40 (`s1_60_uids[:40]`)
        - official `Mem0 2.2.1` on paired N=60
  A2: Frozen `v5_full` replay on Step 5 LongMemEval-S Holdout N=140 cached v4.1 graphs
      (`runs/step5_s1_lme_n140/.extraction_cache`), verifying zero degradation & false
      suppression rate on held-out regular recall.
  A3: Independent cross-judge calibration (`anthropic/claude-sonnet-5` via OpenRouter)
      on 30 stratified B1-Test scenario-arm records (10 `v5_full` + 10 `v41_full` +
      10 `v5_noreason`, 5 T1 + 5 T2 each = 90 independent SR/PR/IPA verdicts).

Hard Safeguards:
  - Cryptographically verifies BOTH `freeze_manifest_v41_frozen.json` and `freeze_manifest_v5_frozen.json`.
  - Never modifies any frozen file, never touches the 220 sealed STALE or 219 sealed LME items.
  - Zero silent fallback from OpenAI Pro to OpenRouter (`EXIT_CODE_QUOTA_PAUSED = 42`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import AblationConfig, LLMATMSConfig
from llm_atms_v5 import LLMATMSV5Config, LLMATMSV5Pipeline, V5TriStateConfig
from scripts.generate_freeze_manifest_v5 import verify_v5_freeze_manifest
from scripts.run_step3a_dev_eval import summarize_arm
from scripts.run_step5_cross_judge import cohens_kappa
from scripts.run_step5_lme_eval import judge_lme_sample, summarize_lme_arm
from scripts.run_step5_stale_eval import judge_stale_sample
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

SEED = 20261209


def run_a1_s1_stale60(
    *,
    args: argparse.Namespace,
    base_api_key: str,
    aux_api_key: str,
    shared_embedder: CachedOpenRouterEmbedder,
    base_quota_event: threading.Event,
    aux_quota_event: threading.Event,
    budget_tracker: BudgetTracker,
    v5_freeze: Dict[str, Any],
) -> bool:
    """A1: Replay frozen v5_full on Step 5 STALE S1-60 cached v4.1 extraction graphs."""
    out_dir = ROOT / "runs/step7_bonus_a1_v5_s1_stale60_gpt54mini"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "runs/step5_s1_stale_n60/.extraction_cache"
    manifest = json.loads((ROOT / "data/STALE/locked_test_s1_60_manifest.json").read_text(encoding="utf-8"))
    selected_uids: List[str] = list(manifest["s1_60_uids"])
    records = json.loads((ROOT / "data/STALE/locked_test_s1_60.json").read_text(encoding="utf-8"))
    by_uid = {str(r["uid"]): r for r in records}
    selected_items = [by_uid[u] for u in selected_uids]
    order_map = {u: i for i, u in enumerate(selected_uids)}

    for u in selected_uids:
        if not (cache_dir / f"{u}.json").exists():
            raise FileNotFoundError(f"Missing Step 5 S1-60 cache: {cache_dir / f'{u}.json'}")

    arm_file = out_dir / "v5_full_results.json"
    results_by_uid: Dict[str, Dict[str, Any]] = {}
    if arm_file.exists():
        for rec in json.loads(arm_file.read_text(encoding="utf-8")):
            if rec.get("uid") in order_map:
                results_by_uid[rec["uid"]] = rec
    pending = [it for it in selected_items if str(it["uid"]) not in results_by_uid]
    print(f"\n=== [Bonus A1: S1-60 STALE v5_full Replay] resume={len(results_by_uid)}/60 pending={len(pending)} ===", flush=True)

    budget = LLMATMSConfig().budget
    write_lock = threading.Lock()
    quota_paused = False
    t_start = time.perf_counter()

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
            channel_name="a1_v5_full",
        )
        jllm = Step5TrackedLLM(
            model=args.judge_model,
            api_key=aux_api_key,
            base_url=args.aux_base_url,
            quota_event=aux_quota_event,
            channel_name="openrouter_judge",
        )
        cfg = LLMATMSV5Config(
            ablation=AblationConfig(),
            budget=budget,
            tristate=V5TriStateConfig(),
            use_llm_merge_confirmation=True,
            allow_remote_api_calls=True,
        )
        vllm = ReasoningTrackedLLM(
            reasoning_effort=cfg.tristate.verifier_reasoning_effort,
            model=args.base_model,
            api_key=base_api_key,
            base_url=args.base_url,
            quota_event=base_quota_event,
            budget_tracker=budget_tracker,
            channel_name="a1_v5_full_verifier",
        )
        pipe = LLMATMSV5Pipeline(config=cfg, llm=llm, verifier_llm=vllm, embedder=shared_embedder)
        loaded = json.loads((cache_dir / f"{uid}.json").read_text(encoding="utf-8"))
        rec = pipe.run_stale_sample(item, session_mode="full", extraction_cache=loaded)
        rec["type"] = item.get("type", "")
        rec["usage"] = _merge_usage(llm.usage_summary(), vllm.usage_summary())
        rec["verifier_usage"] = vllm.usage_summary()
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
                    print(f"  [QUOTA_PAUSE] A1 {uid[:8]}: {qe}", flush=True)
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
                    print(f"  [ERROR] A1 {uid[:8]}: {exc}", flush=True)
                    continue
                with write_lock:
                    results_by_uid[rec["uid"]] = rec
                    ordered = sorted(results_by_uid.values(), key=lambda r: order_map[r["uid"]])
                    atomic_write_json(arm_file, ordered)
                    st = summarize_arm(ordered)
                    usd = estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model)
                    j = rec["judge"]
                    print(
                        f"  [A1 v5_full] {len(ordered)}/60 uid={uid[:8]} ({rec['type']}) "
                        f"SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} IPA={int(j['dim3_eval']['pass'])} "
                        f"| cum_Overall={st['Overall']:.1f}% | arm_Pro~${usd:.2f} | elapsed={(time.perf_counter()-t_start)/60:.1f}m",
                        flush=True,
                    )

    ordered_final = sorted(results_by_uid.values(), key=lambda r: order_map[r["uid"]])
    arm_sum = summarize_arm(ordered_final) if ordered_final else {}
    if arm_sum:
        arm_sum["n_target"] = len(selected_items)
        arm_sum["complete"] = len(ordered_final) == len(selected_items)
        arm_sum["est_base_usd"] = round(
            estimate_cost_usd(arm_sum["prompt_tokens"], arm_sum["completion_tokens"], args.base_model), 4
        )
        arm_sum["v5_telemetry"] = _compute_v5_telemetry(ordered_final, is_stale=True)
    summary = {
        "meta": {
            "task": "Step7_BonusA1_V5_S1_STALE_N60_Replay",
            "v5_freeze_verified": v5_freeze,
            "base_model": args.base_model,
            "judge_model": args.judge_model,
            "source_cache_dir": str(cache_dir),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "status": "PAUSED_QUOTA_EXHAUSTED" if quota_paused else ("COMPLETE" if len(ordered_final) == 60 else "PARTIAL"),
        "arms": {"v5_full": arm_sum},
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(f"--> [A1 DONE] {json.dumps(arm_sum, ensure_ascii=False)}", flush=True)

    del records, by_uid, selected_items, results_by_uid, ordered_final
    gc.collect()
    return not quota_paused


def run_a2_s1_lme140(
    *,
    args: argparse.Namespace,
    base_api_key: str,
    aux_api_key: str,
    shared_embedder: CachedOpenRouterEmbedder,
    base_quota_event: threading.Event,
    aux_quota_event: threading.Event,
    budget_tracker: BudgetTracker,
    v5_freeze: Dict[str, Any],
) -> bool:
    """A2: Replay frozen v5_full on Step 5 LongMemEval-S Holdout N=140 cached v4.1 graphs."""
    out_dir = ROOT / "runs/step7_bonus_a2_v5_s1_lme140_gpt54mini"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "runs/step5_s1_lme_n140/.extraction_cache"
    selected_items = json.loads((ROOT / "data/LongMemEval/holdout_s1_140.json").read_text(encoding="utf-8"))
    qids = [str(it["question_id"]) for it in selected_items]
    order_map = {q: i for i, q in enumerate(qids)}

    for q in qids:
        if not (cache_dir / f"{q}.json").exists():
            raise FileNotFoundError(f"Missing Step 5 LME-140 cache: {cache_dir / f'{q}.json'}")

    arm_file = out_dir / "v5_full_results.json"
    results_by_qid: Dict[str, Dict[str, Any]] = {}
    if arm_file.exists():
        for rec in json.loads(arm_file.read_text(encoding="utf-8")):
            if rec.get("question_id") in order_map:
                results_by_qid[rec["question_id"]] = rec
    pending = [it for it in selected_items if str(it["question_id"]) not in results_by_qid]
    print(f"\n=== [Bonus A2: LME-S Holdout N=140 v5_full Replay] resume={len(results_by_qid)}/{len(selected_items)} pending={len(pending)} ===", flush=True)

    budget = LLMATMSConfig().budget
    write_lock = threading.Lock()
    quota_paused = False
    t_start = time.perf_counter()

    def _proc(item: Dict[str, Any]) -> Dict[str, Any]:
        if base_quota_event.is_set() or aux_quota_event.is_set():
            raise QuotaExhaustedError("Quota already exhausted.")
        qid = str(item["question_id"])
        llm = Step5TrackedLLM(
            model=args.base_model,
            api_key=base_api_key,
            base_url=args.base_url,
            quota_event=base_quota_event,
            budget_tracker=budget_tracker,
            channel_name="a2_v5_full",
        )
        jllm = Step5TrackedLLM(
            model=args.judge_model,
            api_key=aux_api_key,
            base_url=args.aux_base_url,
            quota_event=aux_quota_event,
            channel_name="openrouter_judge",
        )
        cfg = LLMATMSV5Config(
            ablation=AblationConfig(),
            budget=budget,
            tristate=V5TriStateConfig(),
            use_llm_merge_confirmation=True,
            allow_remote_api_calls=True,
        )
        vllm = ReasoningTrackedLLM(
            reasoning_effort=cfg.tristate.verifier_reasoning_effort,
            model=args.base_model,
            api_key=base_api_key,
            base_url=args.base_url,
            quota_event=base_quota_event,
            budget_tracker=budget_tracker,
            channel_name="a2_v5_full_verifier",
        )
        pipe = LLMATMSV5Pipeline(config=cfg, llm=llm, verifier_llm=vllm, embedder=shared_embedder)
        loaded = json.loads((cache_dir / f"{qid}.json").read_text(encoding="utf-8"))
        rec = pipe.run_longmemeval_sample(item, extraction_cache=loaded)
        rec["usage"] = _merge_usage(llm.usage_summary(), vllm.usage_summary())
        rec["verifier_usage"] = vllm.usage_summary()
        rec["judge"] = judge_lme_sample(item, rec, judge_llm=jllm)
        rec["judge_usage"] = jllm.usage_summary()
        return rec

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {ex.submit(_proc, it): str(it["question_id"]) for it in pending}
            for fut in concurrent.futures.as_completed(futs):
                qid = futs[fut]
                try:
                    rec = fut.result()
                except QuotaExhaustedError as qe:
                    quota_paused = True
                    print(f"  [QUOTA_PAUSE] A2 {qid[:10]}: {qe}", flush=True)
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
                    print(f"  [ERROR] A2 {qid[:10]}: {exc}", flush=True)
                    continue
                with write_lock:
                    results_by_qid[rec["question_id"]] = rec
                    ordered = sorted(results_by_qid.values(), key=lambda r: order_map[r["question_id"]])
                    atomic_write_json(arm_file, ordered)
                    st = summarize_lme_arm(ordered)
                    usd = estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model)
                    if len(ordered) % 10 == 0 or len(ordered) == len(selected_items):
                        print(
                            f"  [A2 v5_full] {len(ordered)}/{len(selected_items)} qid={qid[:10]} "
                            f"pass={int(rec['judge']['pass'])} | cum_Overall={st['Overall']:.1f}% "
                            f"| arm_Pro~${usd:.2f} | elapsed={(time.perf_counter()-t_start)/60:.1f}m",
                            flush=True,
                        )

    ordered_final = sorted(results_by_qid.values(), key=lambda r: order_map[r["question_id"]])
    arm_sum = summarize_lme_arm(ordered_final) if ordered_final else {}
    if arm_sum:
        arm_sum["n_target"] = len(selected_items)
        arm_sum["complete"] = len(ordered_final) == len(selected_items)
        arm_sum["est_base_usd"] = round(
            estimate_cost_usd(arm_sum["prompt_tokens"], arm_sum["completion_tokens"], args.base_model), 4
        )
        arm_sum["v5_telemetry"] = _compute_v5_telemetry(ordered_final, is_stale=False)
    summary = {
        "meta": {
            "task": "Step7_BonusA2_V5_S1_LME_N140_Replay",
            "v5_freeze_verified": v5_freeze,
            "base_model": args.base_model,
            "judge_model": args.judge_model,
            "source_cache_dir": str(cache_dir),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "status": "PAUSED_QUOTA_EXHAUSTED" if quota_paused else ("COMPLETE" if len(ordered_final) == len(selected_items) else "PARTIAL"),
        "arms": {"v5_full": arm_sum},
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(f"--> [A2 DONE] {json.dumps(arm_sum, ensure_ascii=False)}", flush=True)

    del selected_items, results_by_qid, ordered_final
    gc.collect()
    return not quota_paused


def run_a3_b1test_cross_judge(
    *,
    args: argparse.Namespace,
    aux_api_key: str,
    v5_freeze: Dict[str, Any],
) -> None:
    """A3: Independent Claude Sonnet 5 cross-judge calibration on 30 stratified B1-Test records (90 verdicts)."""
    out_dir = ROOT / "runs/step7_bonus_a3_b1test_cross_judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    b1_dir = ROOT / "runs/step7_b1_v5_blind_n60_gpt54mini"
    meta_records = json.loads((ROOT / "data/STALE/locked_test_b1_v5_60_judge_meta.json").read_text(encoding="utf-8"))
    meta_by_uid = {str(x["uid"]): x for x in meta_records}

    rng = random.Random(SEED)
    target_arms = ["v5_full", "v41_full", "v5_noreason"]
    picked: List[Dict[str, Any]] = []
    for arm in target_arms:
        recs = json.loads((b1_dir / f"{arm}_results.json").read_text(encoding="utf-8"))
        t1 = sorted([r for r in recs if str(r.get("type", "")).upper() == "T1"], key=lambda x: x["uid"])
        t2 = sorted([r for r in recs if str(r.get("type", "")).upper() == "T2"], key=lambda x: x["uid"])
        rng.shuffle(t1)
        rng.shuffle(t2)
        for r in t1[:5] + t2[:5]:
            picked.append({"arm": arm, "uid": r["uid"], "record": r})

    out_file = out_dir / "stale_cross_judge_records.json"
    existing: Dict[str, Dict[str, Any]] = {}
    if out_file.exists():
        for r in json.loads(out_file.read_text(encoding="utf-8")):
            existing[f"{r['arm']}::{r['uid']}"] = r
    pending = [x for x in picked if f"{x['arm']}::{x['uid']}" not in existing]
    print(f"\n=== [Bonus A3: B1-Test Cross-Judge ({args.cross_judge_model})] target={len(picked)} (90 verdicts), resume={len(existing)}, pending={len(pending)} ===", flush=True)

    write_lock = threading.Lock()

    def _audit(entry: Dict[str, Any]) -> Dict[str, Any]:
        uid = entry["uid"]
        arm = entry["arm"]
        rec = entry["record"]
        item = meta_by_uid[uid]
        j_llm = Step5TrackedLLM(
            model=args.cross_judge_model,
            api_key=aux_api_key,
            base_url=args.aux_base_url,
            channel_name="cross_judge_sonnet5_b1",
        )
        cross_eval = judge_stale_sample(item, rec, judge_llm=j_llm)
        return {
            "arm": arm,
            "uid": uid,
            "type": rec.get("type", ""),
            "primary_judge": rec["judge"],
            "cross_judge": cross_eval,
            "cross_judge_usage": j_llm.usage_summary(),
        }

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(5, args.workers))) as ex:
            futs = [ex.submit(_audit, e) for e in pending]
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                res = fut.result()
                with write_lock:
                    existing[f"{res['arm']}::{res['uid']}"] = res
                    atomic_write_json(out_file, list(existing.values()))
                    agree_cnt = sum(
                        int(bool(res["primary_judge"][f"dim{d}_eval"]["pass"]) == bool(res["cross_judge"][f"dim{d}_eval"]["pass"]))
                        for d in (1, 2, 3)
                    )
                    print(f"  [A3 Sonnet-5] {len(existing)}/{len(picked)} {res['arm']} uid={res['uid'][:8]} ({res['type']}) agree={agree_cnt}/3", flush=True)

    ordered = [existing[f"{e['arm']}::{e['uid']}"] for e in picked if f"{e['arm']}::{e['uid']}" in existing]
    atomic_write_json(out_file, ordered)

    all_pairs: List[Tuple[bool, bool]] = []
    by_arm: Dict[str, List[Tuple[bool, bool]]] = defaultdict(list)
    by_dim: Dict[str, List[Tuple[bool, bool]]] = defaultdict(list)
    dim_map = {1: "SR", 2: "PR", 3: "IPA"}
    total_pt = 0
    total_ct = 0
    for r in ordered:
        u = r.get("cross_judge_usage") or {}
        total_pt += int(u.get("prompt_tokens", 0) or 0)
        total_ct += int(u.get("completion_tokens", 0) or 0)
        for d in (1, 2, 3):
            p1 = bool(r["primary_judge"][f"dim{d}_eval"]["pass"])
            p2 = bool(r["cross_judge"][f"dim{d}_eval"]["pass"])
            all_pairs.append((p1, p2))
            by_arm[r["arm"]].append((p1, p2))
            by_dim[dim_map[d]].append((p1, p2))

    # Sonnet 5 nominal pricing ~$3/M in, $15/M out
    est_usd = round(total_pt / 1e6 * 3.0 + total_ct / 1e6 * 15.0, 4)
    summary = {
        "meta": {
            "task": "Step7_BonusA3_B1Test_CrossJudge",
            "v5_freeze_verified": v5_freeze,
            "primary_judge_model": args.judge_model,
            "cross_judge_model": args.cross_judge_model,
            "sampling_seed": SEED,
            "n_records": len(ordered),
            "n_verdicts": len(all_pairs),
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "est_cross_judge_usd": est_usd,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "overall": cohens_kappa(all_pairs),
        "by_arm": {a: cohens_kappa(ps) for a, ps in sorted(by_arm.items())},
        "by_dim": {d: cohens_kappa(ps) for d, ps in sorted(by_dim.items())},
    }
    atomic_write_json(out_dir / "cross_judge_summary.json", summary)
    print(f"--> [A3 DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 7 Batch B Bonus-A (A1 S1-60 v5 + A2 LME-140 v5 + A3 B1-Test Sonnet-5).")
    parser.add_argument("--base-model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--base-api-key-env", type=str, default="OPENAI_PRO_API_KEY")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--cross-judge-model", type=str, default="anthropic/claude-sonnet-5")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--aux-base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--aux-api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    v5_freeze = verify_v5_freeze_manifest()
    print(f"[FREEZE] Verified BOTH v4.1 & v5 100%: {json.dumps(v5_freeze, ensure_ascii=False)}", flush=True)

    base_api_key = os.environ.get(args.base_api_key_env, "").strip()
    aux_api_key = os.environ.get(args.aux_api_key_env, "").strip()
    if not base_api_key or not aux_api_key:
        raise RuntimeError("Missing base or aux API key environment variable.")

    base_quota_event = threading.Event()
    aux_quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=None)
    shared_embedder = CachedOpenRouterEmbedder(
        model=args.embedding_model,
        api_key=aux_api_key,
        base_url=args.aux_base_url,
        cache_db_path=ROOT / args.emb_cache_db,
        quota_event=aux_quota_event,
    )

    ok1 = run_a1_s1_stale60(
        args=args,
        base_api_key=base_api_key,
        aux_api_key=aux_api_key,
        shared_embedder=shared_embedder,
        base_quota_event=base_quota_event,
        aux_quota_event=aux_quota_event,
        budget_tracker=budget_tracker,
        v5_freeze=v5_freeze,
    )
    if not ok1:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)

    ok2 = run_a2_s1_lme140(
        args=args,
        base_api_key=base_api_key,
        aux_api_key=aux_api_key,
        shared_embedder=shared_embedder,
        base_quota_event=base_quota_event,
        aux_quota_event=aux_quota_event,
        budget_tracker=budget_tracker,
        v5_freeze=v5_freeze,
    )
    if not ok2:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)

    run_a3_b1test_cross_judge(
        args=args,
        aux_api_key=aux_api_key,
        v5_freeze=v5_freeze,
    )
    print(f"\n=== BONUS_A_ALL_COMPLETE (budget={json.dumps(budget_tracker.snapshot())}) ===", flush=True)


if __name__ == "__main__":
    main()
