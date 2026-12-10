"""Step 7 Batch B1-Dev: Isolated v5 Tri-State Conflict Verification Dev Runner.

Strict Academic Integrity & Zero-Leakage Guarantees:
  1. Cryptographically verifies frozen v4.1 freeze manifest (never modifies llm_atms/).
  2. Strict Dev-only isolation:
       - STALE: verifies every UID is strictly inside split_manifest['dev_uids'] and NOT in locked_test_uids.
       - LongMemEval: verifies every question_id is strictly inside development_ids.json and NOT in holdout_ids.json.
  3. Dual-channel API routing:
       - Base LLM (gpt-5.4-mini) -> direct OpenAI (https://api.openai.com/v1, OPENAI_PRO_API_KEY)
       - Embeddings (all-minilm-l6-v2) & Judge (gemini-3.1-flash-lite) -> OpenRouter (OPENROUTER_API_KEY)
  4. Atomic per-item checkpointing + graceful quota pause (EXIT_CODE_QUOTA_PAUSED = 42, zero fallback).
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
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import AblationConfig, LLMATMSConfig
from llm_atms_v5 import LLMATMSV5Config, LLMATMSV5Pipeline, V5TriStateConfig
from scripts.run_longmemeval_dev_eval import summarize_lme_arm
from scripts.run_step3a_dev_eval import summarize_arm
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


class ReasoningTrackedLLM(Step5TrackedLLM):
    """Subclass of Step5TrackedLLM enabling native OpenAI `reasoning_effort` (omitting temperature)
    for System-2 read-time conflict verification on the exact same backbone model."""

    def __init__(self, *, reasoning_effort: str = "medium", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.reasoning_effort = reasoning_effort

    def _call(self, *, system_prompt: str, user_prompt: str, json_mode: bool, tag: str) -> str:
        import random

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            if self.quota_event is not None and self.quota_event.is_set():
                raise QuotaExhaustedError(f"[{self.channel_name}] Aborted before call ({tag}): quota_event set.")
            if self.budget_tracker is not None and self.budget_tracker.is_exceeded():
                if self.quota_event is not None:
                    self.quota_event.set()
                raise QuotaExhaustedError(f"[{self.channel_name}] Hard USD budget cap reached.")
            t0 = time.perf_counter()
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "reasoning_effort": self.reasoning_effort,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = self.client.chat.completions.create(**kwargs)
                elapsed = time.perf_counter() - t0
                content = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                pt_details = getattr(usage, "prompt_tokens_details", None)
                cached_pt = int(getattr(pt_details, "cached_tokens", 0) or 0) if pt_details is not None else 0
                if self.budget_tracker is not None:
                    self.budget_tracker.add_usage(pt, ct, self.model)
                self.call_records.append(
                    {
                        "tag": tag,
                        "model": self.model,
                        "reasoning_effort": self.reasoning_effort,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "cached_prompt_tokens": cached_pt,
                        "total_tokens": pt + ct,
                        "elapsed_sec": round(elapsed, 3),
                    }
                )
                return content
            except Exception as e:
                if is_quota_exhausted_error(e):
                    if self.quota_event is not None:
                        self.quota_event.set()
                    raise QuotaExhaustedError(f"[{self.channel_name}] Hard quota exhausted on {tag}: {e}") from e
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(30.0, (1.8 ** attempt) + random.uniform(0.2, 1.2)))
        raise RuntimeError(f"[{self.channel_name}] Reasoning LLM call failed ({tag}): {last_err}")


def _merge_usage(u1: Dict[str, Any], u2: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "calls": int(u1.get("calls", 0)) + int(u2.get("calls", 0)),
        "prompt_tokens": int(u1.get("prompt_tokens", 0)) + int(u2.get("prompt_tokens", 0)),
        "completion_tokens": int(u1.get("completion_tokens", 0)) + int(u2.get("completion_tokens", 0)),
        "cached_prompt_tokens": int(u1.get("cached_prompt_tokens", 0)) + int(u2.get("cached_prompt_tokens", 0)),
        "total_tokens": int(u1.get("total_tokens", 0)) + int(u2.get("total_tokens", 0)),
        "elapsed_sec": round(float(u1.get("elapsed_sec", 0.0)) + float(u2.get("elapsed_sec", 0.0)), 3),
        "errors": int(u1.get("errors", 0)) + int(u2.get("errors", 0)),
        "json_parse_errors": int(u1.get("json_parse_errors", 0)) + int(u2.get("json_parse_errors", 0)),
    }


def _select_stale_devval10(dev_records: List[Dict[str, Any]], split: Dict[str, Any]) -> List[Dict[str, Any]]:
    dev_set = set(split["dev_uids"])
    locked_set = set(split["locked_test_uids"])
    t1 = [r for r in dev_records if str(r.get("type", "")).upper() == "T1"]
    t2 = [r for r in dev_records if str(r.get("type", "")).upper() == "T2"]
    selected = t1[5:10] + t2[5:10]
    if len(selected) != 10:
        raise RuntimeError(f"Expected 10 Dev-Val-10 scenarios, got {len(selected)}")
    for r in selected:
        uid = str(r["uid"])
        if uid not in dev_set or uid in locked_set:
            raise RuntimeError(f"DEV ISOLATION BREACH: uid={uid}")
    return selected


def _v5_config_for_arm(arm: str) -> LLMATMSV5Config:
    base_budget = LLMATMSConfig().budget
    if arm == "v5_full":
        ts = V5TriStateConfig(
            enable_tristate_audit=True,
            enable_readtime_verifier=True,
            enable_cross_date_tension_trigger=True,
        )
    elif arm == "v51_full":
        ts = V5TriStateConfig(
            enable_tristate_audit=False,
            enable_readtime_verifier=True,
            enable_cross_date_tension_trigger=True,
            enable_counter_evidence_router=False,
            include_ch1_in_verifier_bundle=True,
            enable_private_newer_lookahead=True,
        )
    elif arm == "v51_router_only":
        ts = V5TriStateConfig(
            enable_tristate_audit=False,
            enable_readtime_verifier=False,
            enable_cross_date_tension_trigger=False,
            enable_counter_evidence_router=True,
            include_ch1_in_verifier_bundle=False,
        )
    elif arm == "v5_readtime_only":
        ts = V5TriStateConfig(
            enable_tristate_audit=False,
            enable_readtime_verifier=True,
            enable_cross_date_tension_trigger=True,
        )
    elif arm == "v5_no_verifier":
        ts = V5TriStateConfig(
            enable_tristate_audit=True,
            enable_readtime_verifier=False,
            enable_cross_date_tension_trigger=False,
        )
    elif arm == "v5_no_crossdate":
        ts = V5TriStateConfig(
            enable_tristate_audit=True,
            enable_readtime_verifier=True,
            enable_cross_date_tension_trigger=False,
        )
    else:
        raise ValueError(f"Unknown v5 dev arm: {arm}")
    return LLMATMSV5Config(
        ablation=AblationConfig(),
        budget=base_budget,
        tristate=ts,
        use_llm_merge_confirmation=True,
        allow_remote_api_calls=True,
    )


def _compute_v5_telemetry(records: List[Dict[str, Any]], *, is_stale: bool) -> Dict[str, Any]:
    if not records:
        return {}
    susp_rates: List[float] = []
    pc_edges: List[int] = []
    q_total = 0
    q_triggered = 0
    ver_sup = 0
    ver_pot = 0
    ver_act = 0
    for rec in records:
        tr = rec.get("llm_atms_trace", {})
        gs = tr.get("final_graph_stats", {})
        dm = int(gs.get("derived_memories", 0) or 0)
        sm = int(gs.get("suspended_memories", 0) or 0)
        if dm > 0:
            susp_rates.append(sm / dm)
        pc_edges.append(int(gs.get("total_potential_conflict_edges", 0) or 0))
        if is_stale:
            qtraces = tr.get("query_traces", {})
            for dk in ("dim1", "dim2", "dim3"):
                rv = qtraces.get(dk, {}).get("readout", {}).get("readtime_verification", {})
                q_total += 1
                if rv.get("triggered"):
                    q_triggered += 1
                ver_sup += int(rv.get("verified_superseded_count", 0) or 0)
                ver_pot += int(rv.get("kept_potential_count", 0) or 0)
                ver_act += int(rv.get("dismissed_active_count", 0) or 0)
        else:
            rv = tr.get("readout", {}).get("readtime_verification", {})
            q_total += 1
            if rv.get("triggered"):
                q_triggered += 1
            ver_sup += int(rv.get("verified_superseded_count", 0) or 0)
            ver_pot += int(rv.get("kept_potential_count", 0) or 0)
            ver_act += int(rv.get("dismissed_active_count", 0) or 0)
    return {
        "mean_suspension_rate_pct": round(100.0 * sum(susp_rates) / max(1, len(susp_rates)), 2),
        "mean_potential_conflict_edges": round(sum(pc_edges) / max(1, len(pc_edges)), 2),
        "queries_total": q_total,
        "verifier_triggered_queries": q_triggered,
        "verifier_trigger_rate_pct": round(100.0 * q_triggered / max(1, q_total), 2),
        "verified_superseded_pairs": ver_sup,
        "kept_potential_pairs": ver_pot,
        "dismissed_active_pairs": ver_act,
    }


def run_stale_devval10(args: argparse.Namespace) -> None:
    split = json.loads((ROOT / "data/STALE/split_manifest.json").read_text(encoding="utf-8"))
    dev_records = json.loads((ROOT / "data/STALE/dev_60_full.json").read_text(encoding="utf-8"))
    selected = _select_stale_devval10(dev_records, split)
    order_map = {str(r["uid"]): i for i, r in enumerate(selected)}

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    v5_cache_dir = out_dir / ".extraction_cache"
    v41_cache_dir = ROOT / args.v41_cache_dir

    base_api_key = os.environ.get(args.base_api_key_env, "").strip()
    aux_api_key = os.environ.get(args.aux_api_key_env, "").strip()
    if not base_api_key or not aux_api_key:
        raise RuntimeError("Missing base or aux API key environment variable.")

    base_quota_event = threading.Event()
    aux_quota_event = threading.Event()
    budget_tracker = BudgetTracker(max_usd=args.max_budget_usd if args.max_budget_usd > 0 else None)
    emb_db = ROOT / args.emb_cache_db
    shared_embedder = CachedOpenRouterEmbedder(
        model=args.embedding_model,
        api_key=aux_api_key,
        base_url=args.aux_base_url,
        cache_db_path=emb_db,
        quota_event=aux_quota_event,
    )

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary_path = out_dir / "summary.json"
    summary_all: Dict[str, Any] = {
        "meta": {
            "task": "Step7_B1_Dev_STALE_DevVal10",
            "base_model": args.base_model,
            "base_url": args.base_url,
            "judge_model": args.judge_model,
            "embedding_model": args.embedding_model,
            "n_scenarios": len(selected),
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
        pending = [it for it in selected if it["uid"] not in results_by_uid]
        print(f"\n=== [B1-Dev STALE Dev-Val-10] Arm={arm} resume={len(results_by_uid)}/{len(selected)} pending={len(pending)} ===", flush=True)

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
                channel_name=f"v5_{arm}",
            )
            jllm = Step5TrackedLLM(
                model=args.judge_model,
                api_key=aux_api_key,
                base_url=args.aux_base_url,
                quota_event=aux_quota_event,
                channel_name="openrouter_judge",
            )
            cfg = _v5_config_for_arm(arm)
            vllm = (
                ReasoningTrackedLLM(
                    reasoning_effort=args.verifier_reasoning_effort,
                    model=args.base_model,
                    api_key=base_api_key,
                    base_url=args.base_url,
                    quota_event=base_quota_event,
                    budget_tracker=budget_tracker,
                    channel_name=f"v5_{arm}_verifier",
                )
                if args.verifier_reasoning_effort.strip()
                else None
            )
            pipe = LLMATMSV5Pipeline(config=cfg, llm=llm, verifier_llm=vllm, embedder=shared_embedder)

            loaded_cache = None
            save_cache = False
            cache_path = v5_cache_dir / f"{uid}.json"
            if arm in {"v5_readtime_only", "v51_full", "v51_router_only"}:
                p = v41_cache_dir / f"{uid}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing v4.1 Dev-Val-10 cache: {p}")
                loaded_cache = json.loads(p.read_text(encoding="utf-8"))
            elif arm == "v5_full":
                if cache_path.exists():
                    loaded_cache = json.loads(cache_path.read_text(encoding="utf-8"))
                else:
                    save_cache = True
            else:
                if not cache_path.exists():
                    raise FileNotFoundError(f"Missing v5_full cache for ablation {arm}: {cache_path}")
                loaded_cache = json.loads(cache_path.read_text(encoding="utf-8"))

            rec = pipe.run_stale_sample(item, session_mode="full", extraction_cache=loaded_cache)
            if save_cache:
                atomic_write_json(cache_path, pipe.export_extraction_cache(), indent=None)
            rec["type"] = item.get("type", "")
            rec["usage"] = _merge_usage(llm.usage_summary(), vllm.usage_summary()) if vllm is not None else llm.usage_summary()
            if vllm is not None:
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
                        j = rec["judge"]
                        usd = estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model)
                        print(
                            f"  [{arm}] {len(ordered)}/{len(selected)} uid={uid[:8]} ({rec['type']}) "
                            f"SR={int(j['dim1_eval']['pass'])} PR={int(j['dim2_eval']['pass'])} IPA={int(j['dim3_eval']['pass'])} "
                            f"| cum_Overall={st['Overall']:.1f}% | arm_Pro~${usd:.2f} | elapsed={(time.perf_counter()-t_start)/60:.1f}m",
                            flush=True,
                        )

        ordered_final = sorted(results_by_uid.values(), key=lambda r: order_map[r["uid"]])
        if ordered_final:
            atomic_write_json(arm_file, ordered_final)
            arm_sum = summarize_arm(ordered_final)
            arm_sum["n_target"] = len(selected)
            arm_sum["complete"] = len(ordered_final) == len(selected)
            arm_sum["est_base_usd"] = round(
                estimate_cost_usd(arm_sum["prompt_tokens"], arm_sum["completion_tokens"], args.base_model), 4
            )
            arm_sum["v5_telemetry"] = _compute_v5_telemetry(ordered_final, is_stale=True)
            summary_all["arms"][arm] = arm_sum
            print(f"--> Summary [{arm}]: {json.dumps(arm_sum, ensure_ascii=False)}", flush=True)
        summary_all["meta"]["updated_utc"] = datetime.now(timezone.utc).isoformat()
        summary_all["status"] = "PAUSED_QUOTA_EXHAUSTED" if quota_paused else "RUNNING"
        atomic_write_json(summary_path, summary_all)
        if quota_paused:
            break

    summary_all["status"] = "PAUSED_QUOTA_EXHAUSTED" if quota_paused else "COMPLETE"
    summary_all["budget_snapshot"] = budget_tracker.snapshot()
    atomic_write_json(summary_path, summary_all)
    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)


def run_lme_dev(args: argparse.Namespace) -> None:
    dev_ids_obj = json.loads((ROOT / "data/LongMemEval/development_ids.json").read_text(encoding="utf-8"))
    holdout_ids_obj = json.loads((ROOT / "data/LongMemEval/holdout_ids.json").read_text(encoding="utf-8"))
    dev_id_set = set(dev_ids_obj["question_ids"] if isinstance(dev_ids_obj, dict) else dev_ids_obj)
    holdout_id_set = set(holdout_ids_obj["question_ids"] if isinstance(holdout_ids_obj, dict) else holdout_ids_obj)

    all_dev71 = json.loads((ROOT / "data/LongMemEval/dev_71.json").read_text(encoding="utf-8"))
    by_qid = {str(x["question_id"]): x for x in all_dev71}
    if args.task == "lme_dev21_full":
        d21 = json.loads((ROOT / "data/LongMemEval/dev_21_ids.json").read_text(encoding="utf-8"))
        qids = list(d21["question_ids"])
        arm = "v5_full"
        use_v41_cache = False
    else:
        qids = [str(x["question_id"]) for x in all_dev71]
        arm = "v5_readtime_only"
        use_v41_cache = True

    for qid in qids:
        if qid not in dev_id_set or qid in holdout_id_set:
            raise RuntimeError(f"LME DEV ISOLATION BREACH: qid={qid}")
    selected = [by_qid[q] for q in qids]
    order_map = {q: i for i, q in enumerate(qids)}

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    v5_cache_dir = out_dir / ".extraction_cache"
    v41_cache_dir = ROOT / args.v41_cache_dir

    base_api_key = os.environ.get(args.base_api_key_env, "").strip()
    aux_api_key = os.environ.get(args.aux_api_key_env, "").strip()
    if not base_api_key or not aux_api_key:
        raise RuntimeError("Missing base or aux API key environment variable.")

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

    arm_file = out_dir / f"{arm}_results.json"
    results_by_qid: Dict[str, Dict[str, Any]] = {}
    if arm_file.exists():
        for rec in json.loads(arm_file.read_text(encoding="utf-8")):
            if rec.get("question_id") in order_map:
                results_by_qid[rec["question_id"]] = rec
    pending = [it for it in selected if str(it["question_id"]) not in results_by_qid]
    print(f"\n=== [B1-Dev {args.task}] Arm={arm} resume={len(results_by_qid)}/{len(selected)} pending={len(pending)} ===", flush=True)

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
            channel_name=f"lme_{arm}",
        )
        jllm = Step5TrackedLLM(
            model=args.judge_model,
            api_key=aux_api_key,
            base_url=args.aux_base_url,
            quota_event=aux_quota_event,
            channel_name="openrouter_judge",
        )
        cfg = _v5_config_for_arm(arm)
        vllm = (
            ReasoningTrackedLLM(
                reasoning_effort=args.verifier_reasoning_effort,
                model=args.base_model,
                api_key=base_api_key,
                base_url=args.base_url,
                quota_event=base_quota_event,
                budget_tracker=budget_tracker,
                channel_name=f"lme_{arm}_verifier",
            )
            if args.verifier_reasoning_effort.strip()
            else None
        )
        pipe = LLMATMSV5Pipeline(config=cfg, llm=llm, verifier_llm=vllm, embedder=shared_embedder)

        loaded_cache = None
        save_cache = False
        cache_path = v5_cache_dir / f"{qid}.json"
        if use_v41_cache:
            p = v41_cache_dir / f"{qid}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing LME v4.1 cache: {p}")
            loaded_cache = json.loads(p.read_text(encoding="utf-8"))
        else:
            if cache_path.exists():
                loaded_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            else:
                save_cache = True

        rec = pipe.run_longmemeval_sample(item, extraction_cache=loaded_cache)
        if save_cache:
            atomic_write_json(cache_path, pipe.export_extraction_cache(), indent=None)
        rec["usage"] = _merge_usage(llm.usage_summary(), vllm.usage_summary()) if vllm is not None else llm.usage_summary()
        if vllm is not None:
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
                    print(f"  [QUOTA_PAUSE] {arm} {qid[:10]}: {qe}", flush=True)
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
                    print(f"  [ERROR] {arm} {qid[:10]}: {exc}", flush=True)
                    continue
                with write_lock:
                    results_by_qid[rec["question_id"]] = rec
                    ordered = sorted(results_by_qid.values(), key=lambda r: order_map[r["question_id"]])
                    atomic_write_json(arm_file, ordered)
                    st = summarize_lme_arm(ordered)
                    usd = estimate_cost_usd(st["prompt_tokens"], st["completion_tokens"], args.base_model)
                    print(
                        f"  [{args.task}] {len(ordered)}/{len(selected)} qid={qid[:10]} "
                        f"pass={int(rec['judge']['pass'])} | cum_Overall={st['Overall']:.1f}% "
                        f"| arm_Pro~${usd:.2f} | elapsed={(time.perf_counter()-t_start)/60:.1f}m",
                        flush=True,
                    )

    ordered_final = sorted(results_by_qid.values(), key=lambda r: order_map[r["question_id"]])
    arm_sum = summarize_lme_arm(ordered_final) if ordered_final else {}
    if arm_sum:
        arm_sum["n_target"] = len(selected)
        arm_sum["complete"] = len(ordered_final) == len(selected)
        arm_sum["est_base_usd"] = round(
            estimate_cost_usd(arm_sum["prompt_tokens"], arm_sum["completion_tokens"], args.base_model), 4
        )
        arm_sum["v5_telemetry"] = _compute_v5_telemetry(ordered_final, is_stale=False)
    summary = {
        "meta": {
            "task": f"Step7_B1_Dev_{args.task}",
            "base_model": args.base_model,
            "judge_model": args.judge_model,
            "n_target": len(selected),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "status": "PAUSED_QUOTA_EXHAUSTED" if quota_paused else "COMPLETE",
        "budget_snapshot": budget_tracker.snapshot(),
        "arms": {arm: arm_sum},
    }
    atomic_write_json(out_dir / "summary.json", summary)
    print(f"--> Summary [{args.task}]: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    if quota_paused:
        sys.exit(EXIT_CODE_QUOTA_PAUSED)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 7 Batch B1-Dev v5 tri-state evaluation.")
    parser.add_argument("--task", choices=["stale_devval10", "lme_dev71_replay", "lme_dev21_full"], required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--v41-cache-dir", type=str, default="runs/step4a_stale_devval10_v41clean/.extraction_cache")
    parser.add_argument("--emb-cache-db", type=str, default="runs/step5_s1_shared_emb_cache.sqlite")
    parser.add_argument("--arms", type=str, default="v5_readtime_only,v5_full,v5_no_verifier,v5_no_crossdate")
    parser.add_argument("--base-model", type=str, default="gpt-5.4-mini")
    parser.add_argument("--base-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--base-api-key-env", type=str, default="OPENAI_PRO_API_KEY")
    parser.add_argument("--judge-model", type=str, default="google/gemini-3.1-flash-lite")
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-minilm-l6-v2")
    parser.add_argument("--aux-base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--aux-api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-budget-usd", type=float, default=0.0)
    parser.add_argument("--verifier-reasoning-effort", type=str, default="")
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {freeze_info['method_version']}", flush=True)
    if args.task == "stale_devval10":
        run_stale_devval10(args)
    else:
        run_lme_dev(args)


if __name__ == "__main__":
    main()
