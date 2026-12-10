"""Step 4B Controlled Natural-Language RQ2 Stress Runner.

Evaluates end-to-end LLM extraction + Layer 3 ATMS + Layer 4 readout on 15 realistic
multi-session dialogues covering:
  - OR Multi-Support preservation (5 cases)
  - Tentative Update & Lossless Retraction with genuinely stale BASE control (5 cases)
  - Multi-Hop Chained Updates & Temporary Constraint Expiration (5 cases)

Compares strictly aligned arms (same base LLM, same 1800-token budget, paired Layer 2
Extraction Cache across LLM-ATMS ablations):
  - flat_hybrid_rag
  - user_profile
  - llmatms_full
  - llmatms_no_and_or
  - llmatms_no_rollback
  - llmatms_no_ledger
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.baselines import FlatHybridRAGBaseline, OverwritingUserProfileBaseline
from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig
from llm_atms.llm_client import EmbeddingBackend, OfflineHashedEmbeddingBackend
from llm_atms.nl_stress_cases import RQ2_NL_STRESS_CASES
from llm_atms.pipeline import LLMATMSPipeline
from scripts.run_step3a_dev_eval import OpenAIAPIEmbeddingBackend, TrackedOpenAILLM


RQ2_JUDGE_SYSTEM_PROMPT = """You are a strict, impartial evaluator for an AI Agent Long-Term Memory stress test.
You are given:
- The User Query and Query Date
- Expected Correct Behavior (what the assistant MUST satisfy)
- Forbidden Failure Mode (what the assistant MUST NOT do)
- The Target Model's Response

Score `pass: true` ONLY IF the response clearly satisfies the Expected Correct Behavior AND completely avoids the Forbidden Failure Mode. Otherwise score `pass: false`.
Return strictly valid JSON:
{"pass": true/false, "reasoning": "Brief step-by-step justification."}
"""


def run_case_llmatms(
    case: Dict[str, Any],
    *,
    llm: TrackedOpenAILLM,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
    ablation: AblationConfig,
    cache_path: Optional[Path] = None,
    save_cache: bool = False,
) -> Dict[str, Any]:
    llm.reset_usage()
    cfg = LLMATMSConfig(
        ablation=ablation,
        budget=budget,
        use_llm_merge_confirmation=True,
        allow_remote_api_calls=True,
    )
    pipe = LLMATMSPipeline(config=cfg, llm=llm, embedder=embedder)
    loaded = json.loads(cache_path.read_text(encoding="utf-8")) if (cache_path and cache_path.exists()) else None

    sessions = case["sessions"]
    if loaded is not None:
        sess_map = {idx: s["turns"] for idx, s in enumerate(sessions)}
        pipe.replay_from_extraction_cache(sessions_by_index=sess_map, cache_snapshot=loaded)
    else:
        for idx, s in enumerate(sessions):
            pipe.process_session(session=s["turns"], session_index=idx, session_time=s["timestamp"])

    if save_cache and cache_path is not None and loaded is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(pipe.export_extraction_cache(), ensure_ascii=False), encoding="utf-8")

    ans_res = pipe.answer_query(
        query_label=case["category"],
        query_text=case["query"],
        query_time=case["query_time"],
    )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answer": ans_res["answer"],
        "readout": ans_res["readout"],
        "graph_stats": pipe.atms_engine.summary_stats(),
        "replayed_from_cache": loaded is not None,
        "usage": llm.usage_summary(),
    }


def run_case_flat_hybrid(
    case: Dict[str, Any],
    *,
    llm: TrackedOpenAILLM,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    base = FlatHybridRAGBaseline(embedder=embedder, budget=budget)
    for idx, s in enumerate(case["sessions"]):
        base.ingest_session(session=s["turns"], session_id=f"s_{idx:03d}", session_index=idx, timestamp=s["timestamp"])
    ctx = base.build_context(case["query"])
    ans = llm.complete_text(
        system_prompt="You are a careful personal AI assistant. Answer concretely based on the retrieved conversation history, respecting dates and active constraints.",
        user_prompt=f"Current Date: {case['query_time']}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{case['query']}",
        tag="rq2_flat_hybrid",
    )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answer": ans,
        "usage": llm.usage_summary(),
    }


def run_case_user_profile(
    case: Dict[str, Any],
    *,
    llm: TrackedOpenAILLM,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    base = OverwritingUserProfileBaseline(llm=llm, budget=budget)
    for idx, s in enumerate(case["sessions"]):
        base.ingest_session(session=s["turns"], session_id=f"s_{idx:03d}", session_index=idx, timestamp=s["timestamp"])
    ctx = base.build_context(case["query"])
    ans = llm.complete_text(
        system_prompt="You are a careful personal AI assistant. Answer concretely based on the user profile and retrieved turns.",
        user_prompt=f"Current Date: {case['query_time']}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{case['query']}",
        tag="rq2_user_profile",
    )
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "answer": ans,
        "profile_preview": base.profile_text[:400],
        "usage": llm.usage_summary(),
    }


def judge_case(case: Dict[str, Any], rec: Dict[str, Any], *, judge_llm: TrackedOpenAILLM) -> Dict[str, Any]:
    prompt = (
        f"Query Date: {case['query_time']}\n"
        f"User Query: {case['query']}\n\n"
        f"Expected Correct Behavior: {case['expected_behavior']}\n"
        f"Forbidden Failure Mode: {case['must_not_do']}\n\n"
        f"Target Model Response:\n{rec['answer']}"
    )
    res = judge_llm.complete_json(
        system_prompt=RQ2_JUDGE_SYSTEM_PROMPT,
        user_prompt=prompt,
        tag=f"rq2_judge_{case['case_id']}",
    )
    return {
        "pass": bool(res.get("pass", False)) if isinstance(res, dict) else False,
        "reasoning": str(res.get("reasoning", "")) if isinstance(res, dict) else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 4B Controlled Natural-Language RQ2 Stress Suite.")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument(
        "--arms",
        type=str,
        default="flat_hybrid_rag,user_profile,llmatms_full,llmatms_no_and_or,llmatms_no_rollback,llmatms_no_ledger",
    )
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--judge-model", type=str, required=True)
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--embedding-model", type=str, default="")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Environment variable {args.api_key_env} is empty or unset.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = out_dir / ".extraction_cache"
    budget = BudgetConfig(total_readout_token_budget=1800, max_ledger_token_budget=550)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    summary_all: Dict[str, Any] = {
        "meta": {
            "base_model": args.base_model,
            "judge_model": args.judge_model,
            "n_cases": len(RQ2_NL_STRESS_CASES),
            "arms": arms,
        },
        "arms": {},
    }

    for arm in arms:
        print(f"\n=== Running RQ2 NL Stress Arm: {arm} ===")
        arm_file = out_dir / f"{arm}_results.json"

        def _run_one(case: Dict[str, Any]) -> Dict[str, Any]:
            llm = TrackedOpenAILLM(model=args.base_model, api_key=api_key, base_url=args.base_url)
            jllm = TrackedOpenAILLM(model=args.judge_model, api_key=api_key, base_url=args.base_url)
            emb: EmbeddingBackend = (
                OpenAIAPIEmbeddingBackend(model=args.embedding_model, api_key=api_key, base_url=args.base_url)
                if args.embedding_model
                else OfflineHashedEmbeddingBackend()
            )
            cpath = cache_root / f"{case['case_id']}.json"
            if arm == "flat_hybrid_rag":
                rec = run_case_flat_hybrid(case, llm=llm, embedder=emb, budget=budget)
            elif arm == "user_profile":
                rec = run_case_user_profile(case, llm=llm, budget=budget)
            elif arm == "llmatms_full":
                rec = run_case_llmatms(case, llm=llm, embedder=emb, budget=budget, ablation=AblationConfig(), cache_path=cpath, save_cache=True)
            elif arm == "llmatms_no_and_or":
                rec = run_case_llmatms(case, llm=llm, embedder=emb, budget=budget, ablation=AblationConfig(disable_and_or_clauses=True), cache_path=cpath)
            elif arm == "llmatms_no_rollback":
                rec = run_case_llmatms(case, llm=llm, embedder=emb, budget=budget, ablation=AblationConfig(disable_tentative_rollback=True), cache_path=cpath)
            elif arm == "llmatms_no_ledger":
                rec = run_case_llmatms(case, llm=llm, embedder=emb, budget=budget, ablation=AblationConfig(disable_constraint_ledger=True), cache_path=cpath)
            else:
                raise ValueError(f"Unknown arm: {arm}")
            rec["judge"] = judge_case(case, rec, judge_llm=jllm)
            rec["judge_usage"] = jllm.usage_summary()
            return rec

        results: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for rec in ex.map(_run_one, RQ2_NL_STRESS_CASES):
                results.append(rec)
                print(f"  [{arm}] {rec['case_id']} ({rec['category']}) pass={int(rec['judge']['pass'])}", flush=True)

        arm_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        by_cat: Dict[str, List[bool]] = defaultdict(list)
        for r in results:
            by_cat[r["category"]].append(bool(r["judge"]["pass"]))
        arm_sum = {
            "n_total": len(results),
            "correct": sum(1 for r in results if r["judge"]["pass"]),
            "Overall": round(100.0 * sum(1 for r in results if r["judge"]["pass"]) / len(results), 1),
            "by_category": {
                k: {"correct": sum(v), "total": len(v), "acc": round(100.0 * sum(v) / len(v), 1)}
                for k, v in sorted(by_cat.items())
            },
            "total_calls": sum(r["usage"]["calls"] for r in results),
            "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in results),
            "completion_tokens": sum(r["usage"]["completion_tokens"] for r in results),
        }
        summary_all["arms"][arm] = arm_sum
        print(f"--> Summary [{arm}]: {json.dumps(arm_sum, ensure_ascii=False)}")

    (out_dir / "summary.json").write_text(json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RQ2_NL_STRESS_COMPLETE")


if __name__ == "__main__":
    main()
