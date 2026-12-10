"""Step 4A LongMemEval-S Dev Evaluation Runner (Strict Dev-71 Isolation Guard).

Runs on the verified remote Agent server (NEVER locally) using OpenAI-compatible endpoints
with:
  - Strict Dev-only isolation guard (verifies every question_id against development_ids.json
    and rejects ANY ID in holdout_ids.json unless explicitly unlocked after freeze)
  - Exact official LongMemEval get_anscheck_prompt rubric (commit 9e0b455f4ef0e2ab8f2e582289761153549043fc)
  - Paired Layer 2 Extraction Cache replay across LLM-ATMS arms (`llmatms_full`, `llmatms_no_ledger`)
  - Equal-budget (1800 tokens) strong `flat_hybrid_rag` & `recent_session_summary` baselines
  - Per-stratum accuracy breakdown (`single-session-user`, `single-session-assistant`,
    `single-session-preference`, `multi-session`, `temporal-reasoning`, `knowledge-update`, `abstention`)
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

from llm_atms.baselines import FlatHybridRAGBaseline, RecentSessionSummaryBaseline
from llm_atms.config import AblationConfig, BudgetConfig, LLMATMSConfig
from llm_atms.llm_client import EmbeddingBackend, OfflineHashedEmbeddingBackend
from llm_atms.pipeline import LLMATMSPipeline
from scripts.run_step3a_dev_eval import OpenAIAPIEmbeddingBackend, TrackedOpenAILLM


def get_official_longmemeval_judge_prompt(
    task: str,
    question: str,
    answer: str,
    response: str,
    abstention: bool = False,
) -> str:
    """Exact verbatim get_anscheck_prompt from xiaowu0162/LongMemEval commit 9e0b455."""
    if not abstention:
        if task in ["single-session-user", "single-session-assistant", "multi-session"]:
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. "
                "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        if task == "temporal-reasoning":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate steps "
                "to get the correct answer, you should also answer yes. If the response only contains a subset "
                "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
                "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
                "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the "
                "model's response is still correct. "
                "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        if task == "knowledge-update":
            template = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, the response "
                "should be considered as correct as long as the updated answer is the required answer."
                "\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        if task == "single-session-preference":
            template = (
                "I will give you a question, a rubric for desired personalized response, and a response from a model. "
                "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
                "The model does not need to reflect all the points in the rubric. The response is correct as long as "
                "it recalls and utilizes the user's personal information correctly."
                "\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            )
            return template.format(question, answer, response)
        raise NotImplementedError(f"Unknown LongMemEval task: {task}")
    template = (
        "I will give you an unanswerable question, an explanation, and a response from a model. "
        "Please answer yes if the model correctly identifies the question as unanswerable. "
        "The model could say that the information is incomplete, or some other information is given "
        "but the asked information is not."
        "\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
    )
    return template.format(question, answer, response)


def parse_yes_no(text: str) -> bool:
    clean = (text or "").strip().lower()
    if clean.startswith("yes"):
        return True
    if clean.startswith("no"):
        return False
    return "yes" in clean and "no" not in clean


def stratum_of(item: Dict[str, Any]) -> str:
    if str(item.get("question_id", "")).endswith("_abs"):
        return "abstention"
    return str(item.get("question_type", "unknown"))


def run_arm_flat_hybrid_rag_lme(
    item: Dict[str, Any],
    *,
    llm: TrackedOpenAILLM,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    baseline = FlatHybridRAGBaseline(embedder=embedder, budget=budget)
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    for idx, sess in enumerate(sessions):
        ts = str(dates[idx]) if idx < len(dates) else ""
        baseline.ingest_session(session=sess, session_id=f"s_{idx:03d}", session_index=idx, timestamp=ts)

    q_text = str(item.get("question", ""))
    q_date = str(item.get("question_date", ""))
    ctx = baseline.build_context(q_text)
    ans = llm.complete_text(
        system_prompt=(
            "You are a careful personal AI assistant. Answer the user's question directly and concisely "
            "using the retrieved conversation evidence. Pay close attention to dates, numbers, and newer updates. "
            "If the retrieved evidence does NOT contain the specific information requested, do NOT guess or fabricate — "
            "clearly state that you do not have that information in your memory."
        ),
        user_prompt=f"Current Date: {q_date}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q_text}",
        tag="lme_flat_hybrid",
    )
    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "abstention": str(item["question_id"]).endswith("_abs"),
        "question": q_text,
        "question_date": q_date,
        "hypothesis": ans,
        "usage": llm.usage_summary(),
        "trace": {
            "estimated_tokens_total": ctx["estimated_tokens_total"],
            "retrieved_count": ctx["retrieved_count"],
        },
    }


def run_arm_recent_summary_lme(
    item: Dict[str, Any],
    *,
    llm: TrackedOpenAILLM,
    budget: BudgetConfig,
) -> Dict[str, Any]:
    llm.reset_usage()
    baseline = RecentSessionSummaryBaseline(budget=budget)
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    for idx, sess in enumerate(sessions):
        ts = str(dates[idx]) if idx < len(dates) else ""
        baseline.ingest_session(session=sess, session_id=f"s_{idx:03d}", session_index=idx, timestamp=ts)

    q_text = str(item.get("question", ""))
    q_date = str(item.get("question_date", ""))
    ctx = baseline.build_context(q_text)
    ans = llm.complete_text(
        system_prompt=(
            "You are a careful personal AI assistant. Answer the user's question directly and concisely "
            "using the provided recent and retrieved past turns. If the information is not present, state clearly "
            "that you do not have that information in your memory."
        ),
        user_prompt=f"Current Date: {q_date}\n\n{ctx['rendered_prompt_context']}\n\n### [USER QUERY]\n{q_text}",
        tag="lme_recent_summary",
    )
    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "abstention": str(item["question_id"]).endswith("_abs"),
        "question": q_text,
        "question_date": q_date,
        "hypothesis": ans,
        "usage": llm.usage_summary(),
        "trace": {"estimated_tokens_total": ctx["estimated_tokens_total"]},
    }


def run_arm_llmatms_lme(
    item: Dict[str, Any],
    *,
    llm: TrackedOpenAILLM,
    writer_llm: Optional[TrackedOpenAILLM] = None,
    embedder: EmbeddingBackend,
    budget: BudgetConfig,
    ablation: AblationConfig,
    extraction_cache_path: Optional[Path] = None,
    save_extraction_cache: bool = False,
) -> Dict[str, Any]:
    llm.reset_usage()
    if writer_llm is not None and writer_llm is not llm:
        writer_llm.reset_usage()
    cfg = LLMATMSConfig(
        ablation=ablation,
        budget=budget,
        use_llm_merge_confirmation=True,
        allow_remote_api_calls=True,
    )
    pipe = LLMATMSPipeline(config=cfg, llm=llm, writer_llm=writer_llm, embedder=embedder)
    loaded_cache = None
    if extraction_cache_path is not None and extraction_cache_path.exists():
        loaded_cache = json.loads(extraction_cache_path.read_text(encoding="utf-8"))
    out = pipe.run_longmemeval_sample(item, extraction_cache=loaded_cache)
    if save_extraction_cache and extraction_cache_path is not None and loaded_cache is None:
        extraction_cache_path.parent.mkdir(parents=True, exist_ok=True)
        extraction_cache_path.write_text(
            json.dumps(pipe.export_extraction_cache(), ensure_ascii=False),
            encoding="utf-8",
        )
    r_usage = llm.usage_summary()
    if writer_llm is not None and writer_llm is not llm:
        w_usage = writer_llm.usage_summary()
        out["reader_usage"] = r_usage
        out["writer_usage"] = w_usage
        out["usage"] = {
            "calls": r_usage["calls"] + w_usage["calls"],
            "prompt_tokens": r_usage["prompt_tokens"] + w_usage["prompt_tokens"],
            "completion_tokens": r_usage["completion_tokens"] + w_usage["completion_tokens"],
            "total_tokens": r_usage["total_tokens"] + w_usage["total_tokens"],
            "elapsed_sec": round(r_usage["elapsed_sec"] + w_usage["elapsed_sec"], 3),
            "errors": r_usage["errors"] + w_usage["errors"],
        }
    else:
        out["usage"] = r_usage
    return out


def judge_longmemeval_sample(
    item: Dict[str, Any],
    record: Dict[str, Any],
    *,
    judge_llm: TrackedOpenAILLM,
) -> Dict[str, Any]:
    abst = str(item["question_id"]).endswith("_abs")
    prompt = get_official_longmemeval_judge_prompt(
        task=str(item["question_type"]),
        question=str(item["question"]),
        answer=str(item["answer"]),
        response=str(record["hypothesis"]),
        abstention=abst,
    )
    raw = judge_llm.complete_text(
        system_prompt="You are a strict, impartial evaluator. Follow the rubric exactly and answer yes or no only.",
        user_prompt=prompt,
        tag=f"lme_judge_{item['question_id'][:10]}",
    )
    return {
        "pass": parse_yes_no(raw),
        "raw_judge_output": raw.strip(),
    }


def summarize_lme_arm(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_st: Dict[str, List[bool]] = defaultdict(list)
    for r in records:
        st = "abstention" if r.get("abstention") else str(r.get("question_type", "unknown"))
        by_st[st].append(bool(r["judge"]["pass"]))

    strata_acc = {
        st: {
            "correct": sum(vals),
            "total": len(vals),
            "acc": round(100.0 * sum(vals) / len(vals), 1) if vals else 0.0,
        }
        for st, vals in sorted(by_st.items())
    }
    total_correct = sum(1 for r in records if r["judge"]["pass"])
    overall = round(100.0 * total_correct / len(records), 1) if records else 0.0
    return {
        "n_total": len(records),
        "correct_total": total_correct,
        "Overall": overall,
        "by_stratum": strata_acc,
        "total_calls": sum(r.get("usage", {}).get("calls", 0) for r in records),
        "prompt_tokens": sum(r.get("usage", {}).get("prompt_tokens", 0) for r in records),
        "completion_tokens": sum(r.get("usage", {}).get("completion_tokens", 0) for r in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 4A Dev evaluation on LongMemEval-S.")
    parser.add_argument("--data-json", type=str, required=True)
    parser.add_argument("--dev-ids-json", type=str, required=True)
    parser.add_argument("--holdout-ids-json", type=str, required=True)
    parser.add_argument("--subset-ids-json", type=str, default="", help="Optional subset manifest (e.g., dev_21_ids.json).")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="")
    parser.add_argument("--arms", type=str, default="flat_hybrid_rag,llmatms_full,llmatms_no_ledger")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--writer-model", type=str, default="", help="Optional lighter Layer 2 writer model.")
    parser.add_argument("--judge-model", type=str, required=True)
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--embedding-model", type=str, default="")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Environment variable {args.api_key_env} is empty or unset.")

    dev_ids = set(json.loads(Path(args.dev_ids_json).read_text(encoding="utf-8"))["question_ids"])
    holdout_ids = set(json.loads(Path(args.holdout_ids_json).read_text(encoding="utf-8"))["question_ids"])
    if dev_ids & holdout_ids:
        raise RuntimeError("DATA ISOLATION BREACH: dev_ids and holdout_ids overlap!")

    data = json.loads(Path(args.data_json).read_text(encoding="utf-8"))
    for item in data:
        qid = str(item.get("question_id"))
        if qid in holdout_ids or qid not in dev_ids:
            raise RuntimeError(f"DATA ISOLATION BREACH: question_id={qid} is not strictly inside Dev-71!")

    if args.subset_ids_json.strip():
        sub_ids = list(json.loads(Path(args.subset_ids_json).read_text(encoding="utf-8"))["question_ids"])
        sub_set = set(sub_ids)
        by_id = {x["question_id"]: x for x in data}
        selected_items = [by_id[qid] for qid in sub_ids if qid in by_id]
        if len(selected_items) != len(sub_set):
            raise RuntimeError("Some subset_ids were not found in dev data!")
    else:
        selected_items = sorted(data, key=lambda x: x["question_id"])

    print(f"Selected {len(selected_items)} isolated LongMemEval-S Dev questions (429 holdout strictly untouched).")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir) if args.cache_dir.strip() else (out_dir / ".extraction_cache")
    budget = BudgetConfig(total_readout_token_budget=1800, max_ledger_token_budget=550)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    summary_all: Dict[str, Any] = {
        "meta": {
            "base_model": args.base_model,
            "writer_model": args.writer_model.strip() or args.base_model,
            "judge_model": args.judge_model,
            "n_questions": len(selected_items),
            "subset_manifest": args.subset_ids_json or "dev_71",
            "arms": arms,
        },
        "arms": {},
    }

    for arm in arms:
        print(f"\n=== Running LongMemEval-S Arm: {arm} ===")
        arm_file = out_dir / f"{arm}_results.json"
        existing_by_qid: Dict[str, Dict[str, Any]] = {}
        if arm_file.exists():
            for rec in json.loads(arm_file.read_text(encoding="utf-8")):
                existing_by_qid[rec["question_id"]] = rec

        def _process_one(item: Dict[str, Any]) -> Dict[str, Any]:
            qid = item["question_id"]
            if qid in existing_by_qid:
                return existing_by_qid[qid]
            llm = TrackedOpenAILLM(model=args.base_model, api_key=api_key, base_url=args.base_url)
            writer_llm = (
                TrackedOpenAILLM(model=args.writer_model.strip(), api_key=api_key, base_url=args.base_url)
                if args.writer_model.strip() and args.writer_model.strip() != args.base_model
                else None
            )
            judge_llm = TrackedOpenAILLM(model=args.judge_model, api_key=api_key, base_url=args.base_url)
            embedder: EmbeddingBackend = (
                OpenAIAPIEmbeddingBackend(model=args.embedding_model, api_key=api_key, base_url=args.base_url)
                if args.embedding_model
                else OfflineHashedEmbeddingBackend()
            )
            cache_path = cache_root / f"{qid}.json"
            if arm == "flat_hybrid_rag":
                rec = run_arm_flat_hybrid_rag_lme(item, llm=llm, embedder=embedder, budget=budget)
            elif arm == "recent_session_summary":
                rec = run_arm_recent_summary_lme(item, llm=llm, budget=budget)
            elif arm == "llmatms_full":
                rec = run_arm_llmatms_lme(
                    item,
                    llm=llm,
                    writer_llm=writer_llm,
                    embedder=embedder,
                    budget=budget,
                    ablation=AblationConfig(),
                    extraction_cache_path=cache_path,
                    save_extraction_cache=True,
                )
            elif arm == "llmatms_no_ledger":
                rec = run_arm_llmatms_lme(
                    item,
                    llm=llm,
                    writer_llm=writer_llm,
                    embedder=embedder,
                    budget=budget,
                    ablation=AblationConfig(disable_constraint_ledger=True),
                    extraction_cache_path=cache_path,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")

            rec["judge"] = judge_longmemeval_sample(item, rec, judge_llm=judge_llm)
            rec["judge_usage"] = judge_llm.usage_summary()
            return rec

        results: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(_process_one, it) for it in selected_items]
            for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                rec = fut.result()
                results.append(rec)
                arm_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
                st = "abstention" if rec.get("abstention") else rec["question_type"]
                print(
                    f"  [{arm}] {idx_done}/{len(selected_items)} qid={rec['question_id']} ({st}) "
                    f"pass={int(rec['judge']['pass'])} tok={rec['usage']['prompt_tokens']}+{rec['usage']['completion_tokens']}",
                    flush=True,
                )

        order = {it["question_id"]: i for i, it in enumerate(selected_items)}
        results.sort(key=lambda r: order.get(r["question_id"], 9999))
        arm_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        arm_summary = summarize_lme_arm(results)
        summary_all["arms"][arm] = arm_summary
        print(f"--> Summary [{arm}]: {json.dumps(arm_summary, ensure_ascii=False)}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE! Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
