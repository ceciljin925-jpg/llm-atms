"""Step 5 Plan S1 Wave 1C: Independent Cross-Judge Agreement Audit (Cohen's kappa).

Uses frozen cross-judge model `anthropic/claude-sonnet-5` via OpenRouter (OPENROUTER_API_KEY)
to independently re-grade stratified samples from:
  1. STALE Locked Test N=60 results (default: 30 scenario-arm pairs = 90 individual SR/PR/IPA verdicts)
  2. LongMemEval-S Holdout N=140 results (default: 42 question-arm pairs = 6 per stratum x 7 strata)

Computes exact Agreement %, Cohen's kappa, 95% bootstrap CI on kappa, confusion matrix,
primary-vs-cross pass-rate bias, and full disagreement audit records.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_step5_lme_eval import judge_lme_sample
from scripts.run_step5_stale_eval import judge_stale_sample
from scripts.step5_api_utils import (
    Step5TrackedLLM,
    atomic_write_json,
    estimate_cost_usd,
)
from scripts.verify_freeze_manifest import verify_freeze_manifest

SEED = 20261130


def cohens_kappa(pairs: List[Tuple[bool, bool]]) -> Dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement_pct": 0.0, "kappa": 0.0, "p1_pass_pct": 0.0, "p2_pass_pct": 0.0}
    tp = sum(1 for a, b in pairs if a and b)
    tn = sum(1 for a, b in pairs if not a and not b)
    fp = sum(1 for a, b in pairs if a and not b)  # primary pass, cross fail
    fn = sum(1 for a, b in pairs if not a and b)  # primary fail, cross pass
    po = (tp + tn) / n
    p1_yes = (tp + fp) / n
    p2_yes = (tp + fn) / n
    pe = p1_yes * p2_yes + (1.0 - p1_yes) * (1.0 - p2_yes)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)

    # Bootstrap 95% CI on kappa (2000 resamples)
    rng = random.Random(SEED)
    k_boots: List[float] = []
    for _ in range(2000):
        samp = [pairs[rng.randrange(n)] for _ in range(n)]
        btp = sum(1 for a, b in samp if a and b)
        btn = sum(1 for a, b in samp if not a and not b)
        bfp = sum(1 for a, b in samp if a and not b)
        bfn = sum(1 for a, b in samp if not a and b)
        bpo = (btp + btn) / n
        bp1 = (btp + bfp) / n
        bp2 = (btp + bfn) / n
        bpe = bp1 * bp2 + (1.0 - bp1) * (1.0 - bp2)
        bk = 1.0 if abs(1.0 - bpe) < 1e-12 else (bpo - bpe) / (1.0 - bpe)
        k_boots.append(bk)
    k_boots.sort()

    return {
        "n": n,
        "agreement_pct": round(100.0 * po, 2),
        "kappa": round(kappa, 4),
        "kappa_ci95": [round(k_boots[50], 4), round(k_boots[1950], 4)],
        "primary_pass_pct": round(100.0 * p1_yes, 2),
        "cross_pass_pct": round(100.0 * p2_yes, 2),
        "confusion": {
            "both_pass": tp,
            "both_fail": tn,
            "primary_pass_cross_fail": fp,
            "primary_fail_cross_pass": fn,
        },
    }


def select_stale_audit_sample(
    stale_run_dir: Path,
    *,
    n_scenarios: int,
    seed: int = SEED,
) -> List[Dict[str, Any]]:
    candidate_arms = ["llmatms_full", "llmatms_no_ledger", "flat_hybrid_rag", "user_profile", "cup_mem"]
    avail: Dict[str, List[Dict[str, Any]]] = {}
    for arm in candidate_arms:
        p = stale_run_dir / f"{arm}_results.json"
        if p.exists():
            recs = json.loads(p.read_text(encoding="utf-8"))
            if recs:
                avail[arm] = recs
    if not avail:
        return []

    rng = random.Random(seed)
    # Allocate heavier weight to llmatms_full, balanced across other available arms
    arms = list(avail.keys())
    quotas: Dict[str, int] = {}
    if "llmatms_full" in avail and len(arms) > 1:
        full_q = min(len(avail["llmatms_full"]), max(10, n_scenarios // 3))
        quotas["llmatms_full"] = full_q
        rem = n_scenarios - full_q
        others = [a for a in arms if a != "llmatms_full"]
        base_q, extra = divmod(rem, len(others))
        for idx, a in enumerate(others):
            quotas[a] = min(len(avail[a]), base_q + (1 if idx < extra else 0))
    else:
        for a in arms:
            quotas[a] = min(len(avail[a]), n_scenarios)

    picked: List[Dict[str, Any]] = []
    for arm, q in quotas.items():
        recs = avail[arm]
        t1 = sorted([r for r in recs if str(r.get("type", "")).upper() == "T1"], key=lambda x: x["uid"])
        t2 = sorted([r for r in recs if str(r.get("type", "")).upper() == "T2"], key=lambda x: x["uid"])
        rng.shuffle(t1)
        rng.shuffle(t2)
        q1 = min(len(t1), q // 2)
        q2 = min(len(t2), q - q1)
        chosen = t1[:q1] + t2[:q2]
        for r in chosen:
            picked.append({"arm": arm, "uid": r["uid"], "record": r})
    return picked


def select_lme_audit_sample(
    lme_run_dir: Path,
    *,
    n_questions: int,
    seed: int = SEED,
) -> List[Dict[str, Any]]:
    candidate_arms = ["llmatms_full", "llmatms_no_ledger", "flat_hybrid_rag", "recent_session_summary"]
    avail: Dict[str, List[Dict[str, Any]]] = {}
    for arm in candidate_arms:
        p = lme_run_dir / f"{arm}_results.json"
        if p.exists():
            recs = json.loads(p.read_text(encoding="utf-8"))
            if recs:
                avail[arm] = recs
    if not avail:
        return []

    rng = random.Random(seed + 1)
    arms = list(avail.keys())
    # Pool records stratified by (stratum, arm)
    by_stratum: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for arm in arms:
        for r in avail[arm]:
            st = "abstention" if r.get("abstention") else str(r.get("question_type", "unknown"))
            by_stratum[st].append((arm, r))

    strata = sorted(by_stratum.keys())
    per_st, extra = divmod(n_questions, max(1, len(strata)))
    picked: List[Dict[str, Any]] = []
    for idx, st in enumerate(strata):
        want = per_st + (1 if idx < extra else 0)
        pool = sorted(by_stratum[st], key=lambda x: (x[0], x[1]["question_id"]))
        rng.shuffle(pool)
        # Prioritize balanced coverage across arms & pass/fail within each stratum
        arm_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for arm, rec in pool:
            arm_buckets[arm].append(rec)
        chosen: List[Tuple[str, Dict[str, Any]]] = []
        arm_cycle = list(arms)
        cursor = 0
        while len(chosen) < want and any(arm_buckets.values()):
            a = arm_cycle[cursor % len(arm_cycle)]
            cursor += 1
            if arm_buckets[a]:
                chosen.append((a, arm_buckets[a].pop(0)))
        for arm, rec in chosen:
            picked.append({"arm": arm, "question_id": rec["question_id"], "stratum": st, "record": rec})
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 5 Wave 1C Cross-Judge Agreement Audit (Claude Sonnet 5).")
    parser.add_argument("--stale-full-json", type=str, default="data/STALE/T1_T2_400_FULL.json")
    parser.add_argument("--stale-run-dir", type=str, default="")
    parser.add_argument("--lme-data-json", type=str, default="data/LongMemEval/holdout_s1_140.json")
    parser.add_argument("--lme-run-dir", type=str, default="")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--n-stale-scenarios", type=int, default=30, help="30 scenarios = 90 individual SR/PR/IPA verdicts.")
    parser.add_argument("--n-lme-questions", type=int, default=42, help="42 questions = 6 per stratum x 7 strata.")
    parser.add_argument("--cross-judge-model", type=str, default="anthropic/claude-sonnet-5")
    parser.add_argument("--base-url", type=str, default="https://openrouter.ai/api/v1")
    parser.add_argument("--api-key-env", type=str, default="OPENROUTER_API_KEY")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    freeze_info = verify_freeze_manifest()
    print(f"[FREEZE] Verified 100%: {json.dumps(freeze_info, ensure_ascii=False)}", flush=True)

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Env var {args.api_key_env} is empty or unset.")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "meta": {
            "plan": "Step5_Plan_S1_Wave1C_CrossJudge_Audit",
            "freeze_version": freeze_info["method_version"],
            "primary_judge_model": "google/gemini-3.1-flash-lite",
            "cross_judge_model": args.cross_judge_model,
            "sampling_seed": SEED,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "stale": {},
        "longmemeval": {},
        "overall": {},
    }
    all_pairs_combined: List[Tuple[bool, bool]] = []
    total_pt = 0
    total_ct = 0

    # --- 1. STALE Cross-Judge Audit ---
    if args.stale_run_dir.strip():
        stale_dir = Path(args.stale_run_dir)
        if not stale_dir.is_absolute():
            stale_dir = ROOT / stale_dir
        stale_all = json.loads((ROOT / args.stale_full_json).read_text(encoding="utf-8"))
        stale_by_uid = {str(x["uid"]): x for x in stale_all}
        audit_items = select_stale_audit_sample(stale_dir, n_scenarios=args.n_stale_scenarios)
        print(f"\n=== [Cross-Judge STALE] Auditing {len(audit_items)} scenario-arm records ({len(audit_items)*3} verdicts) ===", flush=True)

        stale_out_file = out_dir / "stale_cross_judge_records.json"
        existing: Dict[str, Dict[str, Any]] = {}
        if stale_out_file.exists():
            for r in json.loads(stale_out_file.read_text(encoding="utf-8")):
                existing[f"{r['arm']}::{r['uid']}"] = r

        write_lock = threading.Lock()
        pending = [x for x in audit_items if f"{x['arm']}::{x['uid']}" not in existing]

        def _audit_stale(entry: Dict[str, Any]) -> Dict[str, Any]:
            uid = entry["uid"]
            arm = entry["arm"]
            rec = entry["record"]
            item = stale_by_uid[uid]
            j_llm = Step5TrackedLLM(
                model=args.cross_judge_model,
                api_key=api_key,
                base_url=args.base_url,
                channel_name="cross_judge_sonnet5",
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
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [ex.submit(_audit_stale, e) for e in pending]
                for idx_done, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                    res = fut.result()
                    with write_lock:
                        existing[f"{res['arm']}::{res['uid']}"] = res
                        atomic_write_json(stale_out_file, list(existing.values()))
                        agree_cnt = sum(
                            int(res["primary_judge"][f"dim{d}_eval"]["pass"] == res["cross_judge"][f"dim{d}_eval"]["pass"])
                            for d in (1, 2, 3)
                        )
                        print(
                            f"  [STALE CrossJudge] {len(existing)}/{len(audit_items)} {res['arm']} uid={res['uid'][:8]} "
                            f"agree={agree_cnt}/3",
                            flush=True,
                        )

        stale_recs = [existing[f"{e['arm']}::{e['uid']}"] for e in audit_items if f"{e['arm']}::{e['uid']}" in existing]
        atomic_write_json(stale_out_file, stale_recs)

        dim_pairs: Dict[str, List[Tuple[bool, bool]]] = {"SR": [], "PR": [], "IPA": []}
        arm_pairs: Dict[str, List[Tuple[bool, bool]]] = defaultdict(list)
        stale_all_pairs: List[Tuple[bool, bool]] = []
        disagreements: List[Dict[str, Any]] = []
        for r in stale_recs:
            u = r.get("cross_judge_usage", {})
            total_pt += u.get("prompt_tokens", 0)
            total_ct += u.get("completion_tokens", 0)
            for dim_key, dim_lbl in [("dim1_eval", "SR"), ("dim2_eval", "PR"), ("dim3_eval", "IPA")]:
                p1 = bool(r["primary_judge"][dim_key]["pass"])
                p2 = bool(r["cross_judge"][dim_key]["pass"])
                dim_pairs[dim_lbl].append((p1, p2))
                arm_pairs[r["arm"]].append((p1, p2))
                stale_all_pairs.append((p1, p2))
                all_pairs_combined.append((p1, p2))
                if p1 != p2:
                    disagreements.append(
                        {
                            "arm": r["arm"],
                            "uid": r["uid"],
                            "type": r["type"],
                            "dimension": dim_lbl,
                            "primary_pass": p1,
                            "cross_pass": p2,
                            "primary_reasoning": r["primary_judge"][dim_key].get("reasoning", "")[:350],
                            "cross_reasoning": r["cross_judge"][dim_key].get("reasoning", "")[:350],
                        }
                    )

        summary["stale"] = {
            "n_scenarios": len(stale_recs),
            "overall": cohens_kappa(stale_all_pairs),
            "by_dimension": {k: cohens_kappa(v) for k, v in dim_pairs.items()},
            "by_arm": {k: cohens_kappa(v) for k, v in sorted(arm_pairs.items())},
            "disagreements_count": len(disagreements),
            "disagreements": disagreements,
        }
        print(f"--> [STALE CrossJudge Summary]: {json.dumps(summary['stale']['overall'], ensure_ascii=False)}", flush=True)

    # --- 2. LongMemEval-S Cross-Judge Audit ---
    if args.lme_run_dir.strip():
        lme_dir = Path(args.lme_run_dir)
        if not lme_dir.is_absolute():
            lme_dir = ROOT / lme_dir
        lme_items = json.loads((ROOT / args.lme_data_json).read_text(encoding="utf-8"))
        lme_by_qid = {str(x["question_id"]): x for x in lme_items}
        audit_items = select_lme_audit_sample(lme_dir, n_questions=args.n_lme_questions)
        print(f"\n=== [Cross-Judge LongMemEval] Auditing {len(audit_items)} question-arm records ===", flush=True)

        lme_out_file = out_dir / "lme_cross_judge_records.json"
        existing_lme: Dict[str, Dict[str, Any]] = {}
        if lme_out_file.exists():
            for r in json.loads(lme_out_file.read_text(encoding="utf-8")):
                existing_lme[f"{r['arm']}::{r['question_id']}"] = r

        write_lock = threading.Lock()
        pending = [x for x in audit_items if f"{x['arm']}::{x['question_id']}" not in existing_lme]

        def _audit_lme(entry: Dict[str, Any]) -> Dict[str, Any]:
            qid = entry["question_id"]
            arm = entry["arm"]
            rec = entry["record"]
            item = lme_by_qid[qid]
            j_llm = Step5TrackedLLM(
                model=args.cross_judge_model,
                api_key=api_key,
                base_url=args.base_url,
                channel_name="cross_judge_sonnet5",
            )
            cross_eval = judge_lme_sample(item, rec, judge_llm=j_llm)
            return {
                "arm": arm,
                "question_id": qid,
                "stratum": entry["stratum"],
                "question": item["question"],
                "answer": item["answer"],
                "hypothesis": rec["hypothesis"],
                "primary_judge": rec["judge"],
                "cross_judge": cross_eval,
                "cross_judge_usage": j_llm.usage_summary(),
            }

        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [ex.submit(_audit_lme, e) for e in pending]
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    with write_lock:
                        existing_lme[f"{res['arm']}::{res['question_id']}"] = res
                        atomic_write_json(lme_out_file, list(existing_lme.values()))
                        ag = int(res["primary_judge"]["pass"] == res["cross_judge"]["pass"])
                        print(
                            f"  [LME CrossJudge] {len(existing_lme)}/{len(audit_items)} {res['arm']} qid={res['question_id']} "
                            f"({res['stratum']}) agree={ag}",
                            flush=True,
                        )

        lme_recs = [
            existing_lme[f"{e['arm']}::{e['question_id']}"]
            for e in audit_items
            if f"{e['arm']}::{e['question_id']}" in existing_lme
        ]
        atomic_write_json(lme_out_file, lme_recs)

        st_pairs: Dict[str, List[Tuple[bool, bool]]] = defaultdict(list)
        arm_pairs_lme: Dict[str, List[Tuple[bool, bool]]] = defaultdict(list)
        lme_all_pairs: List[Tuple[bool, bool]] = []
        disagreements_lme: List[Dict[str, Any]] = []
        for r in lme_recs:
            u = r.get("cross_judge_usage", {})
            total_pt += u.get("prompt_tokens", 0)
            total_ct += u.get("completion_tokens", 0)
            p1 = bool(r["primary_judge"]["pass"])
            p2 = bool(r["cross_judge"]["pass"])
            st_pairs[r["stratum"]].append((p1, p2))
            arm_pairs_lme[r["arm"]].append((p1, p2))
            lme_all_pairs.append((p1, p2))
            all_pairs_combined.append((p1, p2))
            if p1 != p2:
                disagreements_lme.append(
                    {
                        "arm": r["arm"],
                        "question_id": r["question_id"],
                        "stratum": r["stratum"],
                        "question": r["question"][:200],
                        "answer": str(r["answer"])[:200],
                        "hypothesis": str(r["hypothesis"])[:300],
                        "primary_pass": p1,
                        "cross_pass": p2,
                        "primary_raw": r["primary_judge"].get("raw_judge_output", ""),
                        "cross_raw": r["cross_judge"].get("raw_judge_output", ""),
                    }
                )

        summary["longmemeval"] = {
            "n_questions": len(lme_recs),
            "overall": cohens_kappa(lme_all_pairs),
            "by_stratum": {k: cohens_kappa(v) for k, v in sorted(st_pairs.items())},
            "by_arm": {k: cohens_kappa(v) for k, v in sorted(arm_pairs_lme.items())},
            "disagreements_count": len(disagreements_lme),
            "disagreements": disagreements_lme,
        }
        print(f"--> [LME CrossJudge Summary]: {json.dumps(summary['longmemeval']['overall'], ensure_ascii=False)}", flush=True)

    summary["overall"] = cohens_kappa(all_pairs_combined)
    summary["usage"] = {
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "est_usd": round(estimate_cost_usd(total_pt, total_ct, args.cross_judge_model), 4),
    }
    summary["meta"]["updated_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(out_dir / "cross_judge_summary.json", summary)
    print(f"\n[CROSS-JUDGE AUDIT COMPLETE] Combined={json.dumps(summary['overall'])} | Usage={json.dumps(summary['usage'])}", flush=True)


if __name__ == "__main__":
    main()
