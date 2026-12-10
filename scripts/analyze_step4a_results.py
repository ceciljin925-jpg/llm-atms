"""Analyze Step 4A Dual-Track (STALE Unseen Dev-Val-10 + LongMemEval-S Dev-21/71) Results.

Computes:
  - Accuracy breakdown (STALE T1/T2 SR/PR/IPA/Overall; LongMemEval-S per-stratum & Overall)
  - Paired differences & 10,000-resample cluster/scenario bootstrap 95% confidence intervals
  - Layer 3 ATMS graph health diagnostics (variables, derived memories, suspended ratio)
  - Exact API call, token, and USD cost ledger (gpt-5.4-mini: $0.75/M in, $4.50/M out)
  - Per-case failure inspection for principled error attribution
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


PRICE_IN_PER_M = 0.75
PRICE_OUT_PER_M = 4.50


def est_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000.0) * PRICE_IN_PER_M + (completion_tokens / 1_000_000.0) * PRICE_OUT_PER_M


def paired_bootstrap_ci(
    diffs: List[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261129,
) -> Tuple[float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    mean_diff = sum(diffs) / n
    samples: List[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        samples.append(s)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    return mean_diff, lo, hi


def analyze_stale_dir(run_dir: Path) -> None:
    sum_path = run_dir / "summary.json"
    if not sum_path.exists():
        print(f"[STALE] summary.json not found in {run_dir}")
        return
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    print(f"\n================ STALE: {run_dir.name} ================")
    for arm, st in summary.get("arms", {}).items():
        usd = est_cost_usd(st.get("prompt_tokens", 0), st.get("completion_tokens", 0))
        print(
            f"  {arm:24s} | T1(SR/PR/IPA)={st['T1_SR']:5.1f}/{st['T1_PR']:5.1f}/{st['T1_IPA']:5.1f} "
            f"| T2(SR/PR/IPA)={st['T2_SR']:5.1f}/{st['T2_PR']:5.1f}/{st['T2_IPA']:5.1f} "
            f"| All={st['All_SR']:5.1f}/{st['All_PR']:5.1f}/{st['All_IPA']:5.1f} "
            f"| Overall={st['Overall']:5.1f}% | calls={st['total_calls']:4d} | ${usd:.2f}"
        )

    # Graph health & per-case failures for llmatms_full
    full_path = run_dir / "llmatms_full_results.json"
    if full_path.exists():
        recs = json.loads(full_path.read_text(encoding="utf-8"))
        vars_cnt, mem_cnt, susp_cnt = [], [], []
        print("\n  [llmatms_full Graph Health & Failures]")
        for r in recs:
            gs = r.get("llm_atms_trace", {}).get("final_graph_stats", {})
            v = gs.get("world_state_variables", 0)
            m = gs.get("derived_memories", 0)
            s = gs.get("suspended_memories", 0)
            vars_cnt.append(v)
            mem_cnt.append(m)
            susp_cnt.append(s)
            j = r["judge"]
            d1, d2, d3 = j["dim1_eval"]["pass"], j["dim2_eval"]["pass"], j["dim3_eval"]["pass"]
            if not (d1 and d2 and d3):
                print(f"    MISS {r['uid'][:8]} ({r['type']}): SR={int(d1)} PR={int(d2)} IPA={int(d3)} | vars={v} mem={m} susp={s}")
                for dk in ("dim1_eval", "dim2_eval", "dim3_eval"):
                    if not j[dk]["pass"]:
                        print(f"      - {dk}: {j[dk]['reasoning'][:220]}")
        tot_m = sum(mem_cnt)
        tot_s = sum(susp_cnt)
        print(
            f"  Avg vars={sum(vars_cnt)/max(1,len(vars_cnt)):.1f}, "
            f"Avg derived_mems={tot_m/max(1,len(mem_cnt)):.1f}, "
            f"Avg suspended={tot_s/max(1,len(susp_cnt)):.1f} "
            f"(suspended ratio={100.0*tot_s/max(1,tot_m):.1f}%)"
        )

    # Paired bootstrap: llmatms_full vs llmatms_no_ledger and vs flat_hybrid_rag
    if full_path.exists():
        full_by_uid = {r["uid"]: r for r in json.loads(full_path.read_text(encoding="utf-8"))}
        for other in ("llmatms_no_ledger", "flat_hybrid_rag", "recent_session_summary"):
            op = run_dir / f"{other}_results.json"
            if not op.exists():
                continue
            other_by_uid = {r["uid"]: r for r in json.loads(op.read_text(encoding="utf-8"))}
            diffs = []
            for uid, r1 in full_by_uid.items():
                if uid not in other_by_uid:
                    continue
                r2 = other_by_uid[uid]
                s1 = sum(int(r1["judge"][f"dim{d}_eval"]["pass"]) for d in (1, 2, 3)) / 3.0
                s2 = sum(int(r2["judge"][f"dim{d}_eval"]["pass"]) for d in (1, 2, 3)) / 3.0
                diffs.append(100.0 * (s1 - s2))
            md, lo, hi = paired_bootstrap_ci(diffs)
            print(f"  Paired Bootstrap (llmatms_full - {other}): {md:+.1f} pts [95% CI: {lo:+.1f}, {hi:+.1f}] (N={len(diffs)})")


def analyze_lme_dir(run_dir: Path) -> None:
    sum_path = run_dir / "summary.json"
    if not sum_path.exists():
        print(f"[LongMemEval] summary.json not found in {run_dir}")
        return
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    print(f"\n================ LongMemEval-S: {run_dir.name} ================")
    for arm, st in summary.get("arms", {}).items():
        usd = est_cost_usd(st.get("prompt_tokens", 0), st.get("completion_tokens", 0))
        print(
            f"  {arm:24s} | Overall={st['Overall']:5.1f}% ({st['correct_total']}/{st['n_total']}) "
            f"| calls={st['total_calls']:4d} | ${usd:.2f}"
        )
        strata_str = " | ".join(
            f"{k}:{v['correct']}/{v['total']}" for k, v in st.get("by_stratum", {}).items()
        )
        print(f"      strata: {strata_str}")

    full_path = run_dir / "llmatms_full_results.json"
    flat_path = run_dir / "flat_hybrid_rag_results.json"
    if full_path.exists() and flat_path.exists():
        f_by = {r["question_id"]: r for r in json.loads(full_path.read_text(encoding="utf-8"))}
        b_by = {r["question_id"]: r for r in json.loads(flat_path.read_text(encoding="utf-8"))}
        diffs = [100.0 * (int(f_by[q]["judge"]["pass"]) - int(b_by[q]["judge"]["pass"])) for q in f_by if q in b_by]
        md, lo, hi = paired_bootstrap_ci(diffs)
        print(f"  Paired Bootstrap (llmatms_full - flat_hybrid_rag): {md:+.1f} pts [95% CI: {lo:+.1f}, {hi:+.1f}] (N={len(diffs)})")

        print("\n  [Disagreements: llmatms_full vs flat_hybrid_rag]")
        for q, r1 in sorted(f_by.items()):
            if q not in b_by:
                continue
            p1, p2 = bool(r1["judge"]["pass"]), bool(b_by[q]["judge"]["pass"])
            if p1 != p2:
                st = "abstention" if r1.get("abstention") else r1["question_type"]
                print(f"    {q} ({st}): llmatms={int(p1)} vs flat={int(p2)} | Q: {r1['question'][:100]}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "results"
    for name in ("step4a_stale_devval10_v4clean", "step4a_stale_devval10_v41clean"):
        if (base / name).exists():
            analyze_stale_dir(base / name)
    for name in ("step4a_lme_dev21_v4clean", "step4a_lme_dev21_v41clean", "step4a_lme_dev21_v41b_replay"):
        if (base / name).exists():
            analyze_lme_dir(base / name)
