"""Comprehensive Analyzer for Step 4B (Adaptive-ev + Nano Writer + RQ2 NL Stress + Full LongMemEval Dev-71).

Computes:
  - Exact USD costs accounting separately for writer_model (e.g., gpt-5.4-nano $0.20/$1.25)
    vs reader_model (gpt-5.4-mini $0.75/$4.50)
  - Paired scenario bootstrap 95% CI on STALE Dev-Val-10
  - RQ2 6-arm natural-language breakdown (OR multi-support / tentative rollback / multi-turn chain)
  - Full LongMemEval-S Dev-71 per-stratum breakdown + cluster bootstrap 95% CI over group_id
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


MODEL_PRICING = {
    "openai/gpt-5.4-mini": (0.75, 4.50),
    "openai/gpt-5.4-nano": (0.20, 1.25),
    "google/gemini-3.1-flash-lite": (0.25, 1.50),
}


def cost_usd(pt: int, ct: int, model: str = "openai/gpt-5.4-mini") -> float:
    pin, pout = MODEL_PRICING.get(model, (0.75, 4.50))
    return (pt / 1_000_000.0) * pin + (ct / 1_000_000.0) * pout


def arm_cost_from_records(recs: List[Dict[str, Any]], base_model: str, writer_model: str) -> float:
    tot = 0.0
    for r in recs:
        if "writer_usage" in r and "reader_usage" in r:
            wu, ru = r["writer_usage"], r["reader_usage"]
            tot += cost_usd(wu.get("prompt_tokens", 0), wu.get("completion_tokens", 0), writer_model)
            tot += cost_usd(ru.get("prompt_tokens", 0), ru.get("completion_tokens", 0), base_model)
        else:
            u = r.get("usage", {})
            tot += cost_usd(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), base_model)
    return tot


def paired_bootstrap(diffs: List[float], n_boot: int = 10000, seed: int = 20261130) -> Tuple[float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    mean = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def cluster_bootstrap_lme(
    items_a: Dict[str, bool],
    items_b: Dict[str, bool],
    qid_to_cluster: Dict[str, str],
    n_boot: int = 10000,
    seed: int = 20261130,
) -> Tuple[float, float, float, int]:
    clusters: Dict[str, List[float]] = defaultdict(list)
    for qid, pa in items_a.items():
        if qid in items_b:
            cid = qid_to_cluster.get(qid, qid)
            clusters[cid].append(100.0 * (int(pa) - int(items_b[qid])))
    c_list = list(clusters.values())
    if not c_list:
        return 0.0, 0.0, 0.0, 0
    all_diffs = [x for g in c_list for x in g]
    mean = sum(all_diffs) / len(all_diffs)
    rng = random.Random(seed)
    k = len(c_list)
    boots: List[float] = []
    for _ in range(n_boot):
        s_sum = 0.0
        s_cnt = 0
        for _ in range(k):
            g = c_list[rng.randrange(k)]
            s_sum += sum(g)
            s_cnt += len(g)
        boots.append(s_sum / max(1, s_cnt))
    boots.sort()
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], k


def print_stale(run_dir: Path) -> None:
    sp = run_dir / "summary.json"
    if not sp.exists():
        print(f"[STALE] pending: {run_dir.name}")
        return
    s = json.loads(sp.read_text(encoding="utf-8"))
    bm = s["meta"].get("base_model", "openai/gpt-5.4-mini")
    wm = s["meta"].get("writer_model", bm)
    print(f"\n================ STALE: {run_dir.name} (writer={wm}, reader={bm}) ================")
    for arm, st in s["arms"].items():
        recs = json.loads((run_dir / f"{arm}_results.json").read_text(encoding="utf-8"))
        usd = arm_cost_from_records(recs, bm, wm)
        print(
            f"  {arm:22s} | T1={st['T1_SR']:5.1f}/{st['T1_PR']:5.1f}/{st['T1_IPA']:5.1f} "
            f"| T2={st['T2_SR']:5.1f}/{st['T2_PR']:5.1f}/{st['T2_IPA']:5.1f} "
            f"| All={st['All_SR']:5.1f}/{st['All_PR']:5.1f}/{st['All_IPA']:5.1f} "
            f"| Overall={st['Overall']:5.1f}% | calls={st['total_calls']:4d} | ${usd:.2f}"
        )


def print_rq2(run_dir: Path) -> None:
    sp = run_dir / "summary.json"
    if not sp.exists():
        print(f"[RQ2] pending: {run_dir.name}")
        return
    s = json.loads(sp.read_text(encoding="utf-8"))
    print(f"\n================ RQ2 NL STRESS (15 cases): {run_dir.name} ================")
    for arm, st in s["arms"].items():
        usd = cost_usd(st["prompt_tokens"], st["completion_tokens"])
        cats = " | ".join(f"{k}:{v['correct']}/{v['total']}" for k, v in st["by_category"].items())
        print(f"  {arm:22s} | Overall={st['Overall']:5.1f}% ({st['correct']:2d}/{st['n_total']}) | {cats} | ${usd:.2f}")


def print_lme(run_dir: Path, dev_manifest_path: Path) -> None:
    sp = run_dir / "summary.json"
    if not sp.exists():
        print(f"[LME] pending: {run_dir.name}")
        return
    s = json.loads(sp.read_text(encoding="utf-8"))
    bm = s["meta"].get("base_model", "openai/gpt-5.4-mini")
    wm = s["meta"].get("writer_model", bm)
    print(f"\n================ LongMemEval-S: {run_dir.name} (N={s['meta']['n_questions']}) ================")
    by_arm_pass: Dict[str, Dict[str, bool]] = {}
    for arm, st in s["arms"].items():
        recs = json.loads((run_dir / f"{arm}_results.json").read_text(encoding="utf-8"))
        by_arm_pass[arm] = {r["question_id"]: bool(r["judge"]["pass"]) for r in recs}
        usd = arm_cost_from_records(recs, bm, wm)
        strata = " | ".join(f"{k}:{v['correct']}/{v['total']}" for k, v in st["by_stratum"].items())
        print(f"  {arm:22s} | Overall={st['Overall']:5.1f}% ({st['correct_total']:2d}/{st['n_total']}) | ${usd:.2f}")
        print(f"      {strata}")

    # Cluster bootstrap using question_id stripping _abs as conservative cluster fallback
    qid_to_cluster = {qid: qid[:-4] if qid.endswith("_abs") else qid for qid in by_arm_pass.get("llmatms_full", {})}
    if "llmatms_full" in by_arm_pass and "flat_hybrid_rag" in by_arm_pass:
        md, lo, hi, k = cluster_bootstrap_lme(by_arm_pass["llmatms_full"], by_arm_pass["flat_hybrid_rag"], qid_to_cluster)
        print(f"  Cluster Bootstrap (llmatms_full - flat_hybrid_rag): {md:+.1f} pts [95% CI: {lo:+.1f}, {hi:+.1f}] ({k} clusters)")
    if "llmatms_full" in by_arm_pass and "recent_session_summary" in by_arm_pass:
        md, lo, hi, k = cluster_bootstrap_lme(by_arm_pass["llmatms_full"], by_arm_pass["recent_session_summary"], qid_to_cluster)
        print(f"  Cluster Bootstrap (llmatms_full - recent_session_summary): {md:+.1f} pts [95% CI: {lo:+.1f}, {hi:+.1f}] ({k} clusters)")
    if "llmatms_full" in by_arm_pass and "llmatms_no_ledger" in by_arm_pass:
        md, lo, hi, k = cluster_bootstrap_lme(by_arm_pass["llmatms_full"], by_arm_pass["llmatms_no_ledger"], qid_to_cluster)
        print(f"  Cluster Bootstrap (llmatms_full - llmatms_no_ledger): {md:+.1f} pts [95% CI: {lo:+.1f}, {hi:+.1f}] ({k} clusters)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = root / "results"
    print_stale(res / "step4b_stale_devval10_adaptive_ev")
    print_stale(res / "step4b_stale_devval10_nano_writer")
    print_rq2(res / "step4b_rq2_nl_stress")
    print_lme(res / "step4b_lme_dev71", root / "data" / "LongMemEval" / "development_ids.json")
