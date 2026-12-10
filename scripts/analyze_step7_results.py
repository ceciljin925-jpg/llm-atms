"""Step 7 Unified Statistical Analyzer (Batch A + B3 Merged N=210).

Computes publication-grade paired statistics (10,000-resample Cluster Bootstrap 95% CI,
exact McNemar two-sided p-value, and 429-holdout population-weighted + macro-average accuracy):
  - E1-a: STALE Locked Test N=60 on Qwen3-235B (llmatms_full vs flat_hybrid_rag, llmatms_no_ledger, E2 Mem0)
  - E1-b: LongMemEval-S Holdout N=140 on Qwen3-235B (llmatms_full vs flat_hybrid_rag, llmatms_no_ledger, E2 Mem0)
  - E3: 45-Scenario Long-Distractor RQ2 across 6 aligned arms (with per-category breakdown & McNemar)
  - E4: Dev-Val-10 Merge-Threshold Sensitivity Curve (theta_hi vs Accuracy & Suspension Rate)
  - B3: LongMemEval-S Holdout Expanded N=210 (S1-140 + B3-70 on gpt-5.4-mini) with BOTH
        7-stratum Macro-Average AND unbiased 429-population-weighted accuracy + source-cluster Bootstrap CI.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    prob = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, round(2.0 * prob, 6))


def cluster_bootstrap_diff(
    clusters: Dict[str, List[Tuple[int, int]]],
    *,
    n_resamples: int = 10000,
    seed: int = 20261201,
) -> Dict[str, Any]:
    keys = sorted(clusters.keys())
    if not keys:
        return {}
    a_all = [x[0] for k in keys for x in clusters[k]]
    b_all = [x[1] for k in keys for x in clusters[k]]
    n = len(a_all)
    acc_a = sum(a_all) / n * 100.0
    acc_b = sum(b_all) / n * 100.0
    wins = sum(1 for a, b in zip(a_all, b_all) if a == 1 and b == 0)
    losses = sum(1 for a, b in zip(a_all, b_all) if a == 0 and b == 1)

    rng = random.Random(seed)
    diffs: List[float] = []
    m = len(keys)
    for _ in range(n_resamples):
        sa = sb = sn = 0
        for _ in range(m):
            k = keys[rng.randrange(m)]
            for a, b in clusters[k]:
                sa += a
                sb += b
                sn += 1
        diffs.append((sa - sb) / max(1, sn) * 100.0)
    diffs.sort()
    ci_lo = diffs[int(0.025 * n_resamples)]
    ci_hi = diffs[int(0.975 * n_resamples)]
    return {
        "n_items": n,
        "n_clusters": m,
        "acc_a_pct": round(acc_a, 2),
        "acc_b_pct": round(acc_b, 2),
        "diff_pts": round(acc_a - acc_b, 2),
        "ci95_lo": round(ci_lo, 2),
        "ci95_hi": round(ci_hi, 2),
        "wins_a_over_b": wins,
        "losses_a_vs_b": losses,
        "mcnemar_p": exact_mcnemar_p(wins, losses),
    }


def load_stale_arm(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    return {str(r["uid"]): r for r in json.loads(path.read_text(encoding="utf-8"))}


def load_lme_arm(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    return {str(r["question_id"]): r for r in json.loads(path.read_text(encoding="utf-8"))}


def compare_stale_arms(arm_a: Dict[str, Any], arm_b: Dict[str, Any]) -> Dict[str, Any]:
    common = sorted(set(arm_a.keys()) & set(arm_b.keys()))
    overall_c: Dict[str, List[Tuple[int, int]]] = {}
    dim_c: Dict[str, Dict[str, List[Tuple[int, int]]]] = {"SR": {}, "PR": {}, "IPA": {}}
    dmap = [("SR", "dim1_eval"), ("PR", "dim2_eval"), ("IPA", "dim3_eval")]
    for uid in common:
        ja, jb = arm_a[uid]["judge"], arm_b[uid]["judge"]
        overall_c[uid] = [(int(ja[dk]["pass"]), int(jb[dk]["pass"])) for _, dk in dmap]
        for lbl, dk in dmap:
            dim_c[lbl][uid] = [(int(ja[dk]["pass"]), int(jb[dk]["pass"]))]
    return {
        "Overall": cluster_bootstrap_diff(overall_c),
        "SR": cluster_bootstrap_diff(dim_c["SR"]),
        "PR": cluster_bootstrap_diff(dim_c["PR"]),
        "IPA": cluster_bootstrap_diff(dim_c["IPA"]),
    }


def compare_lme_arms(arm_a: Dict[str, Any], arm_b: Dict[str, Any]) -> Dict[str, Any]:
    common = sorted(set(arm_a.keys()) & set(arm_b.keys()))
    clusters: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for qid in common:
        cl = qid[:-4] if qid.endswith("_abs") else qid
        clusters[cl].append((int(arm_a[qid]["judge"]["pass"]), int(arm_b[qid]["judge"]["pass"])))
    return cluster_bootstrap_diff(clusters)


def lme_weighted_metrics(records: Sequence[Dict[str, Any]], pop_weights: Dict[str, float]) -> Dict[str, Any]:
    by_st: Dict[str, List[int]] = defaultdict(list)
    for r in records:
        st = "abstention" if r.get("abstention") else str(r["question_type"])
        by_st[st].append(int(r["judge"]["pass"]))
    strata_acc = {
        st: {"correct": sum(v), "total": len(v), "acc_pct": round(100.0 * sum(v) / len(v), 2)}
        for st, v in sorted(by_st.items())
    }
    raw_acc = round(100.0 * sum(int(r["judge"]["pass"]) for r in records) / max(1, len(records)), 2)
    macro_acc = round(statistics.mean(v["acc_pct"] for v in strata_acc.values()), 2) if strata_acc else 0.0
    pop_weighted = round(
        sum(strata_acc[st]["acc_pct"] * pop_weights.get(st, 0.0) for st in strata_acc), 2
    )
    return {
        "n_total": len(records),
        "raw_micro_acc_pct": raw_acc,
        "macro_7stratum_acc_pct": macro_acc,
        "population_429_weighted_acc_pct": pop_weighted,
        "by_stratum": strata_acc,
    }


def main() -> None:
    report: Dict[str, Any] = {}

    # 1. E1-a + E2 STALE N=60 (Qwen3-235B)
    e1a_dir = RESULTS / "step7_e1a_stale_qwen235b"
    e2_stale_dir = RESULTS / "step7_e2_mem0_stale_qwen235b"
    if e1a_dir.exists():
        full = load_stale_arm(e1a_dir / "llmatms_full_results.json")
        no_led = load_stale_arm(e1a_dir / "llmatms_no_ledger_results.json")
        rag = load_stale_arm(e1a_dir / "flat_hybrid_rag_results.json")
        mem0 = load_stale_arm(e2_stale_dir / "mem0_results.json")
        report["e1a_and_e2_stale_n60_qwen235b"] = {
            "counts": {"full": len(full), "no_ledger": len(no_led), "rag": len(rag), "mem0": len(mem0)},
            "full_vs_rag": compare_stale_arms(full, rag) if (full and rag) else {},
            "full_vs_no_ledger": compare_stale_arms(full, no_led) if (full and no_led) else {},
            "full_vs_mem0": compare_stale_arms(full, mem0) if (full and mem0) else {},
        }

    # 2. E1-b + E2 LongMemEval N=140 (Qwen3-235B)
    e1b_dir = RESULTS / "step7_e1b_lme140_qwen235b"
    e2_lme_dir = RESULTS / "step7_e2_mem0_lme140_qwen235b"
    if e1b_dir.exists():
        full = load_lme_arm(e1b_dir / "llmatms_full_results.json")
        no_led = load_lme_arm(e1b_dir / "llmatms_no_ledger_results.json")
        rag = load_lme_arm(e1b_dir / "flat_hybrid_rag_results.json")
        mem0 = load_lme_arm(e2_lme_dir / "mem0_results.json")
        report["e1b_and_e2_lme_n140_qwen235b"] = {
            "counts": {"full": len(full), "no_ledger": len(no_led), "rag": len(rag), "mem0": len(mem0)},
            "full_vs_rag": compare_lme_arms(full, rag) if (full and rag) else {},
            "full_vs_no_ledger": compare_lme_arms(full, no_led) if (full and no_led) else {},
            "full_vs_mem0": compare_lme_arms(full, mem0) if (full and mem0) else {},
        }

    # 3. E3 RQ2-45 Long Distractor
    e3_dir = RESULTS / "step7_e3_rq2_45_qwen235b"
    if (e3_dir / "summary.json").exists():
        e3_sum = json.loads((e3_dir / "summary.json").read_text(encoding="utf-8"))
        full_e3 = {r["case_id"]: r for r in json.loads((e3_dir / "llmatms_full_results.json").read_text(encoding="utf-8"))} if (e3_dir / "llmatms_full_results.json").exists() else {}
        comps = {}
        for other in ("flat_hybrid_rag", "user_profile", "llmatms_no_and_or", "llmatms_no_rollback", "llmatms_no_ledger"):
            p = e3_dir / f"{other}_results.json"
            if p.exists() and full_e3:
                od = {r["case_id"]: r for r in json.loads(p.read_text(encoding="utf-8"))}
                common = sorted(set(full_e3) & set(od))
                cl = {cid: [(int(full_e3[cid]["judge"]["pass"]), int(od[cid]["judge"]["pass"]))] for cid in common}
                comps[f"full_vs_{other}"] = cluster_bootstrap_diff(cl)
        report["e3_rq2_45_long_qwen235b"] = {"summary": e3_sum.get("arms", {}), "paired_tests": comps}

    # 4. E4 Threshold Sensitivity
    e4_dir = RESULTS / "step7_e4_threshold_qwen235b"
    if (e4_dir / "summary.json").exists():
        report["e4_threshold_sensitivity_devval10"] = json.loads((e4_dir / "summary.json").read_text(encoding="utf-8"))

    # 5. B3 LongMemEval Expanded N=210 (S1-140 + B3-70 on gpt-5.4-mini)
    s1_lme_dir = RESULTS / "step5_s1_lme_n140"
    b3_lme_dir = RESULTS / "step7_b3_lme_plus70_gpt54mini"
    b3_manifest_p = ROOT / "data/LongMemEval/holdout_b3_plus70_manifest.json"
    if b3_lme_dir.exists() and b3_manifest_p.exists():
        pop_weights = json.loads(b3_manifest_p.read_text(encoding="utf-8"))["holdout_429_population_weights"]
        merged_arms: Dict[str, Dict[str, Any]] = {}
        merged_metrics: Dict[str, Any] = {}
        for arm in ("flat_hybrid_rag", "recent_session_summary", "llmatms_full", "llmatms_no_ledger"):
            d1 = load_lme_arm(s1_lme_dir / f"{arm}_results.json")
            d2 = load_lme_arm(b3_lme_dir / f"{arm}_results.json")
            comb = dict(d1)
            comb.update(d2)
            merged_arms[arm] = comb
            merged_metrics[arm] = lme_weighted_metrics(list(comb.values()), pop_weights)
        report["b3_merged_lme_n210_gpt54mini"] = {
            "arms": merged_metrics,
            "full_vs_flat_hybrid": compare_lme_arms(merged_arms["llmatms_full"], merged_arms["flat_hybrid_rag"]),
            "full_vs_recent_summary": compare_lme_arms(merged_arms["llmatms_full"], merged_arms["recent_session_summary"]),
            "full_vs_no_ledger": compare_lme_arms(merged_arms["llmatms_full"], merged_arms["llmatms_no_ledger"]),
        }

    out_path = RESULTS / "step7_statistical_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"STEP7_STATS_WRITTEN: {out_path}")


if __name__ == "__main__":
    main()
