"""Comprehensive Statistical Analyzer & Error Attribution Exporter for Step 5 Plan S1 Confirmation Results.

Strictly follows data/freeze_manifest_v41_frozen.json statistical_protocol:
  - bootstrap_resamples = 10000, bootstrap_seed = 20261130
  - STALE clustering unit = scenario_uid
  - LongMemEval clustering unit = official source_group_id (from holdout_s1_140_manifest.json)
  - Exact two-sided McNemar binomial test on paired discordant outcomes
  - Dual pricing ledger: nominal USD (no prompt caching) + cached-adjusted effective USD
  - Full Cross-Judge Cohen's kappa summary + structured failure diagnostics for human attribution
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BOOT_N = 10000
BOOT_SEED = 20261130

PRICING = {
    "gpt-5.4-mini": (0.75, 4.50, 0.075),
    "openai/gpt-5.4-mini": (0.75, 4.50, 0.075),
    "google/gemini-3.1-flash-lite": (0.25, 1.50, 0.025),
    "anthropic/claude-sonnet-5": (2.00, 10.00, 0.20),
}


def cost_nominal_and_effective(pt: int, ct: int, cached_pt: int = 0, model: str = "gpt-5.4-mini") -> Tuple[float, float]:
    pin, pout, pcached = PRICING.get(model, (0.75, 4.50, 0.075))
    nominal = (pt / 1e6) * pin + (ct / 1e6) * pout
    uncached = max(0, pt - cached_pt)
    effective = (uncached / 1e6) * pin + (cached_pt / 1e6) * pcached + (ct / 1e6) * pout
    return nominal, effective


def paired_bootstrap_ci(diffs: List[float], n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> Tuple[float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    mean = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def cluster_bootstrap_lme(
    a_pass: Dict[str, bool],
    b_pass: Dict[str, bool],
    qid_to_cluster: Dict[str, str],
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> Tuple[float, float, float, int]:
    clusters: Dict[str, List[float]] = defaultdict(list)
    for qid, pa in a_pass.items():
        if qid in b_pass:
            cid = qid_to_cluster.get(qid, qid)
            clusters[cid].append(100.0 * (int(pa) - int(b_pass[qid])))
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


def mcnemar_exact(wins_a: int, wins_b: int) -> float:
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _stale_metrics(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    def acc(sub: List[Dict[str, Any]], key: str) -> float:
        return round(100.0 * sum(1 for r in sub if r["judge"][key]["pass"]) / len(sub), 1) if sub else 0.0

    t1 = [r for r in recs if str(r.get("type", "")).upper() == "T1"]
    t2 = [r for r in recs if str(r.get("type", "")).upper() == "T2"]
    all_q = sum(int(r["judge"][f"dim{d}_eval"]["pass"]) for r in recs for d in (1, 2, 3))
    overall = round(100.0 * all_q / max(1, 3 * len(recs)), 1)
    pt = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in recs)
    ct = sum(r.get("usage", {}).get("completion_tokens", 0) for r in recs)
    cpt = sum(r.get("usage", {}).get("cached_prompt_tokens", 0) for r in recs)
    calls = sum(r.get("usage", {}).get("calls", 0) for r in recs)
    sec = sum(r.get("usage", {}).get("elapsed_sec", 0.0) for r in recs)
    nom, eff = cost_nominal_and_effective(pt, ct, cpt, "gpt-5.4-mini")
    j_pt = sum(r.get("judge_usage", {}).get("prompt_tokens", 0) for r in recs)
    j_ct = sum(r.get("judge_usage", {}).get("completion_tokens", 0) for r in recs)
    j_nom, _ = cost_nominal_and_effective(j_pt, j_ct, 0, "google/gemini-3.1-flash-lite")
    return {
        "n": len(recs),
        "n_t1": len(t1),
        "n_t2": len(t2),
        "correct_q": all_q,
        "total_q": 3 * len(recs),
        "T1_SR": acc(t1, "dim1_eval"),
        "T1_PR": acc(t1, "dim2_eval"),
        "T1_IPA": acc(t1, "dim3_eval"),
        "T2_SR": acc(t2, "dim1_eval"),
        "T2_PR": acc(t2, "dim2_eval"),
        "T2_IPA": acc(t2, "dim3_eval"),
        "All_SR": acc(recs, "dim1_eval"),
        "All_PR": acc(recs, "dim2_eval"),
        "All_IPA": acc(recs, "dim3_eval"),
        "Overall": overall,
        "calls": calls,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_prompt_tokens": cpt,
        "elapsed_sec": round(sec, 1),
        "nominal_usd": round(nom, 2),
        "effective_usd": round(eff, 2),
        "judge_usd": round(j_nom, 3),
    }


def _stale_paired_compare(recs_a: List[Dict[str, Any]], recs_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_a = {r["uid"]: r for r in recs_a}
    by_b = {r["uid"]: r for r in recs_b}
    common = sorted(set(by_a) & set(by_b))
    overall_diffs, sr_diffs, pr_diffs, ipa_diffs = [], [], [], []
    q_wins_a = q_wins_b = 0
    ipa_wins_a = ipa_wins_b = 0
    for uid in common:
        ja, jb = by_a[uid]["judge"], by_b[uid]["judge"]
        sa = [int(ja[f"dim{d}_eval"]["pass"]) for d in (1, 2, 3)]
        sb = [int(jb[f"dim{d}_eval"]["pass"]) for d in (1, 2, 3)]
        overall_diffs.append(100.0 * (sum(sa) - sum(sb)) / 3.0)
        sr_diffs.append(100.0 * (sa[0] - sb[0]))
        pr_diffs.append(100.0 * (sa[1] - sb[1]))
        ipa_diffs.append(100.0 * (sa[2] - sb[2]))
        for va, vb in zip(sa, sb):
            if va > vb:
                q_wins_a += 1
            elif vb > va:
                q_wins_b += 1
        if sa[2] > sb[2]:
            ipa_wins_a += 1
        elif sb[2] > sa[2]:
            ipa_wins_b += 1

    om, olo, ohi = paired_bootstrap_ci(overall_diffs)
    sm, slo, shi = paired_bootstrap_ci(sr_diffs)
    pm, plo, phi = paired_bootstrap_ci(pr_diffs)
    im, ilo, ihi = paired_bootstrap_ci(ipa_diffs)
    return {
        "n_scenarios": len(common),
        "n_questions": 3 * len(common),
        "overall_diff": round(om, 2),
        "overall_ci95": [round(olo, 2), round(ohi, 2)],
        "sr_diff": round(sm, 2),
        "sr_ci95": [round(slo, 2), round(shi, 2)],
        "pr_diff": round(pm, 2),
        "pr_ci95": [round(plo, 2), round(phi, 2)],
        "ipa_diff": round(im, 2),
        "ipa_ci95": [round(ilo, 2), round(ihi, 2)],
        "q_wins_a": q_wins_a,
        "q_wins_b": q_wins_b,
        "mcnemar_p_overall": round(mcnemar_exact(q_wins_a, q_wins_b), 6),
        "ipa_wins_a": ipa_wins_a,
        "ipa_wins_b": ipa_wins_b,
        "mcnemar_p_ipa": round(mcnemar_exact(ipa_wins_a, ipa_wins_b), 6),
    }


def analyze_all(results_root: Path) -> Dict[str, Any]:
    report: Dict[str, Any] = {"stale_n60": {}, "stale_cupmem_paired": {}, "lme_n140": {}, "cross_judge": {}}

    # 1. STALE Locked Test N=60
    stale_dir = results_root / "step5_s1_stale_n60"
    arm_order = [
        "recent_session_summary",
        "user_profile",
        "flat_hybrid_rag",
        "llmatms_no_ledger",
        "llmatms_no_and_or",
        "llmatms_no_rollback",
        "llmatms_no_bipartite",
        "llmatms_full",
    ]
    stale_recs: Dict[str, List[Dict[str, Any]]] = {}
    if stale_dir.exists():
        print("\n================ [1] STALE LOCKED TEST N=60 (50-Session Full Haystack) ================")
        for arm in arm_order:
            p = stale_dir / f"{arm}_results.json"
            if not p.exists():
                continue
            recs = json.loads(p.read_text(encoding="utf-8"))
            stale_recs[arm] = recs
            m = _stale_metrics(recs)
            report["stale_n60"].setdefault("arms", {})[arm] = m
            print(
                f"  {arm:24s} (N={m['n']:2d}) | T1={m['T1_SR']:5.1f}/{m['T1_PR']:5.1f}/{m['T1_IPA']:5.1f} "
                f"| T2={m['T2_SR']:5.1f}/{m['T2_PR']:5.1f}/{m['T2_IPA']:5.1f} "
                f"| All={m['All_SR']:5.1f}/{m['All_PR']:5.1f}/{m['All_IPA']:5.1f} "
                f"| Overall={m['Overall']:5.1f}% ({m['correct_q']:3d}/{m['total_q']:3d}) "
                f"| calls={m['calls']:5d} | nom=${m['nominal_usd']:5.2f} eff=${m['effective_usd']:5.2f}"
            )

        if "llmatms_full" in stale_recs:
            print("\n  [Paired Scenario Bootstrap 95% CI & Exact McNemar: llmatms_full vs each arm]")
            comps = {}
            for other in arm_order:
                if other == "llmatms_full" or other not in stale_recs:
                    continue
                c = _stale_paired_compare(stale_recs["llmatms_full"], stale_recs[other])
                comps[other] = c
                print(
                    f"    vs {other:24s} (N={c['n_scenarios']:2d}): Overall {c['overall_diff']:+5.1f} pts "
                    f"[{c['overall_ci95'][0]:+5.1f}, {c['overall_ci95'][1]:+5.1f}] "
                    f"(W/L={c['q_wins_a']}/{c['q_wins_b']}, p={c['mcnemar_p_overall']:.4g}) | "
                    f"IPA {c['ipa_diff']:+5.1f} pts [{c['ipa_ci95'][0]:+5.1f}, {c['ipa_ci95'][1]:+5.1f}] "
                    f"(p={c['mcnemar_p_ipa']:.4g})"
                )
            report["stale_n60"]["paired_comparisons"] = comps

            # Graph health + Bipartite propagation_ops_count comparison
            full_recs = stale_recs["llmatms_full"]
            vars_l = [r["llm_atms_trace"]["final_graph_stats"]["world_state_variables"] for r in full_recs]
            mems_l = [r["llm_atms_trace"]["final_graph_stats"]["derived_memories"] for r in full_recs]
            susp_l = [r["llm_atms_trace"]["final_graph_stats"]["suspended_memories"] for r in full_recs]
            ops_full = [r["llm_atms_trace"]["final_graph_stats"]["propagation_ops_count"] for r in full_recs]
            graph_health = {
                "avg_vars": round(sum(vars_l) / max(1, len(vars_l)), 2),
                "avg_derived_memories": round(sum(mems_l) / max(1, len(mems_l)), 2),
                "avg_suspended": round(sum(susp_l) / max(1, len(susp_l)), 2),
                "suspended_ratio_pct": round(100.0 * sum(susp_l) / max(1, sum(mems_l)), 2),
                "avg_prop_ops_bipartite": round(sum(ops_full) / max(1, len(ops_full)), 1),
            }
            if "llmatms_no_bipartite" in stale_recs:
                ops_nb = [
                    r["llm_atms_trace"]["final_graph_stats"]["propagation_ops_count"]
                    for r in stale_recs["llmatms_no_bipartite"]
                ]
                graph_health["avg_prop_ops_full_scan"] = round(sum(ops_nb) / max(1, len(ops_nb)), 1)
                graph_health["bipartite_ops_reduction_x"] = round(
                    (sum(ops_nb) / max(1, len(ops_nb))) / max(1e-9, sum(ops_full) / max(1, len(ops_full))), 2
                )
            report["stale_n60"]["graph_health"] = graph_health
            print(f"\n  [Layer 3 Graph Health]: {json.dumps(graph_health, ensure_ascii=False)}")

    # 2. Nested Paired CUP-Mem N=20
    cup_dir = results_root / "step5_s1_stale_cupmem20"
    cup_file = cup_dir / "cup_mem_results.json"
    if cup_file.exists() and "llmatms_full" in stale_recs:
        cup_recs = json.loads(cup_file.read_text(encoding="utf-8"))
        cup_uids = {r["uid"] for r in cup_recs}
        matched_full = [r for r in stale_recs["llmatms_full"] if r["uid"] in cup_uids]
        m_cup = _stale_metrics(cup_recs)
        m_full20 = _stale_metrics(matched_full)
        comp_cup = _stale_paired_compare(matched_full, cup_recs)
        report["stale_cupmem_paired"] = {
            "n_completed_cupmem": len(cup_recs),
            "cup_mem": m_cup,
            "llmatms_full_matched": m_full20,
            "paired_comparison": comp_cup,
            "efficiency_ratios": {
                "calls_ratio_cup_over_llmatms": round(m_cup["calls"] / max(1, m_full20["calls"]), 2),
                "prompt_tok_ratio": round(m_cup["prompt_tokens"] / max(1, m_full20["prompt_tokens"]), 2),
                "nominal_usd_ratio": round(m_cup["nominal_usd"] / max(0.01, m_full20["nominal_usd"]), 2),
            },
        }
        print(f"\n================ [2] NESTED PAIRED OFFICIAL CUP-MEM (N={len(cup_recs)}/20) ================")
        for lbl, m in [("cup_mem (official)", m_cup), ("llmatms_full (matched)", m_full20)]:
            print(
                f"  {lbl:24s} (N={m['n']:2d}) | T1={m['T1_SR']:5.1f}/{m['T1_PR']:5.1f}/{m['T1_IPA']:5.1f} "
                f"| T2={m['T2_SR']:5.1f}/{m['T2_PR']:5.1f}/{m['T2_IPA']:5.1f} "
                f"| All={m['All_SR']:5.1f}/{m['All_PR']:5.1f}/{m['All_IPA']:5.1f} "
                f"| Overall={m['Overall']:5.1f}% | calls={m['calls']:5d} | nom=${m['nominal_usd']:5.2f}"
            )
        print(
            f"  Paired Bootstrap (llmatms_full - cup_mem): Overall {comp_cup['overall_diff']:+5.1f} pts "
            f"[{comp_cup['overall_ci95'][0]:+5.1f}, {comp_cup['overall_ci95'][1]:+5.1f}] "
            f"(W/L={comp_cup['q_wins_a']}/{comp_cup['q_wins_b']}, p={comp_cup['mcnemar_p_overall']:.4g}) | "
            f"IPA {comp_cup['ipa_diff']:+5.1f} pts [{comp_cup['ipa_ci95'][0]:+5.1f}, {comp_cup['ipa_ci95'][1]:+5.1f}]"
        )
        print(f"  Efficiency Ratios (CUP-Mem / LLM-ATMS): {json.dumps(report['stale_cupmem_paired']['efficiency_ratios'])}")

    # 3. LongMemEval-S Holdout N=140
    lme_dir = results_root / "step5_s1_lme_n140"
    lme_manifest_path = ROOT / "data" / "LongMemEval" / "holdout_s1_140_manifest.json"
    if lme_dir.exists() and lme_manifest_path.exists():
        lme_manifest = json.loads(lme_manifest_path.read_text(encoding="utf-8"))
        qid_to_cluster = lme_manifest["qid_to_group_id"]
        print("\n================ [3] LONGMEMEVAL-S HOLDOUT N=140 (7 Strata x 20, 1800-Token Equal Budget) ================")
        lme_arm_order = ["recent_session_summary", "flat_hybrid_rag", "llmatms_no_ledger", "llmatms_full"]
        lme_pass_by_arm: Dict[str, Dict[str, bool]] = {}
        lme_recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
        for arm in lme_arm_order:
            p = lme_dir / f"{arm}_results.json"
            if not p.exists():
                continue
            recs = json.loads(p.read_text(encoding="utf-8"))
            lme_recs_by_arm[arm] = recs
            lme_pass_by_arm[arm] = {r["question_id"]: bool(r["judge"]["pass"]) for r in recs}
            by_st: Dict[str, List[bool]] = defaultdict(list)
            for r in recs:
                st = "abstention" if r.get("abstention") else str(r["question_type"])
                by_st[st].append(bool(r["judge"]["pass"]))
            tot_c = sum(1 for r in recs if r["judge"]["pass"])
            acc_pct = round(100.0 * tot_c / max(1, len(recs)), 1)
            pt = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in recs)
            ct = sum(r.get("usage", {}).get("completion_tokens", 0) for r in recs)
            cpt = sum(r.get("usage", {}).get("cached_prompt_tokens", 0) for r in recs)
            calls = sum(r.get("usage", {}).get("calls", 0) for r in recs)
            nom, eff = cost_nominal_and_effective(pt, ct, cpt, "gpt-5.4-mini")
            st_summary = {
                k: {"correct": sum(v), "total": len(v), "acc": round(100.0 * sum(v) / len(v), 1)}
                for k, v in sorted(by_st.items())
            }
            report["lme_n140"].setdefault("arms", {})[arm] = {
                "n": len(recs),
                "correct": tot_c,
                "Overall": acc_pct,
                "by_stratum": st_summary,
                "calls": calls,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_prompt_tokens": cpt,
                "nominal_usd": round(nom, 2),
                "effective_usd": round(eff, 2),
            }
            st_str = " | ".join(f"{k}:{v['correct']}/{v['total']}" for k, v in st_summary.items())
            print(
                f"  {arm:24s} (N={len(recs):3d}) | Overall={acc_pct:5.1f}% ({tot_c:3d}/{len(recs):3d}) "
                f"| calls={calls:5d} | nom=${nom:5.2f} eff=${eff:5.2f}"
            )
            print(f"      {st_str}")

        if "llmatms_full" in lme_pass_by_arm:
            print("\n  [Cluster Bootstrap 95% CI over Official source_group_id & Exact McNemar]")
            lme_comps = {}
            for other in ["flat_hybrid_rag", "recent_session_summary", "llmatms_no_ledger"]:
                if other not in lme_pass_by_arm:
                    continue
                md, lo, hi, k = cluster_bootstrap_lme(lme_pass_by_arm["llmatms_full"], lme_pass_by_arm[other], qid_to_cluster)
                common_q = set(lme_pass_by_arm["llmatms_full"]) & set(lme_pass_by_arm[other])
                wa = sum(1 for q in common_q if lme_pass_by_arm["llmatms_full"][q] and not lme_pass_by_arm[other][q])
                wb = sum(1 for q in common_q if not lme_pass_by_arm["llmatms_full"][q] and lme_pass_by_arm[other][q])
                mp = mcnemar_exact(wa, wb)
                lme_comps[other] = {
                    "n_questions": len(common_q),
                    "n_clusters": k,
                    "diff": round(md, 2),
                    "ci95": [round(lo, 2), round(hi, 2)],
                    "wins_a": wa,
                    "wins_b": wb,
                    "mcnemar_p": round(mp, 6),
                }
                print(
                    f"    vs {other:24s}: {md:+5.1f} pts [95% CI: {lo:+5.1f}, {hi:+5.1f}] "
                    f"({k} clusters, W/L={wa}/{wb}, McNemar p={mp:.4g})"
                )
            report["lme_n140"]["paired_comparisons"] = lme_comps

    # 4. Cross-Judge Audit
    cj_path = results_root / "step5_s1_cross_judge" / "cross_judge_summary.json"
    if cj_path.exists():
        cj = json.loads(cj_path.read_text(encoding="utf-8"))
        report["cross_judge"] = cj
        print("\n================ [4] CROSS-JUDGE CALIBRATION (Gemini 3.1 Flash Lite vs Claude Sonnet 5) ================")
        ov = cj.get("overall", {})
        print(
            f"  COMBINED (N={ov.get('n',0)} verdicts): Agreement={ov.get('agreement_pct',0):.2f}% | "
            f"Cohen's kappa={ov.get('kappa',0):.4f} (95% CI: {ov.get('kappa_ci95')}) | "
            f"Primary pass={ov.get('primary_pass_pct',0):.1f}% vs Sonnet5 pass={ov.get('cross_pass_pct',0):.1f}%"
        )
        if cj.get("stale", {}).get("overall"):
            so = cj["stale"]["overall"]
            print(
                f"  STALE    (N={so['n']} verdicts / {cj['stale']['n_scenarios']} scenarios): "
                f"Agreement={so['agreement_pct']:.2f}% | kappa={so['kappa']:.4f} {so['kappa_ci95']} | "
                f"Primary={so['primary_pass_pct']:.1f}% vs Sonnet5={so['cross_pass_pct']:.1f}%"
            )
            for dk, dv in cj["stale"].get("by_dimension", {}).items():
                print(f"      STALE {dk:3s}: N={dv['n']} Agree={dv['agreement_pct']:.1f}% kappa={dv['kappa']:.4f}")
        if cj.get("longmemeval", {}).get("overall"):
            lo = cj["longmemeval"]["overall"]
            print(
                f"  LME-S    (N={lo['n']} verdicts): Agreement={lo['agreement_pct']:.2f}% | "
                f"kappa={lo['kappa']:.4f} {lo['kappa_ci95']} | "
                f"Primary={lo['primary_pass_pct']:.1f}% vs Sonnet5={lo['cross_pass_pct']:.1f}%"
            )
        print(f"  Cross-Judge Usage: {json.dumps(cj.get('usage', {}))}")

    # 5. Export Detailed Failure Audit for Error Attribution
    failure_audit: Dict[str, Any] = {"stale_full_failures": [], "lme_full_failures": []}
    if "llmatms_full" in stale_recs:
        stale_raw_path = ROOT / "data" / "STALE" / "T1_T2_400_FULL.json"
        stale_meta_by_uid = {}
        if stale_raw_path.exists():
            for it in json.loads(stale_raw_path.read_text(encoding="utf-8")):
                stale_meta_by_uid[str(it["uid"])] = {
                    "M_old": it.get("M_old", ""),
                    "M_new": it.get("M_new", ""),
                    "explanation": it.get("explanation", ""),
                    "relevant_session_index": it.get("relevant_session_index", []),
                    "probing_queries": it.get("probing_queries", {}),
                }
        for r in stale_recs["llmatms_full"]:
            j = r["judge"]
            d1, d2, d3 = j["dim1_eval"]["pass"], j["dim2_eval"]["pass"], j["dim3_eval"]["pass"]
            if not (d1 and d2 and d3):
                meta = stale_meta_by_uid.get(r["uid"], {})
                qtraces = r.get("llm_atms_trace", {}).get("query_traces", {})
                failure_audit["stale_full_failures"].append(
                    {
                        "uid": r["uid"],
                        "type": r["type"],
                        "SR": d1,
                        "PR": d2,
                        "IPA": d3,
                        "M_old": meta.get("M_old", ""),
                        "M_new": meta.get("M_new", ""),
                        "explanation": meta.get("explanation", ""),
                        "graph_stats": r.get("llm_atms_trace", {}).get("final_graph_stats", {}),
                        "failed_dims": {
                            f"dim{d}": {
                                "query": meta.get("probing_queries", {}).get(f"dim{d}_query", ""),
                                "response": r["target_model_responses"].get(f"dim{d}_response", "")[:500],
                                "judge_reasoning": j[f"dim{d}_eval"].get("reasoning", ""),
                                "readout_context_preview": qtraces.get(f"dim{d}", {})
                                .get("readout", {})
                                .get("rendered_prompt_context", "")[:1200],
                            }
                            for d in (1, 2, 3)
                            if not j[f"dim{d}_eval"]["pass"]
                        },
                    }
                )

    if (lme_dir / "llmatms_full_results.json").exists():
        lme_full = json.loads((lme_dir / "llmatms_full_results.json").read_text(encoding="utf-8"))
        lme_flat_by = {}
        if (lme_dir / "flat_hybrid_rag_results.json").exists():
            lme_flat_by = {r["question_id"]: r for r in json.loads((lme_dir / "flat_hybrid_rag_results.json").read_text(encoding="utf-8"))}
        lme_raw_by = {}
        lme_raw_p = ROOT / "data" / "LongMemEval" / "holdout_s1_140.json"
        if lme_raw_p.exists():
            lme_raw_by = {str(x["question_id"]): x for x in json.loads(lme_raw_p.read_text(encoding="utf-8"))}
        for r in lme_full:
            if not r["judge"]["pass"]:
                qid = r["question_id"]
                raw = lme_raw_by.get(qid, {})
                flat_r = lme_flat_by.get(qid)
                failure_audit["lme_full_failures"].append(
                    {
                        "question_id": qid,
                        "stratum": "abstention" if r.get("abstention") else r["question_type"],
                        "question": r.get("question", ""),
                        "answer": str(raw.get("answer", "")),
                        "hypothesis": r.get("hypothesis", "")[:500],
                        "flat_hybrid_passed": bool(flat_r["judge"]["pass"]) if flat_r else None,
                        "graph_stats": r.get("llm_atms_trace", {}).get("final_graph_stats", {}),
                        "readout_meta": {
                            k: v
                            for k, v in r.get("llm_atms_trace", {}).get("readout", {}).items()
                            if k != "rendered_prompt_context"
                        },
                        "readout_context_preview": r.get("llm_atms_trace", {})
                        .get("readout", {})
                        .get("rendered_prompt_context", "")[:1200],
                    }
                )

    out_report = results_root / "step5_s1_statistical_report.json"
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_fail = results_root / "step5_s1_failure_audit.json"
    out_fail.write_text(json.dumps(failure_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote statistical report -> {out_report}")
    print(
        f"Wrote failure audit -> {out_fail} "
        f"(STALE failed scenarios={len(failure_audit['stale_full_failures'])}, "
        f"LME failed questions={len(failure_audit['lme_full_failures'])})"
    )
    return report


if __name__ == "__main__":
    analyze_all(ROOT / "results")
