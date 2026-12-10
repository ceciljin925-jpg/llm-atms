"""Step 7 Batch B Unified Statistical Analyzer (B1-Dev, B2-a CUP-Mem N=40, B2-b Mem0 N=60, B1-Test N=60).

Computes publication-grade paired statistics (10,000-resample scenario-clustered Bootstrap 95% CI,
exact two-sided McNemar p-value, T1/T2 breakdown, efficiency ratios, and v5 tri-state telemetry).
Outputs: results/step7_batch_b_statistical_report.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_step7_results import (
    cluster_bootstrap_diff,
    compare_lme_arms,
    compare_stale_arms,
    load_lme_arm,
    load_stale_arm,
)

RESULTS = ROOT / "results"


def _compare_stale_by_type(
    arm_a: Dict[str, Any], arm_b: Dict[str, Any], target_type: str
) -> Dict[str, Any]:
    sub_a = {u: r for u, r in arm_a.items() if str(r.get("type", "")).upper() == target_type}
    sub_b = {u: r for u, r in arm_b.items() if str(r.get("type", "")).upper() == target_type}
    return compare_stale_arms(sub_a, sub_b)


def _cost_and_calls(arm_map: Dict[str, Any], uids: List[str], *, in_rate: float = 0.75, out_rate: float = 4.50) -> Dict[str, Any]:
    recs = [arm_map[u] for u in uids if u in arm_map]
    calls = sum(int(r.get("usage", {}).get("calls", 0) or 0) for r in recs)
    pt = sum(int(r.get("usage", {}).get("prompt_tokens", 0) or 0) for r in recs)
    ct = sum(int(r.get("usage", {}).get("completion_tokens", 0) or 0) for r in recs)
    usd = pt / 1e6 * in_rate + ct / 1e6 * out_rate
    return {
        "n": len(recs),
        "calls": calls,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "est_usd": round(usd, 4),
    }


def main() -> None:
    report: Dict[str, Any] = {}

    # 1. B1-Dev: STALE Dev-Val-10 & LongMemEval Dev
    b1_dev_stale = RESULTS / "step7_b1_dev_stale_devval10"
    v41_dev_stale = RESULTS / "step4b_stale_devval10_adaptive_ev"
    if b1_dev_stale.exists():
        v41 = load_stale_arm(v41_dev_stale / "llmatms_full_results.json")
        v5_rt = load_stale_arm(b1_dev_stale / "v5_readtime_only_results.json")
        v5_full = load_stale_arm(b1_dev_stale / "v5_full_results.json")
        v5_nv = load_stale_arm(b1_dev_stale / "v5_no_verifier_results.json")
        v5_nc = load_stale_arm(b1_dev_stale / "v5_no_crossdate_results.json")
        sum_j = json.loads((b1_dev_stale / "summary.json").read_text(encoding="utf-8")) if (b1_dev_stale / "summary.json").exists() else {}
        report["b1_dev_stale_devval10"] = {
            "summary": sum_j.get("arms", {}),
            "v5_full_vs_v41": compare_stale_arms(v5_full, v41) if (v5_full and v41) else {},
            "v5_readtime_only_vs_v41": compare_stale_arms(v5_rt, v41) if (v5_rt and v41) else {},
            "v5_full_vs_v5_readtime_only": compare_stale_arms(v5_full, v5_rt) if (v5_full and v5_rt) else {},
            "v5_full_vs_v5_no_verifier": compare_stale_arms(v5_full, v5_nv) if (v5_full and v5_nv) else {},
            "v5_full_vs_v5_no_crossdate": compare_stale_arms(v5_full, v5_nc) if (v5_full and v5_nc) else {},
        }

    b1_dev_lme71 = RESULTS / "step7_b1_dev_lme_dev71_replay"
    v41_dev_lme71 = RESULTS / "step4b_lme_dev71"
    if b1_dev_lme71.exists() and v41_dev_lme71.exists():
        a_v5 = load_lme_arm(b1_dev_lme71 / "v5_readtime_only_results.json")
        a_v41 = load_lme_arm(v41_dev_lme71 / "llmatms_full_results.json")
        report["b1_dev_lme_dev71_replay"] = {
            "v5_readtime_vs_v41": compare_lme_arms(a_v5, a_v41) if (a_v5 and a_v41) else {},
        }

    b1_dev_lme21 = RESULTS / "step7_b1_dev_lme_dev21_full"
    if b1_dev_lme21.exists() and v41_dev_lme71.exists():
        a_v5 = load_lme_arm(b1_dev_lme21 / "v5_full_results.json")
        a_v41 = load_lme_arm(v41_dev_lme71 / "llmatms_full_results.json")
        report["b1_dev_lme_dev21_full"] = {
            "v5_full_vs_v41": compare_lme_arms(a_v5, a_v41) if (a_v5 and a_v41) else {},
        }

    # Final frozen v5 (v5.3-Reason: System-1 Write / System-2 Read-Time Verification) Dev gate
    b1_dev_v53r_stale = RESULTS / "step7_b1_dev_v53_reason_stale_devval10"
    if b1_dev_v53r_stale.exists() and v41_dev_stale.exists():
        v41 = load_stale_arm(v41_dev_stale / "llmatms_full_results.json")
        v53r_path = b1_dev_v53r_stale / "v51_full_results.json"
        if not v53r_path.exists():
            v53r_path = b1_dev_v53r_stale / "v5_readtime_only_results.json"
        v53r = load_stale_arm(v53r_path)
        sum_j = json.loads((b1_dev_v53r_stale / "summary.json").read_text(encoding="utf-8")) if (b1_dev_v53r_stale / "summary.json").exists() else {}
        report["b1_dev_final_v5_frozen_stale_devval10"] = {
            "summary": sum_j.get("arms", {}),
            "v5_frozen_vs_v41": compare_stale_arms(v53r, v41) if (v53r and v41) else {},
        }

    b1_dev_v53r_lme = RESULTS / "step7_b1_dev_v53_reason_lme_dev71"
    if b1_dev_v53r_lme.exists() and v41_dev_lme71.exists():
        a_v53r = load_lme_arm(b1_dev_v53r_lme / "v5_readtime_only_results.json")
        a_v41 = load_lme_arm(v41_dev_lme71 / "llmatms_full_results.json")
        sum_j = json.loads((b1_dev_v53r_lme / "summary.json").read_text(encoding="utf-8")) if (b1_dev_v53r_lme / "summary.json").exists() else {}
        report["b1_dev_final_v5_frozen_lme_dev71"] = {
            "summary": sum_j.get("arms", {}),
            "v5_frozen_vs_v41": compare_lme_arms(a_v53r, a_v41) if (a_v53r and a_v41) else {},
        }

    # 2. B2-b: Closed-weight gpt-5.4-mini Official Mem0 STALE N=60
    s1_dir = RESULTS / "step5_s1_stale_n60"
    b2_mem0_dir = RESULTS / "step7_b2_mem0_stale_gpt54mini"
    if b2_mem0_dir.exists() and s1_dir.exists():
        s1_full = load_stale_arm(s1_dir / "llmatms_full_results.json")
        s1_rag = load_stale_arm(s1_dir / "flat_hybrid_rag_results.json")
        mem0_gpt = load_stale_arm(b2_mem0_dir / "mem0_results.json")
        common = sorted(set(s1_full) & set(mem0_gpt))
        report["b2b_mem0_stale_n60_gpt54mini"] = {
            "n_paired": len(common),
            "full_vs_mem0_all": compare_stale_arms(s1_full, mem0_gpt) if common else {},
            "full_vs_mem0_T1": _compare_stale_by_type(s1_full, mem0_gpt, "T1") if common else {},
            "full_vs_mem0_T2": _compare_stale_by_type(s1_full, mem0_gpt, "T2") if common else {},
            "mem0_vs_rag_all": compare_stale_arms(mem0_gpt, s1_rag) if (mem0_gpt and s1_rag) else {},
            "efficiency_full": _cost_and_calls(s1_full, common),
            "efficiency_mem0": _cost_and_calls(mem0_gpt, common),
        }

    # 3. B2-a: Closed-weight gpt-5.4-mini Official CUP-Mem Paired N=40
    b2_cup_dir = RESULTS / "step7_b2_cupmem_n40_gpt54mini"
    if b2_cup_dir.exists() and s1_dir.exists():
        s1_full = load_stale_arm(s1_dir / "llmatms_full_results.json")
        cup40 = load_stale_arm(b2_cup_dir / "cup_mem_n40_merged_results.json")
        common40 = sorted(set(s1_full) & set(cup40))
        eff_full = _cost_and_calls(s1_full, common40)
        eff_cup = _cost_and_calls(cup40, common40)
        report["b2a_cupmem_paired_n40_gpt54mini"] = {
            "n_paired": len(common40),
            "full_vs_cupmem_all": compare_stale_arms(s1_full, cup40) if common40 else {},
            "full_vs_cupmem_T1": _compare_stale_by_type(s1_full, cup40, "T1") if common40 else {},
            "full_vs_cupmem_T2": _compare_stale_by_type(s1_full, cup40, "T2") if common40 else {},
            "efficiency_full": eff_full,
            "efficiency_cupmem": eff_cup,
            "ratios_cup_over_full": {
                "calls_ratio": round(eff_cup["calls"] / max(1, eff_full["calls"]), 2),
                "prompt_tokens_ratio": round(eff_cup["prompt_tokens"] / max(1, eff_full["prompt_tokens"]), 2),
                "cost_ratio": round(eff_cup["est_usd"] / max(0.0001, eff_full["est_usd"]), 2),
            },
        }

    # 4. B1-Test: Brand-new sealed STALE Locked Test-B N=60 (frozen v4.1 vs frozen v5)
    b1_test_dir = RESULTS / "step7_b1_v5_blind_n60_gpt54mini"
    if b1_test_dir.exists():
        v41 = load_stale_arm(b1_test_dir / "v41_full_results.json")
        v5_full = load_stale_arm(b1_test_dir / "v5_full_results.json")
        v5_nr = load_stale_arm(b1_test_dir / "v5_noreason_results.json")
        no_led = load_stale_arm(b1_test_dir / "llmatms_no_ledger_results.json")
        rag = load_stale_arm(b1_test_dir / "flat_hybrid_rag_results.json")
        sum_j = json.loads((b1_test_dir / "summary.json").read_text(encoding="utf-8")) if (b1_test_dir / "summary.json").exists() else {}
        report["b1_test_blind_n60_gpt54mini"] = {
            "summary": sum_j.get("arms", {}),
            "v5_full_vs_v41_all": compare_stale_arms(v5_full, v41) if (v5_full and v41) else {},
            "v5_full_vs_v41_T1": _compare_stale_by_type(v5_full, v41, "T1") if (v5_full and v41) else {},
            "v5_full_vs_v41_T2": _compare_stale_by_type(v5_full, v41, "T2") if (v5_full and v41) else {},
            "v5_full_vs_v5_noreason_all": compare_stale_arms(v5_full, v5_nr) if (v5_full and v5_nr) else {},
            "v5_full_vs_v5_noreason_T1": _compare_stale_by_type(v5_full, v5_nr, "T1") if (v5_full and v5_nr) else {},
            "v5_full_vs_v5_noreason_T2": _compare_stale_by_type(v5_full, v5_nr, "T2") if (v5_full and v5_nr) else {},
            "v5_noreason_vs_v41_all": compare_stale_arms(v5_nr, v41) if (v5_nr and v41) else {},
            "v41_vs_no_ledger_all": compare_stale_arms(v41, no_led) if (v41 and no_led) else {},
            "v5_full_vs_no_ledger_all": compare_stale_arms(v5_full, no_led) if (v5_full and no_led) else {},
            "v5_full_vs_rag_all": compare_stale_arms(v5_full, rag) if (v5_full and rag) else {},
            "v41_vs_rag_all": compare_stale_arms(v41, rag) if (v41 and rag) else {},
        }

    # 5. Bonus A1: Frozen v5_full replay on Step 5 STALE S1-60 (+ paired vs CUP-Mem N=40, Mem0 N=60, and Pooled N=120)
    a1_dir = RESULTS / "step7_bonus_a1_v5_s1_stale60_gpt54mini"
    if a1_dir.exists() and s1_dir.exists():
        v5_s1 = load_stale_arm(a1_dir / "v5_full_results.json")
        v41_s1 = load_stale_arm(s1_dir / "llmatms_full_results.json")
        sum_a1 = json.loads((a1_dir / "summary.json").read_text(encoding="utf-8")) if (a1_dir / "summary.json").exists() else {}
        a1_block: Dict[str, Any] = {
            "summary": sum_a1.get("arms", {}),
            "v5_full_vs_v41_s1_all": compare_stale_arms(v5_s1, v41_s1),
            "v5_full_vs_v41_s1_T1": _compare_stale_by_type(v5_s1, v41_s1, "T1"),
            "v5_full_vs_v41_s1_T2": _compare_stale_by_type(v5_s1, v41_s1, "T2"),
        }
        if b2_cup_dir.exists():
            cup40 = load_stale_arm(b2_cup_dir / "cup_mem_n40_merged_results.json")
            common40 = sorted(set(v5_s1) & set(cup40))
            eff_v41_40 = _cost_and_calls(v41_s1, common40)
            eff_v5_replay_40 = _cost_and_calls(v5_s1, common40)
            # v5 end-to-end cost on paired N=40 = v4.1 extraction+write + v5 verifier marginal delta (approx v4.1 + v5_replay_verifier)
            v5_verif_40_usd = sum(
                (int((v5_s1[u].get("verifier_usage") or {}).get("prompt_tokens", 0)) / 1e6 * 0.75
                 + int((v5_s1[u].get("verifier_usage") or {}).get("completion_tokens", 0)) / 1e6 * 4.50)
                for u in common40
            )
            v5_verif_40_calls = sum(int((v5_s1[u].get("verifier_usage") or {}).get("calls", 0)) for u in common40)
            eff_cup40 = _cost_and_calls(cup40, common40)
            v5_e2e_usd_40 = round(eff_v41_40["est_usd"] + v5_verif_40_usd, 4)
            v5_e2e_calls_40 = eff_v41_40["calls"] + v5_verif_40_calls
            a1_block["v5_full_vs_cupmem_n40_all"] = compare_stale_arms(v5_s1, cup40)
            a1_block["v5_full_vs_cupmem_n40_T1"] = _compare_stale_by_type(v5_s1, cup40, "T1")
            a1_block["v5_full_vs_cupmem_n40_T2"] = _compare_stale_by_type(v5_s1, cup40, "T2")
            a1_block["efficiency_v5_e2e_n40"] = {
                "calls": v5_e2e_calls_40,
                "verifier_marginal_calls": v5_verif_40_calls,
                "verifier_marginal_usd": round(v5_verif_40_usd, 4),
                "est_e2e_usd": v5_e2e_usd_40,
                "replay_total_usd": eff_v5_replay_40["est_usd"],
            }
            a1_block["ratios_cup_over_v5_e2e_n40"] = {
                "calls_ratio": round(eff_cup40["calls"] / max(1, v5_e2e_calls_40), 2),
                "cost_ratio": round(eff_cup40["est_usd"] / max(0.0001, v5_e2e_usd_40), 2),
            }
        if b2_mem0_dir.exists():
            mem0_gpt = load_stale_arm(b2_mem0_dir / "mem0_results.json")
            a1_block["v5_full_vs_mem0_n60_all"] = compare_stale_arms(v5_s1, mem0_gpt)
            a1_block["v5_full_vs_mem0_n60_T1"] = _compare_stale_by_type(v5_s1, mem0_gpt, "T1")
            a1_block["v5_full_vs_mem0_n60_T2"] = _compare_stale_by_type(v5_s1, mem0_gpt, "T2")
        if b1_test_dir.exists():
            v41_b1 = load_stale_arm(b1_test_dir / "v41_full_results.json")
            v5_b1 = load_stale_arm(b1_test_dir / "v5_full_results.json")
            pooled_v41 = {**v41_s1, **v41_b1}
            pooled_v5 = {**v5_s1, **v5_b1}
            a1_block["pooled_stale_n120_v5_full_vs_v41_all"] = compare_stale_arms(pooled_v5, pooled_v41)
            a1_block["pooled_stale_n120_v5_full_vs_v41_T1"] = _compare_stale_by_type(pooled_v5, pooled_v41, "T1")
            a1_block["pooled_stale_n120_v5_full_vs_v41_T2"] = _compare_stale_by_type(pooled_v5, pooled_v41, "T2")
        report["bonus_a1_v5_s1_stale60_and_pooled_n120"] = a1_block

    # 6. Bonus A2: Frozen v5_full replay on Step 5 LongMemEval-S Holdout N=140
    a2_dir = RESULTS / "step7_bonus_a2_v5_s1_lme140_gpt54mini"
    s1_lme_dir = RESULTS / "step5_s1_lme_n140"
    if a2_dir.exists() and s1_lme_dir.exists():
        v5_lme = load_lme_arm(a2_dir / "v5_full_results.json")
        v41_lme = load_lme_arm(s1_lme_dir / "llmatms_full_results.json")
        rag_lme = load_lme_arm(s1_lme_dir / "flat_hybrid_rag_results.json")
        noled_lme = load_lme_arm(s1_lme_dir / "llmatms_no_ledger_results.json")
        sum_a2 = json.loads((a2_dir / "summary.json").read_text(encoding="utf-8")) if (a2_dir / "summary.json").exists() else {}
        report["bonus_a2_v5_s1_lme140"] = {
            "summary": sum_a2.get("arms", {}),
            "v5_full_vs_v41_lme140": compare_lme_arms(v5_lme, v41_lme),
            "v5_full_vs_rag_lme140": compare_lme_arms(v5_lme, rag_lme),
            "v5_full_vs_no_ledger_lme140": compare_lme_arms(v5_lme, noled_lme),
        }

    # 7. Bonus A3: B1-Test Sonnet-5 Cross-Judge Summary (+ Combined 252-verdict cross-judge pool)
    a3_dir = RESULTS / "step7_bonus_a3_b1test_cross_judge"
    if (a3_dir / "cross_judge_summary.json").exists():
        cj_a3 = json.loads((a3_dir / "cross_judge_summary.json").read_text(encoding="utf-8"))
        report["bonus_a3_b1test_cross_judge"] = cj_a3

    out_path = RESULTS / "step7_batch_b_statistical_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BATCH_B_STATS_WRITTEN: {out_path}")


if __name__ == "__main__":
    main()
