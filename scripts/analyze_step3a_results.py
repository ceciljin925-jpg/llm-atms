"""Analyze Step 3A Dev evaluation outputs, compute exact USD costs, and print failure diagnostics."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List


# Live OpenRouter pricing verified 2026-11-26 (USD per 1M tokens)
PRICING_PER_M = {
    "openai/gpt-5.4-mini": (0.75, 4.50),
    "openai/gpt-5.4-nano": (0.20, 1.25),
    "google/gemini-3.1-flash-lite": (0.25, 1.50),
    "qwen/qwen3.5-27b": (0.26, 2.60),
    "deepseek/deepseek-v3.2": (0.26, 0.38),
}


def est_cost(model: str, pt: int, ct: int) -> float:
    pin, pout = PRICING_PER_M.get(model, (0.0, 0.0))
    return (pt / 1e6) * pin + (ct / 1e6) * pout


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python analyze_step3a_results.py <results_dir>")
        sys.exit(1)
    res_dir = Path(sys.argv[1])
    summary = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
    base_model = summary["meta"]["base_model"]
    judge_model = summary["meta"]["judge_model"]

    print(f"Base Model: {base_model} | Judge: {judge_model} | Mode: {summary['meta']['session_mode']} | N={summary['meta']['n_scenarios']}")
    print()
    hdr = f"{'Arm':<20} | {'T1_SR':>5} {'T1_PR':>5} {'T1_IPA':>6} | {'T2_SR':>5} {'T2_PR':>5} {'T2_IPA':>6} | {'All_IPA':>7} {'Overall':>7} | {'Calls':>5} | {'BaseUSD':>7}"
    print(hdr)
    print("-" * len(hdr))

    total_base_usd = 0.0
    total_judge_usd = 0.0
    arm_records: Dict[str, List[Dict[str, Any]]] = {}
    for arm, st in summary["arms"].items():
        usd = est_cost(base_model, st["prompt_tokens"], st["completion_tokens"])
        total_base_usd += usd
        arm_file = res_dir / f"{arm}_results.json"
        if arm_file.exists():
            recs = json.loads(arm_file.read_text(encoding="utf-8"))
            arm_records[arm] = recs
            jpt = sum(r.get("judge_usage", {}).get("prompt_tokens", 0) for r in recs)
            jct = sum(r.get("judge_usage", {}).get("completion_tokens", 0) for r in recs)
            total_judge_usd += est_cost(judge_model, jpt, jct)
        print(
            f"{arm:<20} | {st['T1_SR']:>5.1f} {st['T1_PR']:>5.1f} {st['T1_IPA']:>6.1f} | "
            f"{st['T2_SR']:>5.1f} {st['T2_PR']:>5.1f} {st['T2_IPA']:>6.1f} | "
            f"{st['All_IPA']:>7.1f} {st['Overall']:>7.1f} | {st['total_calls']:>5d} | ${usd:>6.3f}"
        )

    print("-" * len(hdr))
    print(f"Estimated Total Cost: Base=${total_base_usd:.3f} + Judge=${total_judge_usd:.3f} = ${total_base_usd + total_judge_usd:.3f}")

    # Inspect failures of llmatms_full and head-to-head vs cup_mem
    if "llmatms_full" in arm_records:
        print("\n=== LLM-ATMS Full Failures Breakdown ===")
        for r in arm_records["llmatms_full"]:
            j = r["judge"]
            fails = [d for d in ("dim1_eval", "dim2_eval", "dim3_eval") if not j[d]["pass"]]
            if fails:
                print(f"- uid={r['uid'][:8]} ({r['type']}) failed={fails}")
                for d in fails:
                    print(f"    {d}: {j[d]['reasoning'][:260]}")

    if "llmatms_full" in arm_records and "cup_mem" in arm_records:
        print("\n=== Head-to-Head Differences: llmatms_full vs cup_mem ===")
        by_uid_atms = {r["uid"]: r for r in arm_records["llmatms_full"]}
        by_uid_cup = {r["uid"]: r for r in arm_records["cup_mem"]}
        for uid, ra in by_uid_atms.items():
            rc = by_uid_cup.get(uid)
            if not rc:
                continue
            diffs = []
            for d, lbl in (("dim1_eval", "SR"), ("dim2_eval", "PR"), ("dim3_eval", "IPA")):
                pa = bool(ra["judge"][d]["pass"])
                pc = bool(rc["judge"][d]["pass"])
                if pa != pc:
                    diffs.append(f"{lbl}: ATMS={'PASS' if pa else 'FAIL'} vs CUP={'PASS' if pc else 'FAIL'}")
            if diffs:
                print(f"- uid={uid[:8]} ({ra['type']}): " + " | ".join(diffs))


if __name__ == "__main__":
    main()
