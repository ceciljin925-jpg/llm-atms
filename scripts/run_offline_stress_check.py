"""Run offline deterministic RQ2 stress benchmark (0 API cost) comparing Full LLM-ATMS vs Ablations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import AblationConfig
from llm_atms.stress_suite import evaluate_noise_and_rollback_stress


def main() -> None:
    configs = [
        ("Full_LLM_ATMS", AblationConfig(disable_and_or_clauses=False, disable_tentative_rollback=False)),
        ("No_AND_OR_Cascade", AblationConfig(disable_and_or_clauses=True, disable_tentative_rollback=False)),
        ("No_Tentative_Rollback", AblationConfig(disable_and_or_clauses=False, disable_tentative_rollback=True)),
        ("PACMI_Style_Both_Disabled", AblationConfig(disable_and_or_clauses=True, disable_tentative_rollback=True)),
    ]
    noise_levels = [0.0, 0.1, 0.2, 0.3]

    results = []
    print(f"{'Variant':<27} | {'Noise':>5} | {'OR_OverInv':>10} | {'RollbackRec':>11} | {'FalseRes':>8} | {'NoiseAcc':>8}")
    print("-" * 82)
    for name, cfg in configs:
        for nr in noise_levels:
            res = evaluate_noise_and_rollback_stress(ablation=cfg, noise_rate=nr, num_trials=100)
            res["variant"] = name
            results.append(res)
            print(
                f"{name:<27} | {nr:>4.0%} | "
                f"{res['or_over_invalidation_rate']:>9.1%} | "
                f"{res['tentative_rollback_recovery_rate']:>10.1%} | "
                f"{res['false_resurrection_count']:>8d} | "
                f"{res['noise_preservation_accuracy']:>7.1%}"
            )

    out_path = ROOT / "data" / "offline_stress_baseline_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved deterministic stress verification JSON to: {out_path}")


if __name__ == "__main__":
    main()
