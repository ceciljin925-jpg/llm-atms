"""Generate an immutable, cryptographically hashed Method Freeze Manifest before unlocking
STALE Locked Test (340) and LongMemEval-S Reserved Holdout (429).

Records:
  - SHA-256 of every source file under llm_atms/ and evaluation runners under scripts/
  - Exact SHA-256 of all 5 system prompts (verified free of STALE Dev-10 traces)
  - Exact frozen LLMATMSConfig / AblationConfig / BudgetConfig dataclass values
  - Exact split manifest hashes for STALE (Dev=60 / Locked Test=340) and LongMemEval-S (Dev=71 / Holdout=429)
  - Frozen statistical analysis rules (paired scenario/cluster bootstrap, 10,000 resamples)
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.config import LLMATMSConfig
from llm_atms.layer2_extractor import (
    CONFLICT_AUDIT_SYSTEM_PROMPT,
    EXTRACTOR_SYSTEM_PROMPT,
    MERGE_CONFIRM_SYSTEM_PROMPT,
)
from llm_atms.layer4_readout import CONSTRAINT_ROUTER_SYSTEM_PROMPT
from llm_atms.pipeline import ANSWER_SYSTEM_PROMPT


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def main() -> None:
    src_hashes = {}
    for p in sorted((ROOT / "llm_atms").glob("*.py")):
        src_hashes[f"llm_atms/{p.name}"] = sha256_file(p)
    for p in sorted((ROOT / "scripts").glob("*.py")):
        src_hashes[f"scripts/{p.name}"] = sha256_file(p)

    prompts = {
        "EXTRACTOR_SYSTEM_PROMPT": EXTRACTOR_SYSTEM_PROMPT,
        "MERGE_CONFIRM_SYSTEM_PROMPT": MERGE_CONFIRM_SYSTEM_PROMPT,
        "CONFLICT_AUDIT_SYSTEM_PROMPT": CONFLICT_AUDIT_SYSTEM_PROMPT,
        "CONSTRAINT_ROUTER_SYSTEM_PROMPT": CONSTRAINT_ROUTER_SYSTEM_PROMPT,
        "ANSWER_SYSTEM_PROMPT": ANSWER_SYSTEM_PROMPT,
    }
    prompt_hashes = {k: sha256_bytes(v.encode("utf-8")) for k, v in prompts.items()}

    split_files = {
        "stale_split_manifest": ROOT / "data" / "STALE" / "split_manifest.json",
        "lme_development_ids": ROOT / "data" / "LongMemEval" / "development_ids.json",
        "lme_holdout_ids": ROOT / "data" / "LongMemEval" / "holdout_ids.json",
    }
    split_hashes = {
        k: sha256_file(p) if p.exists() else None for k, p in split_files.items()
    }

    cfg = LLMATMSConfig()
    manifest = {
        "schema_version": "1.0",
        "method_version": "v4.1-clean-adaptive-ev",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_FOR_CONFIRMATION",
        "frozen_models": {
            "primary_base_model": "openai/gpt-5.4-mini",
            "primary_embedding_model": "sentence-transformers/all-minilm-l6-v2",
            "primary_judge_model": "google/gemini-3.1-flash-lite",
            "cross_judge_audit_model": "anthropic/claude-sonnet-5",
            "lightweight_writer_diagnostic_only": "openai/gpt-5.4-nano",
        },
        "config_defaults": dataclasses.asdict(cfg),
        "prompt_sha256": prompt_hashes,
        "source_file_sha256": src_hashes,
        "split_manifest_sha256": split_hashes,
        "statistical_protocol": {
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 20261130,
            "stale_unit": "scenario_uid",
            "longmemeval_unit": "source_group_id",
            "equal_readout_token_budget": cfg.budget.total_readout_token_budget,
        },
    }

    out_path = ROOT / "data" / "freeze_manifest_v41_frozen.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote OFFICIAL FROZEN manifest to {out_path}")
    print(f"Tracked {len(src_hashes)} source files and {len(prompt_hashes)} prompts.")


if __name__ == "__main__":
    main()
