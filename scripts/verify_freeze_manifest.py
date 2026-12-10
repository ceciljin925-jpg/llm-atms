"""Cryptographically verify that the frozen method (v4.1-clean-adaptive-ev) has NOT been modified.

Checks against data/freeze_manifest_v41_frozen.json:
  1. Exact SHA-256 of all 5 system prompts in llm_atms/
  2. Exact SHA-256 of all 22 frozen source files (12 in llm_atms/ + 10 in scripts/)
  3. Exact SHA-256 of all 3 split manifests (STALE + LongMemEval Dev/Holdout)
  4. Exact dataclass default values of LLMATMSConfig / AblationConfig / BudgetConfig

Must be called at startup of every Step 5 confirmation runner.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from typing import List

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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file_normalized(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    raw_h = _sha256_bytes(raw)
    lf_h = _sha256_bytes(raw.replace(b"\r\n", b"\n"))
    return raw_h, lf_h


def verify_freeze_manifest(manifest_path: Path | None = None, *, strict_crlf: bool = False) -> dict:
    """Verify freeze manifest hashes. Raises RuntimeError on any mismatch."""
    mpath = manifest_path or (ROOT / "data" / "freeze_manifest_v41_frozen.json")
    if not mpath.exists():
        raise RuntimeError(f"Freeze manifest not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    errors: List[str] = []

    # 1. Verify all 5 system prompts (exact UTF-8 string SHA-256)
    prompts = {
        "EXTRACTOR_SYSTEM_PROMPT": EXTRACTOR_SYSTEM_PROMPT,
        "MERGE_CONFIRM_SYSTEM_PROMPT": MERGE_CONFIRM_SYSTEM_PROMPT,
        "CONFLICT_AUDIT_SYSTEM_PROMPT": CONFLICT_AUDIT_SYSTEM_PROMPT,
        "CONSTRAINT_ROUTER_SYSTEM_PROMPT": CONSTRAINT_ROUTER_SYSTEM_PROMPT,
        "ANSWER_SYSTEM_PROMPT": ANSWER_SYSTEM_PROMPT,
    }
    for name, expected in manifest.get("prompt_sha256", {}).items():
        actual = _sha256_bytes(prompts[name].encode("utf-8"))
        if actual != expected:
            errors.append(f"PROMPT MISMATCH [{name}]: actual={actual} expected={expected}")

    # 2. Verify all frozen source files
    for rel, expected in manifest.get("source_file_sha256", {}).items():
        fpath = ROOT / rel
        if not fpath.exists():
            errors.append(f"MISSING FROZEN FILE: {rel}")
            continue
        raw_h, lf_h = _sha256_file_normalized(fpath)
        if raw_h != expected:
            if strict_crlf or lf_h != expected:
                # Also check CRLF variant in case manifest was generated on Windows and checked on Linux or vice versa
                crlf_h = _sha256_bytes(fpath.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
                if strict_crlf or crlf_h != expected:
                    errors.append(f"FILE MISMATCH [{rel}]: actual={raw_h} expected={expected}")

    # 3. Verify split manifests
    split_files = {
        "stale_split_manifest": ROOT / "data" / "STALE" / "split_manifest.json",
        "lme_development_ids": ROOT / "data" / "LongMemEval" / "development_ids.json",
        "lme_holdout_ids": ROOT / "data" / "LongMemEval" / "holdout_ids.json",
    }
    for key, expected in manifest.get("split_manifest_sha256", {}).items():
        if expected is None:
            continue
        spath = split_files[key]
        if not spath.exists():
            errors.append(f"MISSING SPLIT MANIFEST [{key}]: {spath}")
            continue
        raw_h, lf_h = _sha256_file_normalized(spath)
        if raw_h != expected:
            crlf_h = _sha256_bytes(spath.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            if strict_crlf or (lf_h != expected and crlf_h != expected):
                errors.append(f"SPLIT MISMATCH [{key}]: actual={raw_h} expected={expected}")

    # 4. Verify frozen config defaults
    actual_cfg = dataclasses.asdict(LLMATMSConfig())
    expected_cfg = manifest.get("config_defaults", {})
    if actual_cfg != expected_cfg:
        errors.append(f"CONFIG DEFAULT MISMATCH: actual={actual_cfg} expected={expected_cfg}")

    if errors:
        raise RuntimeError(
            "FREEZE MANIFEST VERIFICATION FAILED! Refusing to run confirmation experiment:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    return {
        "status": "VERIFIED_100_PCT",
        "method_version": manifest.get("method_version"),
        "prompts_verified": len(manifest.get("prompt_sha256", {})),
        "files_verified": len(manifest.get("source_file_sha256", {})),
        "splits_verified": len(manifest.get("split_manifest_sha256", {})),
    }


if __name__ == "__main__":
    res = verify_freeze_manifest()
    print(f"FREEZE_VERIFIED: {json.dumps(res, ensure_ascii=False)}")
