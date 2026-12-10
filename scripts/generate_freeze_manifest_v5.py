"""Generate and verify the immutable cryptographic Freeze Manifest for LLM-ATMS v5
before unlocking the brand-new STALE Locked Test-B blind set (from the 280 sealed scenarios).

Also verifies that frozen v4.1 (`freeze_manifest_v41_frozen.json`) remains 100% untouched.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms_v5 import (
    READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT,
    V5_CONFLICT_AUDIT_SYSTEM_PROMPT,
    V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT,
    LLMATMSV5Config,
)
from scripts.verify_freeze_manifest import verify_freeze_manifest


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file_norm(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    return _sha256_bytes(raw), _sha256_bytes(raw.replace(b"\r\n", b"\n"))


def generate_v5_freeze_manifest() -> Path:
    v41 = verify_freeze_manifest()
    src_hashes = {}
    for p in sorted((ROOT / "llm_atms_v5").glob("*.py")):
        src_hashes[f"llm_atms_v5/{p.name}"] = _sha256_bytes(p.read_bytes().replace(b"\r\n", b"\n"))

    prompts = {
        "V5_CONFLICT_AUDIT_SYSTEM_PROMPT": V5_CONFLICT_AUDIT_SYSTEM_PROMPT,
        "V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT": V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT,
        "READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT": READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT,
    }
    prompt_hashes = {k: _sha256_bytes(v.encode("utf-8")) for k, v in prompts.items()}

    cfg = LLMATMSV5Config()
    manifest = {
        "schema_version": "1.0",
        "method_version": "v5-tristate-conflict-verify",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_FOR_B1_BLIND_TEST",
        "v41_freeze_verified": v41,
        "config_defaults": dataclasses.asdict(cfg),
        "prompt_sha256": prompt_hashes,
        "source_file_sha256_lf": src_hashes,
    }
    out_path = ROOT / "data" / "freeze_manifest_v5_frozen.json"
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def verify_v5_freeze_manifest(manifest_path: Path | None = None) -> dict:
    v41 = verify_freeze_manifest()
    mpath = manifest_path or (ROOT / "data" / "freeze_manifest_v5_frozen.json")
    if not mpath.exists():
        raise RuntimeError(f"v5 freeze manifest not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    errors: List[str] = []

    prompts = {
        "V5_CONFLICT_AUDIT_SYSTEM_PROMPT": V5_CONFLICT_AUDIT_SYSTEM_PROMPT,
        "V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT": V51_CONSTRAINT_ROUTER_SYSTEM_PROMPT,
        "READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT": READTIME_CONFLICT_VERIFIER_SYSTEM_PROMPT,
    }
    for name, expected in manifest.get("prompt_sha256", {}).items():
        actual = _sha256_bytes(prompts[name].encode("utf-8"))
        if actual != expected:
            errors.append(f"V5 PROMPT MISMATCH [{name}]")

    for rel, expected in manifest.get("source_file_sha256_lf", {}).items():
        fpath = ROOT / rel
        if not fpath.exists():
            errors.append(f"MISSING V5 FILE: {rel}")
            continue
        _, lf_h = _sha256_file_norm(fpath)
        if lf_h != expected:
            errors.append(f"V5 FILE MISMATCH [{rel}]: actual={lf_h} expected={expected}")

    actual_cfg = dataclasses.asdict(LLMATMSV5Config())
    if actual_cfg != manifest.get("config_defaults", {}):
        errors.append("V5 CONFIG DEFAULT MISMATCH")

    if errors:
        raise RuntimeError("V5 FREEZE VERIFICATION FAILED:\n" + "\n".join(f"  - {e}" for e in errors))

    return {
        "status": "VERIFIED_100_PCT",
        "method_version": manifest.get("method_version"),
        "v5_files_verified": len(manifest.get("source_file_sha256_lf", {})),
        "v5_prompts_verified": len(manifest.get("prompt_sha256", {})),
        "v41_status": v41["status"],
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        res = verify_v5_freeze_manifest()
        print(f"V5_FREEZE_VERIFIED: {json.dumps(res, ensure_ascii=False)}")
    else:
        p = generate_v5_freeze_manifest()
        res = verify_v5_freeze_manifest(p)
        print(f"Wrote {p}")
        print(f"V5_FREEZE_VERIFIED: {json.dumps(res, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
