"""Prepare strictly isolated LongMemEval-S Dev-71 dataset & stratified Dev-21 pilot manifest.

Security & Academic Integrity Guard:
  - Reads official frozen split manifests (71 Dev / 429 Reserved Holdout) from 2026-11-14 audit.
  - Verifies raw dataset SHA-256 and zero overlap between dev_ids and holdout_ids.
  - Exports ONLY the 71 Dev questions to data/LongMemEval/dev_71.json (429 holdout contents NEVER written).
  - Deterministically selects stratified Dev-21 (3 per stratum x 7 strata) for Step 4A pilot verification.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path


RAW_LME_S = Path(r"C:\Users\liugu\Desktop\Capstone_毕业论文\03_公开数据集与评测代码\02_原始数据\LongMemEval\longmemeval_s_cleaned.json")
AUDIT_DIR = Path(r"C:\Users\liugu\Documents\Codex\2026-11-14\wo-me\outputs\Capstone_GraphMemory_20261114\audit")
OUT_DIR = Path(r"C:\Users\liugu\Desktop\Capstone_毕业论文\04_代码与实验\data\LongMemEval")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stratum_of(item: dict) -> str:
    if str(item.get("question_id", "")).endswith("_abs"):
        return "abstention"
    return str(item.get("question_type", "unknown"))


def main() -> None:
    dev_manifest = json.loads((AUDIT_DIR / "development_ids.json").read_text(encoding="utf-8"))
    holdout_manifest = json.loads((AUDIT_DIR / "holdout_ids.json").read_text(encoding="utf-8"))

    dev_ids = list(dev_manifest["question_ids"])
    holdout_ids = list(holdout_manifest["question_ids"])
    dev_set = set(dev_ids)
    holdout_set = set(holdout_ids)

    assert len(dev_set) == 71, f"Expected 71 dev IDs, got {len(dev_set)}"
    assert len(holdout_set) == 429, f"Expected 429 holdout IDs, got {len(holdout_set)}"
    assert len(dev_set & holdout_set) == 0, "OVERLAP DETECTED between dev and holdout!"

    actual_sha = sha256_file(RAW_LME_S)
    expected_sha = dev_manifest["dataset_sha256"]
    assert actual_sha == expected_sha, f"SHA-256 mismatch: {actual_sha} != {expected_sha}"

    raw_data = json.loads(RAW_LME_S.read_text(encoding="utf-8"))
    assert len(raw_data) == 500, f"Expected 500 total items, got {len(raw_data)}"

    dev_items = [x for x in raw_data if x["question_id"] in dev_set]
    assert len(dev_items) == 71, f"Expected 71 matched dev items, got {len(dev_items)}"
    for x in dev_items:
        assert x["question_id"] not in holdout_set, f"HOLDOUT LEAKAGE: {x['question_id']}"

    # Sort deterministically by question_id
    dev_items.sort(key=lambda x: x["question_id"])

    # Stratified Dev-21 pilot: 3 per stratum across all 7 strata (sorted deterministically, preferring non-quarantine first)
    quarantine = set(dev_manifest.get("exposure_quarantine_ids", []))
    by_stratum = defaultdict(list)
    for x in dev_items:
        by_stratum[stratum_of(x)].append(x["question_id"])

    strata_order = [
        "single-session-user",
        "single-session-assistant",
        "single-session-preference",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
        "abstention",
    ]
    dev21_ids = []
    dev21_counts = {}
    for st in strata_order:
        cands = sorted(by_stratum[st], key=lambda qid: (1 if qid in quarantine else 0, qid))
        picked = cands[:3]
        dev21_ids.extend(picked)
        dev21_counts[st] = len(picked)

    assert len(dev21_ids) == 21, f"Expected 21 pilot IDs, got {len(dev21_ids)}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "dev_71.json").write_text(json.dumps(dev_items, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "development_ids.json").write_text(json.dumps(dev_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "holdout_ids.json").write_text(json.dumps(holdout_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "dev_21_ids.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "purpose": "Step 4A stratified LongMemEval-S Dev-21 pilot (3 per stratum x 7 strata, zero holdout exposure)",
                "source_dev_manifest_sha256": dev_manifest["ids_sha256"],
                "count": len(dev21_ids),
                "strata_counts": dev21_counts,
                "question_ids": dev21_ids,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"OK! Exported {len(dev_items)} isolated Dev items to {OUT_DIR / 'dev_71.json'}")
    print(f"Verified raw SHA-256: {actual_sha}")
    print(f"Dev-21 stratified counts: {dev21_counts}")
    print(f"Dev-21 size: {len(dev21_ids)} | Zero overlap with 429 holdout verified.")


if __name__ == "__main__":
    main()
