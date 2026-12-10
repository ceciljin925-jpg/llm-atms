"""Prepare pre-registered stratified Step 5 Plan S1 confirmation manifests (seed=20261130).

Strict Academic Integrity & Isolation:
  1. Verifies data/freeze_manifest_v41_frozen.json 100% BEFORE unlocking any holdout IDs.
  2. STALE Locked Test S1 N=60:
       - Reads data/STALE/split_manifest.json (Dev=60, Locked Test=340) & T1_T2_400_FULL.json.
       - Verifies raw SHA-256 and 0 overlap between dev_uids and locked_test_uids.
       - Stratifies 30 T1 + 30 T2 = 60 scenarios (180 questions) with fixed seed=20261130.
       - Designates nested paired subset cup_mem_20 = 10 T1 + 10 T2 (first 20 interleaved).
       - Keeps remaining 280 Locked Test scenarios strictly sealed (`still_reserved_uids`).
       - Writes IDs/metadata only to data/STALE/locked_test_s1_60_manifest.json.
  3. LongMemEval-S Holdout S1 N=140:
       - Reads data/LongMemEval/development_ids.json (71), holdout_ids.json (429),
         raw longmemeval_s_cleaned.json (verifies SHA-256), and official source cluster
         mapping from 2026-11-14 data_audit.json.
       - Stratifies 20 per stratum x 7 strata = 140 questions (ordered round-robin across strata)
         with fixed seed=20261130; keeps remaining 289 holdout questions strictly sealed.
       - Writes data/LongMemEval/holdout_s1_140_manifest.json and
         data/LongMemEval/holdout_s1_140.json (ONLY those 140 items).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_freeze_manifest import verify_freeze_manifest

SEED = 20261130

STALE_FULL_PATH = ROOT / "data" / "STALE" / "T1_T2_400_FULL.json"
STALE_SPLIT_PATH = ROOT / "data" / "STALE" / "split_manifest.json"
STALE_OUT_MANIFEST = ROOT / "data" / "STALE" / "locked_test_s1_60_manifest.json"

LME_RAW_PATH = Path(
    str(ROOT / "data" / "LongMemEval" / "longmemeval_s_cleaned.json")
)
LME_AUDIT_PATH = Path(
    str(ROOT / "data" / "LongMemEval" / "data_audit.json")
)
LME_DEV_IDS_PATH = ROOT / "data" / "LongMemEval" / "development_ids.json"
LME_HOLDOUT_IDS_PATH = ROOT / "data" / "LongMemEval" / "holdout_ids.json"
LME_OUT_MANIFEST = ROOT / "data" / "LongMemEval" / "holdout_s1_140_manifest.json"
LME_OUT_DATA = ROOT / "data" / "LongMemEval" / "holdout_s1_140.json"

STRATA_ORDER = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
    "abstention",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids: List[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def stratum_of(item: Dict[str, Any]) -> str:
    if str(item.get("question_id", "")).endswith("_abs"):
        return "abstention"
    return str(item.get("question_type", "unknown"))


def prepare_stale_s1_manifest(freeze_info: Dict[str, Any]) -> None:
    split = json.loads(STALE_SPLIT_PATH.read_text(encoding="utf-8"))
    actual_sha = sha256_file(STALE_FULL_PATH)
    assert actual_sha == split["dataset_sha256"], (
        f"STALE dataset SHA-256 mismatch: {actual_sha} != {split['dataset_sha256']}"
    )

    dev_set = set(split["dev_uids"])
    locked_set = set(split["locked_test_uids"])
    assert len(dev_set) == 60
    assert len(locked_set) == 340
    assert len(dev_set & locked_set) == 0, "OVERLAP between STALE dev and locked_test!"

    records = json.loads(STALE_FULL_PATH.read_text(encoding="utf-8"))
    assert len(records) == 400

    by_type: Dict[str, List[str]] = {"T1": [], "T2": []}
    for rec in records:
        uid = str(rec["uid"])
        if uid not in locked_set:
            continue
        ctype = str(rec.get("type", "")).strip().upper()
        assert ctype in by_type, f"Unexpected STALE type: {ctype}"
        by_type[ctype].append(uid)

    assert len(by_type["T1"]) == 170 and len(by_type["T2"]) == 170

    rng = random.Random(SEED)
    picked_t1 = sorted(by_type["T1"])
    rng.shuffle(picked_t1)
    picked_t2 = sorted(by_type["T2"])
    rng.shuffle(picked_t2)

    s1_t1 = picked_t1[:30]
    s1_t2 = picked_t2[:30]
    reserved_t1 = picked_t1[30:]
    reserved_t2 = picked_t2[30:]

    # Interleave T1/T2 so first 20 = nested cup_mem_20 (10 T1 + 10 T2)
    s1_60_uids: List[str] = []
    for i in range(30):
        s1_60_uids.append(s1_t1[i])
        s1_60_uids.append(s1_t2[i])
    cup_mem_20_uids = s1_60_uids[:20]
    still_reserved_uids = sorted(reserved_t1 + reserved_t2)

    assert len(s1_60_uids) == 60 and len(set(s1_60_uids)) == 60
    assert len(cup_mem_20_uids) == 20 and set(cup_mem_20_uids).issubset(set(s1_60_uids))
    assert len(set(s1_60_uids) & dev_set) == 0
    assert len(set(s1_60_uids) & set(still_reserved_uids)) == 0
    assert len(s1_60_uids) + len(still_reserved_uids) == 340

    manifest = {
        "schema_version": "1.0",
        "plan": "Step5_Plan_S1_STALE_LockedTest_N60",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_version": freeze_info["method_version"],
        "sampling_seed": SEED,
        "dataset_file": STALE_FULL_PATH.name,
        "dataset_sha256": actual_sha,
        "split_manifest_sha256": sha256_file(STALE_SPLIT_PATH),
        "counts": {
            "total_locked_pool": 340,
            "s1_selected": 60,
            "s1_t1": 30,
            "s1_t2": 30,
            "s1_questions": 180,
            "cup_mem_nested_paired": 20,
            "cup_mem_t1": 10,
            "cup_mem_t2": 10,
            "still_reserved_sealed": 280,
        },
        "s1_60_ids_sha256": sha256_ids(s1_60_uids),
        "cup_mem_20_ids_sha256": sha256_ids(cup_mem_20_uids),
        "s1_60_uids": s1_60_uids,
        "cup_mem_20_uids": cup_mem_20_uids,
        "s1_t1_uids": s1_t1,
        "s1_t2_uids": s1_t2,
        "still_reserved_uids": still_reserved_uids,
    }
    STALE_OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[STALE] Wrote {STALE_OUT_MANIFEST} | N=60 (30 T1 + 30 T2, nested cup_mem_20=10+10, 280 sealed) "
        f"| sha={manifest['s1_60_ids_sha256'][:16]}"
    )


def prepare_lme_s1_manifest(freeze_info: Dict[str, Any]) -> None:
    dev_manifest = json.loads(LME_DEV_IDS_PATH.read_text(encoding="utf-8"))
    holdout_manifest = json.loads(LME_HOLDOUT_IDS_PATH.read_text(encoding="utf-8"))
    dev_set = set(dev_manifest["question_ids"])
    holdout_set = set(holdout_manifest["question_ids"])
    assert len(dev_set) == 71 and len(holdout_set) == 429
    assert len(dev_set & holdout_set) == 0, "OVERLAP between LongMemEval dev and holdout!"

    actual_sha = sha256_file(LME_RAW_PATH)
    assert actual_sha == holdout_manifest["dataset_sha256"], (
        f"LongMemEval-S SHA-256 mismatch: {actual_sha} != {holdout_manifest['dataset_sha256']}"
    )

    # Load official question_id -> group_id mapping from 2026-11-14 audit
    audit = json.loads(LME_AUDIT_PATH.read_text(encoding="utf-8"))
    qid_to_group: Dict[str, str] = {}
    for g in audit["split_manifest"]["groups"]:
        gid = str(g["group_id"])
        for qid in g["question_ids"]:
            qid_to_group[str(qid)] = gid
    assert len(qid_to_group) == 500, f"Expected 500 qid->group mappings, got {len(qid_to_group)}"

    raw_data = json.loads(LME_RAW_PATH.read_text(encoding="utf-8"))
    assert len(raw_data) == 500
    by_qid = {str(x["question_id"]): x for x in raw_data}

    by_stratum: Dict[str, List[str]] = defaultdict(list)
    for qid in sorted(holdout_set):
        by_stratum[stratum_of(by_qid[qid])].append(qid)

    rng = random.Random(SEED)
    picked_by_stratum: Dict[str, List[str]] = {}
    reserved_by_stratum: Dict[str, List[str]] = {}
    for st in STRATA_ORDER:
        pool = sorted(by_stratum[st])
        assert len(pool) >= 20, f"Stratum {st} has only {len(pool)} < 20 holdout items!"
        rng.shuffle(pool)
        picked_by_stratum[st] = pool[:20]
        reserved_by_stratum[st] = pool[20:]

    # Round-robin ordering across all 7 strata so progress is evenly stratified
    s1_140_ids: List[str] = []
    for idx in range(20):
        for st in STRATA_ORDER:
            s1_140_ids.append(picked_by_stratum[st][idx])

    still_reserved_ids = sorted(qid for vals in reserved_by_stratum.values() for qid in vals)
    assert len(s1_140_ids) == 140 and len(set(s1_140_ids)) == 140
    assert len(set(s1_140_ids) & dev_set) == 0
    assert len(set(s1_140_ids) & set(still_reserved_ids)) == 0
    assert len(s1_140_ids) + len(still_reserved_ids) == 429

    s1_qid_to_group = {qid: qid_to_group[qid] for qid in s1_140_ids}
    s1_clusters = sorted(set(s1_qid_to_group.values()))
    s1_items = [by_qid[qid] for qid in s1_140_ids]

    manifest = {
        "schema_version": "1.0",
        "plan": "Step5_Plan_S1_LongMemEval_Holdout_N140",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_version": freeze_info["method_version"],
        "sampling_seed": SEED,
        "dataset_file": LME_RAW_PATH.name,
        "dataset_sha256": actual_sha,
        "holdout_ids_manifest_sha256": sha256_file(LME_HOLDOUT_IDS_PATH),
        "counts": {
            "total_holdout_pool": 429,
            "s1_selected": 140,
            "per_stratum": 20,
            "n_strata": 7,
            "n_source_clusters": len(s1_clusters),
            "still_reserved_sealed": 289,
        },
        "strata_counts": {st: len(picked_by_stratum[st]) for st in STRATA_ORDER},
        "s1_140_ids_sha256": sha256_ids(s1_140_ids),
        "question_ids": s1_140_ids,
        "qid_to_group_id": s1_qid_to_group,
        "still_reserved_ids": still_reserved_ids,
    }
    LME_OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    LME_OUT_DATA.write_text(json.dumps(s1_items, ensure_ascii=False), encoding="utf-8")
    print(
        f"[LongMemEval-S] Wrote {LME_OUT_MANIFEST} & {LME_OUT_DATA} | N=140 (7x20, "
        f"{len(s1_clusters)} source clusters, 289 sealed) | sha={manifest['s1_140_ids_sha256'][:16]}"
    )


def main() -> None:
    freeze_info = verify_freeze_manifest()
    print(f"FREEZE_VERIFIED: {json.dumps(freeze_info, ensure_ascii=False)}")
    prepare_stale_s1_manifest(freeze_info)
    prepare_lme_s1_manifest(freeze_info)
    print("ALL STEP 5 PLAN S1 MANIFESTS PREPARED & ISOLATION VERIFIED!")


if __name__ == "__main__":
    main()
