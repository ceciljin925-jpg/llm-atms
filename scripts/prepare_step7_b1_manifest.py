"""Pre-register a brand-new STALE Locked Test-B blind subset (N=60: 30 T1 + 30 T2 = 180 questions)
strictly from the 280 never-touched sealed STALE scenarios (zero overlap with Dev-60 and S1-60).

Produces:
  - data/STALE/locked_test_b1_v5_60_manifest.json
  - data/STALE/locked_test_b1_v5_60.json (~44 MB lightweight subset for 7.6 GiB RAM server)
  - data/STALE/locked_test_b1_v5_60_judge_meta.json (~77 KB lightweight cross-judge metadata)
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_freeze_manifest import verify_freeze_manifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_ids(uids: List[str]) -> str:
    return hashlib.sha256(json.dumps(uids, ensure_ascii=False).encode("utf-8")).hexdigest()


def main() -> None:
    verify_freeze_manifest()
    seed = 20261209
    n_per_type = 30

    full_path = ROOT / "data/STALE/T1_T2_400_FULL.json"
    split_path = ROOT / "data/STALE/split_manifest.json"
    s1_path = ROOT / "data/STALE/locked_test_s1_60_manifest.json"

    split = json.loads(split_path.read_text(encoding="utf-8"))
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(full_path)
    if actual_sha != split["dataset_sha256"] or actual_sha != s1["dataset_sha256"]:
        raise RuntimeError(f"Dataset SHA-256 mismatch: {actual_sha}")

    dev_set = set(split["dev_uids"])
    s1_set = set(s1["s1_60_uids"])
    reserved_list = list(s1["still_reserved_uids"])
    reserved_set = set(reserved_list)
    if len(reserved_list) != 280 or (reserved_set & dev_set) or (reserved_set & s1_set):
        raise RuntimeError("Reserved pool integrity check failed!")

    all_records = json.loads(full_path.read_text(encoding="utf-8"))
    by_uid: Dict[str, Dict[str, Any]] = {str(r["uid"]): r for r in all_records}

    t1_pool = sorted([u for u in reserved_list if str(by_uid[u].get("type", "")).upper() == "T1"])
    t2_pool = sorted([u for u in reserved_list if str(by_uid[u].get("type", "")).upper() == "T2"])
    if len(t1_pool) != 140 or len(t2_pool) != 140:
        raise RuntimeError(f"Expected 140 T1 + 140 T2 in reserved pool, got {len(t1_pool)} T1 + {len(t2_pool)} T2")

    rng = random.Random(seed)
    rng.shuffle(t1_pool)
    rng.shuffle(t2_pool)

    sel_t1 = t1_pool[:n_per_type]
    sel_t2 = t2_pool[:n_per_type]
    # Interleave T1/T2 so every prefix is balanced
    sel_60: List[str] = []
    for a, b in zip(sel_t1, sel_t2):
        sel_60.append(a)
        sel_60.append(b)
    remaining_220 = sorted(t1_pool[n_per_type:] + t2_pool[n_per_type:])

    assert len(sel_60) == 60
    assert len(remaining_220) == 220
    assert not (set(sel_60) & dev_set)
    assert not (set(sel_60) & s1_set)
    assert not (set(sel_60) & set(remaining_220))

    manifest = {
        "schema_version": "1.0",
        "plan": "Step7_B1_V5_Blind_STALE_LockedTest_N60",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sampling_seed": seed,
        "dataset_file": "T1_T2_400_FULL.json",
        "dataset_sha256": actual_sha,
        "split_manifest_sha256": _sha256_file(split_path),
        "s1_manifest_sha256": _sha256_file(s1_path),
        "counts": {
            "source_sealed_pool": 280,
            "b1_selected": 60,
            "b1_t1": 30,
            "b1_t2": 30,
            "b1_questions": 180,
            "still_reserved_sealed": 220,
        },
        "b1_60_ids_sha256": _sha256_ids(sel_60),
        "b1_60_uids": sel_60,
        "b1_t1_uids": sel_t1,
        "b1_t2_uids": sel_t2,
        "still_reserved_uids": remaining_220,
    }
    m_out = ROOT / "data/STALE/locked_test_b1_v5_60_manifest.json"
    m_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    subset_items = [by_uid[u] for u in sel_60]
    s_out = ROOT / "data/STALE/locked_test_b1_v5_60.json"
    s_out.write_text(json.dumps(subset_items, ensure_ascii=False), encoding="utf-8")

    judge_meta = [
        {
            "uid": it["uid"],
            "type": it.get("type", ""),
            "M_old": it.get("M_old", ""),
            "M_new": it.get("M_new", ""),
            "explanation": it.get("explanation", ""),
            "probing_queries": it.get("probing_queries", {}),
        }
        for it in subset_items
    ]
    jm_out = ROOT / "data/STALE/locked_test_b1_v5_60_judge_meta.json"
    jm_out.write_text(json.dumps(judge_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Wrote B1 blind manifest ({m_out.name}, sha={manifest['b1_60_ids_sha256'][:16]}), "
        f"subset ({s_out.stat().st_size/1e6:.1f} MB), judge_meta ({jm_out.stat().st_size/1e3:.1f} KB). "
        f"Remaining 100% sealed STALE scenarios: {len(remaining_220)}."
    )


if __name__ == "__main__":
    main()
