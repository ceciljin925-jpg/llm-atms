"""Step 7 B3 Pre-Registered Stratified Expansion Manifest for LongMemEval-S Holdout (+70 -> N=210).

Strict Isolation & Statistical Integrity:
  - Draws strictly from the remaining 289 sealed holdout questions (zero overlap with Dev-71 and S1-140).
  - Deterministic seed = 20261201, preserving source_group_id cluster tracking.
  - Because S1-140 already exhausted single-session-preference (20/20) and left 3 abstention questions,
    the +70 expansion allocates deterministically across available strata:
      multi-session: +20 (-> 40)
      temporal-reasoning: +20 (-> 40)
      knowledge-update: +12 (-> 32)
      single-session-user: +9 (-> 29)
      single-session-assistant: +7 (-> 27)
      abstention: +2 (-> 22)
      single-session-preference: +0 (-> 20)
    Total = +70 (merged N=210; remaining 219 sealed untouched).
  - Records exact 429-holdout population stratum weights for unbiased Macro-Average and
    Population-Weighted Accuracy reporting when merging S1-140 + B3-70.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
RAW_LME = ROOT.parent / "03_公开数据集与评测代码/02_原始数据/LongMemEval/longmemeval_s_cleaned.json"
DEV_IDS_PATH = ROOT / "data/LongMemEval/development_ids.json"
HOLD_IDS_PATH = ROOT / "data/LongMemEval/holdout_ids.json"
S1_MANIFEST_PATH = ROOT / "data/LongMemEval/holdout_s1_140_manifest.json"

OUT_MANIFEST = ROOT / "data/LongMemEval/holdout_b3_plus70_manifest.json"
OUT_DATA = ROOT / "data/LongMemEval/holdout_b3_plus70.json"
OUT_JUDGE_META = ROOT / "data/LongMemEval/holdout_b3_plus70_judge_meta.json"

SEED = 20261201
QUOTAS: Dict[str, int] = {
    "multi-session": 20,
    "temporal-reasoning": 20,
    "knowledge-update": 12,
    "single-session-user": 9,
    "single-session-assistant": 7,
    "abstention": 2,
    "single-session-preference": 0,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stratum_of(item: Dict[str, Any]) -> str:
    qid = str(item["question_id"])
    return "abstention" if qid.endswith("_abs") else str(item["question_type"])


def main() -> None:
    dev_ids = set(json.loads(DEV_IDS_PATH.read_text(encoding="utf-8"))["question_ids"])
    hold_doc = json.loads(HOLD_IDS_PATH.read_text(encoding="utf-8"))
    hold_ids = set(hold_doc["question_ids"])
    s1_doc = json.loads(S1_MANIFEST_PATH.read_text(encoding="utf-8"))
    s1_ids = set(s1_doc["question_ids"])

    assert not (dev_ids & hold_ids), "Dev and Holdout overlap!"
    assert s1_ids.issubset(hold_ids), "S1 IDs must be subset of holdout!"

    ds_sha = sha256_file(RAW_LME)
    assert ds_sha == s1_doc["dataset_sha256"], f"Dataset SHA mismatch: {ds_sha}"

    raw_items = json.loads(RAW_LME.read_text(encoding="utf-8"))
    pop_counts: Counter[str] = Counter()
    remaining_by_stratum: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for item in raw_items:
        qid = str(item["question_id"])
        if qid in hold_ids:
            st = stratum_of(item)
            pop_counts[st] += 1
            if qid not in s1_ids:
                remaining_by_stratum[st].append(item)

    rng = random.Random(SEED)
    selected_items: List[Dict[str, Any]] = []
    chosen_counts: Dict[str, int] = {}

    for st in sorted(QUOTAS.keys()):
        q = QUOTAS[st]
        pool = sorted(remaining_by_stratum[st], key=lambda x: str(x["question_id"]))
        assert len(pool) >= q, f"Not enough remaining items in stratum {st}: {len(pool)} < {q}"
        rng.shuffle(pool)
        picked = pool[:q]
        selected_items.extend(picked)
        chosen_counts[st] = len(picked)

    # Interleave deterministically for balanced streaming progress
    rng.shuffle(selected_items)
    selected_qids = [str(x["question_id"]) for x in selected_items]

    # Strict isolation checks
    sel_set = set(selected_qids)
    assert len(sel_set) == 70
    assert not (sel_set & dev_ids), "Overlap with Dev-71!"
    assert not (sel_set & s1_ids), "Overlap with S1-140!"
    assert sel_set.issubset(hold_ids), "Selected outside holdout_ids!"

    # Source clusters (strip _abs suffix following official LongMemEval grouping)
    clusters = {qid[:-4] if qid.endswith("_abs") else qid for qid in selected_qids}
    merged_qids = list(s1_doc["question_ids"]) + selected_qids
    merged_clusters = {qid[:-4] if qid.endswith("_abs") else qid for qid in merged_qids}
    merged_strata = {st: s1_doc["strata_counts"].get(st, 0) + chosen_counts.get(st, 0) for st in sorted(pop_counts.keys())}

    ids_sha = hashlib.sha256("\n".join(selected_qids).encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": "1.0",
        "plan": "Step7_B3_LongMemEval_Holdout_Plus70_To_N210",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_version": "v4.1-clean-adaptive-ev",
        "sampling_seed": SEED,
        "dataset_file": "longmemeval_s_cleaned.json",
        "dataset_sha256": ds_sha,
        "holdout_ids_manifest_sha256": hold_doc["ids_sha256"],
        "s1_140_ids_sha256": s1_doc["s1_140_ids_sha256"],
        "counts": {
            "total_holdout_pool": len(hold_ids),
            "s1_already_used": len(s1_ids),
            "b3_selected": len(selected_qids),
            "merged_n210_total": len(merged_qids),
            "n_source_clusters": len(clusters),
            "merged_n210_source_clusters": len(merged_clusters),
            "still_reserved_sealed": len(hold_ids) - len(merged_qids),
        },
        "b3_strata_counts": chosen_counts,
        "merged_n210_strata_counts": merged_strata,
        "holdout_429_population_strata_counts": dict(sorted(pop_counts.items())),
        "holdout_429_population_weights": {
            st: round(pop_counts[st] / len(hold_ids), 6) for st in sorted(pop_counts.keys())
        },
        "s1_140_ids_sha256_compat": ids_sha,
        "b3_70_ids_sha256": ids_sha,
        "question_ids": selected_qids,
    }

    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_DATA.write_text(json.dumps(selected_items, ensure_ascii=False), encoding="utf-8")
    judge_meta = [
        {
            "question_id": x["question_id"],
            "question_type": x["question_type"],
            "question": x["question"],
            "question_date": x.get("question_date", ""),
            "answer": x["answer"],
        }
        for x in selected_items
    ]
    OUT_JUDGE_META.write_text(json.dumps(judge_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"B3_MANIFEST_READY: b3={len(selected_qids)}, merged={len(merged_qids)}, "
        f"sealed_remaining={len(hold_ids) - len(merged_qids)}, sha={ids_sha[:16]}"
    )
    print("b3_strata:", chosen_counts)
    print("merged_n210_strata:", merged_strata)


if __name__ == "__main__":
    main()
