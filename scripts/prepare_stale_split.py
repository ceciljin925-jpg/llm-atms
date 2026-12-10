"""Prepare deterministic stratified Dev / Locked-Test split for STALE (T1_T2_400_FULL.json).

Strict academic isolation rules:
  1. Computes exact SHA256 of T1_T2_400_FULL.json.
  2. Stratifies by conflict type (Type I / Type II) using fixed seed=20261126:
       - Dev set:         60 scenarios (30 T1 + 30 T2) -> written to dev_60.json for safe inspection & tuning
       - Locked Test set: 340 scenarios (170 T1 + 170 T2) -> ONLY UIDs recorded in split_manifest.json;
                          NEVER inspected or printed during development!
  3. Extracts 4 concrete Dev scenarios into dev_preview_samples.md for manual walkthrough.
  4. Computes exact session/character/token statistics on Dev to inform Step 3 API budget cap.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


DATA_DIR = Path(r"C:\Users\liugu\Desktop\Capstone_毕业论文\04_代码与实验\data\STALE")
FULL_PATH = DATA_DIR / "T1_T2_400_FULL.json"
MANIFEST_PATH = DATA_DIR / "split_manifest.json"
DEV_JSON_PATH = DATA_DIR / "dev_60.json"
PREVIEW_MD_PATH = DATA_DIR / "dev_preview_samples.md"

SEED = 20261126
DEV_PER_TYPE = 30  # 30 T1 + 30 T2 = 60 dev scenarios (180 probing questions)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_conflict_type(item: Dict[str, Any]) -> str:
    for key in ("conflict_type", "type", "task_type", "category", "ic_type"):
        val = item.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    uid = str(item.get("uid", ""))
    if "T1" in uid.upper() or "TYPE1" in uid.upper() or "TYPE_1" in uid.upper():
        return "T1"
    if "T2" in uid.upper() or "TYPE2" in uid.upper() or "TYPE_2" in uid.upper():
        return "T2"
    return "UNKNOWN"


def count_chars_in_sessions(sessions: List[List[Dict[str, Any]]]) -> int:
    total = 0
    for sess in sessions:
        for msg in sess:
            total += len(str(msg.get("content", "")))
    return total


def main() -> None:
    if not FULL_PATH.exists():
        raise FileNotFoundError(f"Missing STALE full dataset: {FULL_PATH}")

    file_hash = sha256_file(FULL_PATH)
    with FULL_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        records = raw
        container_type = "list"
        top_keys = []
    elif isinstance(raw, dict):
        container_type = "dict"
        top_keys = list(raw.keys())
        if isinstance(raw.get("data"), list):
            records = raw["data"]
        else:
            # Handle dict keyed by T1/T2 if structured that way
            records = []
            for k, v in raw.items():
                if isinstance(v, list):
                    for rec in v:
                        if isinstance(rec, dict):
                            rec_copy = dict(rec)
                            rec_copy.setdefault("_source_group", k)
                            records.append(rec_copy)
    else:
        raise ValueError(f"Unexpected JSON root type: {type(raw)}")

    sample_keys = sorted(records[0].keys()) if records else []

    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        ctype = infer_conflict_type(rec)
        if ctype == "UNKNOWN" and "_source_group" in rec:
            ctype = str(rec["_source_group"])
        by_type.setdefault(ctype, []).append(rec)

    rng = random.Random(SEED)
    dev_records: List[Dict[str, Any]] = []
    locked_uids: List[str] = []
    dev_uids: List[str] = []
    split_breakdown: Dict[str, Dict[str, int]] = {}

    for ctype in sorted(by_type.keys()):
        group = list(by_type[ctype])
        # Sort deterministically by uid before shuffling
        group.sort(key=lambda r: str(r.get("uid", "")))
        rng.shuffle(group)
        n_dev = min(DEV_PER_TYPE, max(1, int(len(group) * 0.15)))
        if len(by_type) == 2 and len(group) >= DEV_PER_TYPE:
            n_dev = DEV_PER_TYPE
        dev_slice = group[:n_dev]
        locked_slice = group[n_dev:]
        dev_records.extend(dev_slice)
        dev_uids.extend(str(r.get("uid", "")) for r in dev_slice)
        locked_uids.extend(str(r.get("uid", "")) for r in locked_slice)
        split_breakdown[ctype] = {
            "total": len(group),
            "dev": len(dev_slice),
            "locked_test": len(locked_slice),
        }

    # Verify strict zero overlap
    assert len(set(dev_uids) & set(locked_uids)) == 0, "FATAL: Dev and Locked Test UIDs overlap!"
    assert len(dev_uids) + len(locked_uids) == len(records), "FATAL: Split count mismatch!"

    # Compute Dev-only stats (never inspect Locked Test content!)
    dev_session_counts = [len(r.get("haystack_session", [])) for r in dev_records]
    dev_rel_counts = [len(r.get("relevant_session_index", [])) for r in dev_records]
    dev_full_chars = [count_chars_in_sessions(r.get("haystack_session", [])) for r in dev_records]
    dev_rel_chars = [
        count_chars_in_sessions(
            [r["haystack_session"][i] for i in r.get("relevant_session_index", []) if 0 <= i < len(r.get("haystack_session", []))]
        )
        for r in dev_records
    ]

    dev_stats = {
        "dev_scenario_count": len(dev_records),
        "dev_probing_questions": len(dev_records) * 3,
        "avg_sessions_per_scenario": round(sum(dev_session_counts) / max(1, len(dev_session_counts)), 2),
        "min_sessions": min(dev_session_counts) if dev_session_counts else 0,
        "max_sessions": max(dev_session_counts) if dev_session_counts else 0,
        "avg_relevant_sessions": round(sum(dev_rel_counts) / max(1, len(dev_rel_counts)), 2),
        "avg_full_chars": round(sum(dev_full_chars) / max(1, len(dev_full_chars)), 1),
        "avg_full_tokens_est": int(math.ceil((sum(dev_full_chars) / max(1, len(dev_full_chars))) / 4.0)),
        "avg_relevant_chars": round(sum(dev_rel_chars) / max(1, len(dev_rel_chars)), 1),
        "avg_relevant_tokens_est": int(math.ceil((sum(dev_rel_chars) / max(1, len(dev_rel_chars))) / 4.0)),
    }

    manifest = {
        "dataset_file": str(FULL_PATH.name),
        "dataset_sha256": file_hash,
        "container_type": container_type,
        "top_level_keys": top_keys,
        "record_keys": sample_keys,
        "total_records": len(records),
        "split_seed": SEED,
        "split_policy": "Stratified dev / locked_test isolation. Locked test UIDs must NEVER be inspected or tuned on prior to final frozen confirmation run.",
        "split_breakdown": split_breakdown,
        "dev_stats": dev_stats,
        "dev_uids": dev_uids,
        "locked_test_uids": locked_uids,
    }

    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    with DEV_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(dev_records, f, indent=2, ensure_ascii=False)

    # Pick 4 concrete Dev samples (2 from first type, 2 from second type if available) for walkthrough
    preview_picks: List[Dict[str, Any]] = []
    seen_types: Counter[str] = Counter()
    for rec in dev_records:
        ct = infer_conflict_type(rec)
        if ct == "UNKNOWN" and "_source_group" in rec:
            ct = str(rec["_source_group"])
        if seen_types[ct] < 2:
            preview_picks.append(rec)
            seen_types[ct] += 1
        if len(preview_picks) >= 4:
            break

    md_lines = [
        "# STALE Dev 真实样例拆解（仅抽自 Dev-60，Locked Test 严格封存未打开）",
        "",
        f"- 来源文件：`{FULL_PATH.name}`（SHA256: `{file_hash[:16]}...`）",
        f"- 总规模：{len(records)} 场景 / {len(records) * 3} 题；切分：`Dev = {len(dev_uids)}` / `Locked Test = {len(locked_uids)}`（随机种子 `{SEED}`）",
        f"- Dev 平均每场景会话数：**{dev_stats['avg_sessions_per_scenario']}**（相关证据会话平均 **{dev_stats['avg_relevant_sessions']}** 个）",
        f"- Dev 全上下文平均估算 Token：**~{dev_stats['avg_full_tokens_est']:,} tokens/场景**；仅相关会话平均：**~{dev_stats['avg_relevant_tokens_est']:,} tokens/场景**",
        "",
    ]

    for i, rec in enumerate(preview_picks, start=1):
        ct = infer_conflict_type(rec)
        if ct == "UNKNOWN" and "_source_group" in rec:
            ct = str(rec["_source_group"])
        pq = rec.get("probing_queries", {})
        sessions = rec.get("haystack_session", [])
        rel_indices = rec.get("relevant_session_index", [])
        md_lines.extend(
            [
                f"## 样例 {i}：`{rec.get('uid')}`（类型：{ct}）",
                f"- **总会话数**：{len(sessions)}；**关键证据会话索引**：`{rel_indices}`；**时间跨度**：`{rec.get('time_gap', 'N/A')}`",
                f"- **M_old（旧状态）**：{rec.get('M_old', rec.get('old_info', ''))}",
                f"- **M_new（新状态）**：{rec.get('M_new', '')}",
                f"- **Hidden Logic（隐式冲突机理）**：{rec.get('explanation', '')}",
                f"- **Dim 1（SR 状态消解提问）**：{pq.get('dim1_query', '')}",
                f"- **Dim 2（PR 前提抗干扰提问）**：{pq.get('dim2_query', '')}",
                f"- **Dim 3（IPA 隐式策略适应提问）**：{pq.get('dim3_query', '')}",
                "",
            ]
        )

    PREVIEW_MD_PATH.write_text("\n".join(md_lines), encoding="utf-8")

    print("SUCCESS!")
    print("SHA256:", file_hash)
    print("TOTAL_RECORDS:", len(records))
    print("RECORD_KEYS:", sample_keys)
    print("SPLIT_BREAKDOWN:", json.dumps(split_breakdown, ensure_ascii=False))
    print("DEV_STATS:", json.dumps(dev_stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
