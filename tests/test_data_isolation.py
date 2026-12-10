from __future__ import annotations

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "STALE" / "split_manifest.json"
DEV_PATH_CANDIDATES = [
    ROOT / "data" / "STALE" / "dev_60.json",
    ROOT / "data" / "STALE" / "dev_60_full.json",
]

LME_DIR = ROOT / "data" / "LongMemEval"


class TestDataIsolation(unittest.TestCase):
    def test_stale_manifest_exists_and_zero_leakage_between_dev_and_locked_test(self) -> None:
        self.assertTrue(MANIFEST_PATH.exists(), "split_manifest.json must exist")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        dev_uids = manifest["dev_uids"]
        locked_uids = manifest["locked_test_uids"]

        self.assertEqual(len(dev_uids), len(set(dev_uids)), "Duplicate UIDs in dev_uids")
        self.assertEqual(len(locked_uids), len(set(locked_uids)), "Duplicate UIDs in locked_test_uids")
        self.assertEqual(len(set(dev_uids) & set(locked_uids)), 0, "Dev and Locked Test overlap!")
        self.assertEqual(len(dev_uids) + len(locked_uids), manifest["total_records"])

        dev_path = next((p for p in DEV_PATH_CANDIDATES if p.exists()), None)
        if dev_path is not None:
            dev_records = json.loads(dev_path.read_text(encoding="utf-8"))
            dev_file_uids = [str(r.get("uid")) for r in dev_records]
            self.assertEqual(set(dev_file_uids), set(dev_uids))
            self.assertEqual(len(set(dev_file_uids) & set(locked_uids)), 0)

    def test_longmemeval_dev71_zero_leakage_against_429_holdout(self) -> None:
        dev_ids_path = LME_DIR / "development_ids.json"
        holdout_ids_path = LME_DIR / "holdout_ids.json"
        dev_data_path = LME_DIR / "dev_71.json"
        dev21_path = LME_DIR / "dev_21_ids.json"

        self.assertTrue(dev_ids_path.exists(), "development_ids.json must exist")
        self.assertTrue(holdout_ids_path.exists(), "holdout_ids.json must exist")
        self.assertTrue(dev21_path.exists(), "dev_21_ids.json must exist")

        dev_ids = set(json.loads(dev_ids_path.read_text(encoding="utf-8"))["question_ids"])
        holdout_ids = set(json.loads(holdout_ids_path.read_text(encoding="utf-8"))["question_ids"])
        dev21_ids = set(json.loads(dev21_path.read_text(encoding="utf-8"))["question_ids"])

        self.assertEqual(len(dev_ids), 71)
        self.assertEqual(len(holdout_ids), 429)
        self.assertEqual(len(dev_ids & holdout_ids), 0)
        self.assertEqual(len(dev21_ids), 21)
        self.assertTrue(dev21_ids.issubset(dev_ids))
        self.assertEqual(len(dev21_ids & holdout_ids), 0)

        if dev_data_path.exists():
            dev_items = json.loads(dev_data_path.read_text(encoding="utf-8"))
            file_ids = {str(x["question_id"]) for x in dev_items}
            self.assertEqual(file_ids, dev_ids)
            self.assertEqual(len(file_ids & holdout_ids), 0)


if __name__ == "__main__":
    unittest.main()