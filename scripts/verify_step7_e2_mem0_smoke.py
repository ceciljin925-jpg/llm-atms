"""Tiny (< $0.005) end-to-end smoke verification for Official mem0ai 2.2.1 + OpenRouter Qwen3-235B."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_step7_e2_mem0 import _create_isolated_mem0, _format_mem0_context
from scripts.step5_api_utils import BudgetTracker, CachedOpenRouterEmbedder


def main() -> None:
    os.environ["MEM0_TELEMETRY"] = "False"
    api_key = os.environ["OPENROUTER_API_KEY"].strip()
    base_url = "https://openrouter.ai/api/v1"
    model = "qwen/qwen3-235b-a22b-2507"
    emb_db = ROOT / "runs/step5_s1_shared_emb_cache.sqlite"

    quota_event = threading.Event()
    budget = BudgetTracker(max_usd=0.20)
    emb = CachedOpenRouterEmbedder(
        model="sentence-transformers/all-minilm-l6-v2",
        api_key=api_key,
        base_url=base_url,
        cache_db_path=emb_db,
        quota_event=quota_event,
    )
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    tmp_dir = Path(tempfile.mkdtemp(prefix="mem0_smoke_"))
    try:
        mem = _create_isolated_mem0(
            uid="smoke_u1",
            model=model,
            api_key=api_key,
            base_url=base_url,
            shared_embedder=emb,
            usage_acc=usage,
            budget_tracker=budget,
            quota_event=quota_event,
            tmp_dir=tmp_dir,
        )
        r1 = mem.add(
            [
                {"role": "user", "content": "[Session Date: 2025-01-10] I moved to Seattle and love cycling to work."},
                {"role": "assistant", "content": "Noted that you live in Seattle and cycle to work!"},
            ],
            user_id="smoke_u1",
            metadata={"session_date": "2025-01-10"},
        )
        r2 = mem.add(
            [
                {"role": "user", "content": "[Session Date: 2025-02-15] I broke my ankle yesterday and am in a cast for 8 weeks."},
                {"role": "assistant", "content": "Hope your ankle heals quickly!"},
            ],
            user_id="smoke_u1",
            metadata={"session_date": "2025-02-15"},
        )
        sres = mem.search(query="How should I commute tomorrow?", filters={"user_id": "smoke_u1"}, top_k=10, threshold=0.05)
        ctx = _format_mem0_context(sres, max_tokens=1800)
        print("MEM0_SMOKE_OK")
        print("ADD1:", json.dumps(r1, ensure_ascii=False))
        print("ADD2:", json.dumps(r2, ensure_ascii=False))
        print("SEARCH_CTX:", ctx["rendered_prompt_context"])
        print("USAGE:", json.dumps(usage), "BUDGET:", json.dumps(budget.snapshot()))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
