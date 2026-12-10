# Assumption-Indexed Reactive World-State Memory for Long-Horizon LLM Agents (LLM-ATMS)

Official reference implementation, SHA-256 cryptographic freeze manifests, offline unit test suite, statistical reports, and vector figure generation scripts accompanying:

> **Assumption-Indexed Reactive World-State Memory for Long-Horizon LLM Agents**  
> Jingtao Jin, Baha Ihnaini  
> Department of Computer Science and Technology, Wenzhou-Kean University

---

## Overview

Long-horizon LLM agents rely predominantly on append-only document stores or text-similarity graphs. When an underlying world state changes implicitly across dozens of sessions—without repeating keywords from earlier derived beliefs—passive retrieval surfaces outdated memories and fails to adapt downstream plans.

**LLM-ATMS** introduces an open-domain, schema-free **Assumption-Indexed Reactive World-State Memory** comprising four layers and an asymmetric read-time verification extension:

1. **Layer 1 — Append-Only Provenance Store (`llm_atms/layer1_evidence.py`)**: Retains full verbatim user and assistant turns with ISO dates and hybrid BM25 + dense RRF retrieval so historical recall is never overwritten.
2. **Layer 2 — Open-Domain Induction & Consolidation (`llm_atms/layer2_extractor.py`)**: Induces typed open-domain state variables (`confirmed` vs. `tentative`), derived beliefs with bounded precondition clauses ($k_{\max}=3$), two-stage mutual-exclusivity consolidation ($\theta_{\mathrm{hi}}=0.92$, borderline confirmation over $[0.48, 0.92)$), and conservative binary cross-domain conflict auditing.
3. **Layer 3 — Bipartite DNF Reactive Graph (`llm_atms/layer3_atms.py`)**: Maintains an inverted variable-to-belief subscription index with disjunctive normal form (DNF) AND/OR validity evaluation and scoped tentative assumption environments, yielding $O(\deg(v))$ reactive propagation and exact lossless rollback without overwriting persistent state.
4. **Layer 4 — Budget-Matched Dual-Channel Readout (`llm_atms/layer4_readout.py`)**: Allocates a fixed 1,800-token readout budget across an **Active Constraint Ledger** (Channel 2), validity-filtered conditioned beliefs with explicit `SUSPENDED` warnings (Channel 1A), and provenance-tagged verbatim evidence (Channel 1B).
5. **Asymmetric Fast-Write / Slow-Verify Readout (`llm_atms_v5/`)**: Motivated by the empirical write-time soft-edge *escape hatch* negative finding (−20.0 pts on unseen Dev-Val-10), frozen build `v5` keeps the binary `v4.1` write graph completely untouched and executes a single query-local System-2 verification call over a cross-channel dated bundle at readout time without writing verification decisions back to persistent storage.

### Headline Empirical Findings

- **Sealed Blind Confirmation (STALE Test-B, $N=60$, 180 queries, GPT-5.4-mini)**: Frozen `v5` raises overall accuracy from **43.89%** (`v4.1`) to **55.00%** (**+11.11 pts**, 95% CI $[+4.44, +18.33]$, 23W/3L, exact McNemar $p=8.8\times 10^{-5}$) at **\$0.012/scenario** marginal verifier cost, decomposing exactly 50%/50% into cross-channel pairing (+5.56 pts, $p=0.0414$) and single-call System-2 reasoning (+5.56 pts, $p=0.0129$).
- **Cross-Backbone Portability & Mem0 2.2.1 Comparison**: On STALE S1 ($N=60$), frozen `v4.1` achieves **57.22%** on GPT-5.4-mini (vs. **18.89%** for official Mem0 2.2.1, +38.33 pts, $p<10^{-15}$; `v5` reaches **60.56%**, +41.67 pts, $p<10^{-16}$) and transfers zero-edit to open-weight Qwen3-235B-A22B at **61.11%** (vs. **26.11%** Mem0, +35.00 pts at 13.8% lower API cost).
- **Schema-Free Efficiency vs. Official 33-Slot CUPMem ($N=40$, 120 queries)**: Frozen `v5` reaches **59.17%** vs. **62.50%** ($-3.33$ pts, $p=0.689$, exact **62.5% vs. 62.5%** State Resolution tie) with **0 predefined domain slots**, **4.68× fewer calls**, **4.49× fewer prompt tokens**, and **4.28× lower API cost** (\$25.61 vs. \$109.75).
- **General Recall & Safety (LongMemEval-S)**: On expanded $N=210$ (204 clusters, GPT-5.4-mini), frozen `v4.1` leads all estimators (Micro 66.67%, Macro 69.96%, 429-weighted 61.16%; +4.29 pts vs. Flat Hybrid RAG, $p=0.163$, n.s.). Frozen `v5` produces **0/211 false supersessions** across Dev-71 and Holdout $N=140$.
- **Systems Scaling**: Across 50-session STALE trajectories ($N=60$), $|V(t)|$, $|B_t|$, and $|R_t|$ grow linearly while mean degree stays $\bar{d}(t)\in[0.843, 0.865]=O(1)$, cutting cumulative propagation operations by **369.4×** (14.3 vs. 5,269.5 ops; **264.0×** on LongMemEval-S) and beating Flat Hybrid RAG on p95 single-query latency (**3.77 s vs. 3.98 s**).

---

## Repository Structure

```text
.
├── llm_atms/                   # Frozen base build v4.1 (12 Python modules, SHA-256 sealed)
├── llm_atms_v5/                # Frozen read-time verification build v5 (7 isolated modules, SHA-256 sealed)
├── tests/                      # 25 offline unit tests for v4.1 (Layer 1–4, zero-contamination, split isolation)
├── tests_v5/                   # 21 offline unit tests for v5 (cross-channel verifier, deterministic gates)
├── scripts/                    # Cryptographic freeze verifiers, benchmark runners, and statistical analyzers
├── manuscript_scripts/         # Native 7.16-in IEEE TKDE vector figure & diagram regeneration scripts
├── data/                       # SHA-256 freeze manifests, split manifests, and deterministic engine baselines
├── results/                    # Complete statistical reports & compact per-experiment summary JSONs
├── requirements.txt            # Python dependencies
├── CHECKSUMS_SHA256.txt        # SHA-256 digests of tracked repository files
└── LICENSE                     # MIT License
```

---

## Quick Verification (Offline, Zero API Cost)

Requires Python 3.11+ and dependencies from `requirements.txt` (`pip install -r requirements.txt`).

1. **Verify both immutable SHA-256 cryptographic freeze manifests (`v4.1` 22 files + 5 prompts, `v5` 7 files + 3 prompts):**
   ```bash
   python scripts/verify_freeze_manifest.py
   python scripts/generate_freeze_manifest_v5.py --verify-only
   ```

2. **Run all 46 offline unit tests (`tests/` + `tests_v5/`):**
   ```bash
   python -m unittest discover -s tests -v
   python -m unittest discover -s tests_v5 -v
   ```

3. **Run the deterministic Layer 3 engine edge-noise stress check (0%–30% spurious edges, 100 trials):**
   ```bash
   python scripts/run_offline_stress_check.py
   ```

4. **Regenerate all nine IEEE TKDE vector PDF figures (`Fig. 1–7`, `Fig. S1–S2`) directly from `results/` and `data/`:**
   ```bash
   python manuscript_scripts/generate_tkde_diagrams.py
   python manuscript_scripts/generate_tkde_figures.py
   # Outputs saved to manuscript_scripts/output_figures/
   ```

---

## Upstream Benchmarks (Not Redistributed)

To respect upstream licenses and repository size limits, raw third-party benchmark corpora are not redistributed in this repository. All exact scenario/query split IDs and SHA-256 digests are provided in `data/STALE/` and `data/LongMemEval/` so any researcher can reconstruct the exact pre-registered splits from upstream sources:

- **STALE** (Chao et al., 2026): Official repository `icedreamc/STALE` (`T1_T2_400_FULL.json`, SHA-256 `5f3ec375179e20e2...`). Place under `data/STALE/` and reconstruct splits via `data/STALE/split_manifest.json`, `locked_test_s1_60_manifest.json`, and `locked_test_b1_v5_60_manifest.json`.
- **LongMemEval-S** (Wu et al., 2025): Official release (`longmemeval_s_cleaned.json`). Place under `data/LongMemEval/` and reconstruct splits via `development_ids.json`, `holdout_ids.json`, `holdout_s1_140_manifest.json`, and `holdout_b3_plus70_manifest.json` (`b3_70_ids_sha256 = 2d836df3bd2f09fe...`).

> **Sealed Holdout Boundary:** Across all experiments, 220 STALE locked scenarios and 219 LongMemEval-S holdout queries remain completely untouched.

---

## License

Code, manifests, and figure scripts in this repository are released under the [MIT License](LICENSE). Upstream datasets and third-party baselines retain their respective original licenses.
