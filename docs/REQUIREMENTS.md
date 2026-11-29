# Evaluation Requirements & Acceptance Specification

Executable requirements for evaluating memory consolidation and synthetic replay against raw retrieval baselines. Literature summaries below are **author-reported** from primary arXiv pages and official repositories, not independent findings here.

**Status legend:** **Implemented** (verified in code/tests; no live rerun implied) · **Partial** (core mechanism present; budget, scope, or audit incomplete) · **Unimplemented** (absent from code and live studies).

---

## 1. Primary Sources (Author-Reported)

- **MemoryAgentBench** — Hu, Wang, & McAuley ([arXiv:2507.05257v4](https://arxiv.org/abs/2507.05257v4), [GitHub](https://github.com/HUST-AI-HYZ/MemoryAgentBench)): Tests incremental ingestion across Accurate Retrieval, Test-Time Learning, Long-Range Understanding, and Selective Forgetting / Conflict Resolution. Authors report chunk size, retrieved context, and construction cost shape comparisons across BM25, dense, and agentic systems, scoring with dataset-specific metrics (`SubEM`, exact match, `Recall@5`, or model judge).
- **LongMemEval** — Wu et al. ([arXiv:2410.10813v2](https://arxiv.org/abs/2410.10813v2), [GitHub](https://github.com/xiaowu0162/LongMemEval)): Tests 500 questions (extraction, multi-session/temporal reasoning, knowledge updates, abstention), separating indexing, retrieval, and reading. Authors report round/session granularity and fact-augmented keys help while isolated atomic facts lose detail, using LLM-judge scoring. The official repository also links to the separate LongMemEval-V2 benchmark; pin whichever benchmark and dataset revision is chosen.
- **Retain or Consolidate?** — Kang et al. ([arXiv:2607.17545v2](https://arxiv.org/abs/2607.17545v2)): Compares raw retention vs consolidation (*Merge*, *Abstract*, *Rewrite*) via coverage and signed replacement effects. Authors report a budget-dependent crossover on LongMemEval and LoCoMo (consolidation helps under tight token budgets; retention wins when loose budgets fit raw evidence) and propose Offline Abstraction-Safety harm calibration.
- **Naive RAG** — Bao et al. ([arXiv:2610.30755v1](https://arxiv.org/abs/2610.30755v1)): Evaluates dense retrieval + reranking over raw history (`Raw-RAG`) across LoCoMo, LongMemEval, MEME, and MemoryAgentBench. Authors report `Raw-RAG` ranks first across most settings because preserving raw values and dependency paths gives higher coverage than lossy memory transformations.

---

## 2. Executable Acceptance Requirements

### A. Same Source Corpus (`REQ-CORP`)

- **`REQ-CORP-01` Pinned immutable corpus [Implemented]:** Papers require explicit `vN` arXiv IDs and immutable `text_sha256`; mismatched re-ingestion raises `ValueError` without DB writes ([`paper_store.py`](../paper_store.py), [corpus-manifest.json](../artifacts/corpus-manifest.json)).
- **`REQ-CORP-02` Identical isolated input [Implemented]:** All arms ingest the same deterministic `selected_source_chunks` slice (`max_chunks_per_paper` first) into isolated temp SQLite storage, leaving the source DB unchanged ([`paper_eval.py`](../paper_eval.py), [`retrieval_controls.py`](../retrieval_controls.py)).
- **`REQ-CORP-03` Separated hashes & arm BM25 isolation [Implemented]:** Reports emit intact `source_corpus_sha256` / `evaluated_chunks_sha256` alongside retrieval-unit `corpus_sha256` / `evaluated_units_sha256`, computing BM25 statistics strictly within each arm's eligible documents ([`paper_eval.py`](../paper_eval.py), [`memory_lab.py`](../memory_lab.py)).

### B. Separate Retrieval Chunking vs Consolidation (`REQ-GRAN`)

- **`REQ-GRAN-01` Raw-only retrieval splitting [Implemented — offline/code verified; live rerun Unimplemented]:** Opt-in `--chunk-chars` splits `raw` retrieval units equally across arms while keeping `messages` rows, parent `source_id`s, `source_corpus_sha256`, `dream` prompts, 6-source batches (`consolidation_every_sources=6`), and preprocessing calls invariant. Verified by `test_retrieval_chunking_cannot_change_dream_prompts_or_source_hash` ([`test_paper_eval.py`](../test_paper_eval.py)) and [consolidation-invariance.json](../artifacts/consolidation-invariance.json) (`4` consolidation calls for both `24` original vs `96` split retrieval units; DB unchanged).
- **`REQ-GRAN-02` Pre-flight validation & provenance [Implemented]:** Invalid `chunk_chars` (`<=0`, `>2000`, bool/non-int) and blank or 1-char slices raise `ValueError` before inference (`model.calls == []`); retrieved evidence resolves to canonical `(arxiv_id, chunk_index)` (plus `subchunk_index` in [`retrieval_controls.py`](../retrieval_controls.py)) ([`paper_eval.py`](../paper_eval.py)).
- **`REQ-GRAN-03` Granularity-scaled `k` & boundary-safe splitting [Unimplemented]:** Coarse-vs-fine unit comparisons must scale `k` to avoid saturating below budget (currently `k=4` ties `budget=2400` and `6000` at `chunk_chars=400` in [RETRIEVAL_CONTROLS.md](../artifacts/RETRIEVAL_CONTROLS.md)) and split at word/sentence boundaries instead of mid-token cuts.

### C. Fair Baselines (`REQ-BASE`)

- **`REQ-BASE-01` Fixed reader & packing parity [Implemented]:** All arms share model ID, `temperature=0`, answer prompt, `k`, budget limit, and whole-entry budget admission ([`memory_lab.py`](../memory_lab.py)).
- **`REQ-BASE-02` Budget-crossover & matched-granularity live controls [Partial — live rerun Unimplemented]:** Comparative claims require running tight and loose budgets plus split raw controls (`arXiv:2607.17545v2`); CLI flags exist ([CLI.md](CLI.md)), live runs remain unexecuted.
- **`REQ-BASE-03` Dense + reranked raw baseline [Unimplemented]:** Include dense retrieval + reranking over raw history (`arXiv:2610.30755v1`, `arXiv:2507.05257v4`), not BM25/FTS5 alone.

### D. Evidence-Aware Scoring (`REQ-SCORE`)

- **`REQ-SCORE-01` Literal rubric & exact abstention [Implemented]:** Recall/task grading matches alias groups and rejects `forbidden` terms; abstention passes iff `normalized(answer) == "unknown"` ([`memory_lab.py`](../memory_lab.py)).
- **`REQ-SCORE-02` Coverage, utilization & replacement harm [Partial — gold passages & harm metric Unimplemented]:** Reports emit `retrieved_document_count`, text/serialized characters, and paper-level `source_recall`, but omit audited passage-level `Recall@K` (`answer_evidence_in_selected_chunks_verified: false` in [`paper_eval.py`](../paper_eval.py)) and raw-vs-consolidated regression rates (`arXiv:2607.17545v2`).
- **`REQ-SCORE-03` Calibrated judge or expert audit [Unimplemented]:** Final claims require blind expert review or calibrated judge scoring verifying attribution, negation, and paraphrases beyond substring matching ([RESULTS.md](../artifacts/RESULTS.md) holds manual 12-question notes only).

### E. Cost & Actual Token Accounting (`REQ-COST`)

- **`REQ-COST-01` Per-phase actual usage [Implemented]:** `TokenLab` records provider `prompt_tokens`, `completion_tokens`, latency, and missing-usage counts separately for preprocessing and answering ([`memory_lab.py`](../memory_lab.py), [`paper_eval.py`](../paper_eval.py)).
- **`REQ-COST-02` Tokenizer-enforced budgets [Unimplemented]:** Gate retrieval context by model token counts, not character limits (`2400` chars gave `4,451` vs `6,476` vs `7,056` prompt tokens in [RESULTS.md](../artifacts/RESULTS.md)).
- **`REQ-COST-03` Full resumed, cached & failed-call costs [Unimplemented]:** Accumulate token charges across resumed/cached extraction runs and retried/failed calls (currently excluded in [`paper_extract.py`](../paper_extract.py) and [deepseek-extractions.json](../artifacts/deepseek-extractions.json)).

### F. Held-Out Independent Evaluation (`REQ-EVAL`)

- **`REQ-EVAL-01` Zero prompt leakage [Implemented]:** Pre-inference question validation keeps held-out questions/answers out of consolidation prompts and retrieval indexes ([`paper_eval.py`](../paper_eval.py), [`test_paper_eval.py`](../test_paper_eval.py)).
- **`REQ-EVAL-02` Cluster floor vs statistical power [Implemented — CI floor only; power design Unimplemented]:** Paired deltas cluster by shared support papers and suppress `bootstrap_95_ci` below `5` clusters ([`paper_eval.py`](../paper_eval.py), [EXPERIMENT.md](EXPERIMENT.md)). **Five clusters is only a CI display floor, not adequate statistical power; confirmatory claims require formal power design.**
- **`REQ-EVAL-03` Independent & dynamic benchmark [Unimplemented]:** Evaluate post-cutoff or non-tuned corpora plus state-update/conflict tasks (`arXiv:2410.10813v2`, `arXiv:2507.05257v4`) powered beyond the 4-paper pilot ([paper_questions.json](../examples/paper_questions.json)).

### G. Reproducibility & Privacy (`REQ-PRIV`)

- **`REQ-PRIV-01` Provenance & safe I/O [Implemented]:** Log git/code/corpus/unit/question hashes, `seed`, and `arm_orders`; open `--out` with `"x"`; block exporting `status: "running"`; open diagnostic DBs via `?mode=ro` ([`research_lab.py`](../research_lab.py), [`retrieval_controls.py`](../retrieval_controls.py)).
- **`REQ-PRIV-02` Secret & transport boundary [Implemented]:** Read keys only from `OPENAI_API_KEY`; enforce HTTPS and refuse redirects (`NoRedirect`); keep SQLite DBs/caches out of Git ([`memory_lab.py`](../memory_lab.py)).
- **`REQ-PRIV-03` Public redaction & quote screening [Partial — answer quote check Unimplemented]:** `public_report` hashes source `text`/`evidence` (`source_passages_redacted: true`), while exported `answer`/`interpretation` text relies on manual screening ([`research_lab.py`](../research_lab.py)).

---

## 3. Concrete Remaining Gaps

1. **Live `report_version: 3` control runs** under tight, loose, and split-raw conditions (`REQ-GRAN-01`, `REQ-BASE-02`).
2. **Tokenizer-gated context budgets** (`REQ-COST-02`) and **resumed/cached/failed-call cost tracking** (`REQ-COST-03`).
3. **Dense + reranked raw baseline** (`REQ-BASE-03`), **`k` scaling**, and **word-boundary splitting** (`REQ-GRAN-03`).
4. **Passage-level gold spans, calibrated judge/expert attribution audit, and replacement-harm rate** (`REQ-SCORE-02`, `REQ-SCORE-03`).
5. **Powered independent multi-corpus & dynamic update/conflict benchmark** (`REQ-EVAL-02`, `REQ-EVAL-03`) plus **automated answer-quote/PII checks** (`REQ-PRIV-03`).
