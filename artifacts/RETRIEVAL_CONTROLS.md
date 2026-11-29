# Retrieval packing controls

**Offline retrieval diagnostics only. No model calls, answer generation or accuracy scores.** These tests use the existing fixed 12-question rubric (10 answerable, 2 abstention questions) and the locally collected paper corpus. The source database is opened read-only.

## Measured results

| Scope | Chunk size | Character budget | Mean docs/query | Supporting-paper recall | All required phrases present |
| --- | --- | ---: | ---: | ---: | ---: |
| First 6 chunks/paper | Original | 2,400 | 1.00 | 90% | 4/10 |
| First 6 chunks/paper | Original | 6,000 | 4.00 | 100% | 9/10 |
| First 6 chunks/paper | 400 | 2,400 | 4.00 | 100% | 8/10 |
| First 6 chunks/paper | 400 | 6,000 | 4.00 | 100% | 8/10 |
| Full corpus | Original | 2,400 | 2.00 | 100% | 2/10 |
| Full corpus | Original | 6,000 | 4.00 | 95% | 6/10 |
| Full corpus | 400 | 2,400 | 4.00 | 95% | 7/10 |
| Full corpus | 400 | 6,000 | 4.00 | 95% | 7/10 |

## What this establishes

The raw prefix baseline cannot pack two typical original chunks under the 2400-character limit. Increasing that limit to 6000 admits four documents and increases required-phrase coverage from 4/10 to 9/10. Using 400-character pieces at the original budget admits four pieces and reaches 8/10. The original 5/12-versus-10/12 model comparison therefore needs stronger raw-RAG controls before its gain can be attributed to consolidation.

Full-corpus results are less favorable than the prefix controls: more distractors change retrieval ranking. A larger budget can also select fewer supporting papers at fixed top-k. Neither more text nor smaller chunks guarantees better retrieval or better answers.

## Implementation and regression tests

- `research_lab.py evaluate --chunk-chars N` splits selected source chunks after prefix selection, identically for all arms; defaults preserve the original chunking.
- Exact slices preserve source content. Version-3 model evaluation uses canonical parent-source IDs; the raw-only diagnostic also records subchunk indices. The source database remains unchanged.
- Reports expose actual document counts, text characters and serialized evidence characters per answer and mean usage by arm.
- Preflight rejects blank or one-character split tails before any model calls. Reports distinguish selected source chunks from evaluation units and provide per-paper unit hashes.
- Regressions cover the original packing ceiling, larger-budget packing, finer-granularity packing, exact selected-text coverage, provenance, invalid arguments before inference, Unicode and end-to-end CLI propagation.
- A three-repeat offline smoke run completed 108 answer calls over the real prefix with 400-character pieces; all serialized contexts stayed within 2400 characters. This verifies orchestration only.

## How to solve the comparison problem

1. Keep the original study unchanged and label its packing limitation.
2. Run raw RAG with original chunks and a 6000-character budget as a packing sensitivity control.
3. Run all three arms with `--chunk-chars 400 --budget 2400` as a retrieval-granularity control. In report version 3, consolidation keeps original source chunks and batches; its prompts and call schedule are invariant to retrieval size.
4. For a stronger causal comparison, match actual input tokens and source evidence coverage, vary top-k, and compare several independent question/paper sets. The current character-budget controls do not implement token matching.
5. Score generated answers with an audited rubric including paraphrases, attribution and citations. These phrase-presence measurements do not replace a live answer trial.

```bash
python3 -m unittest discover -v
python3 retrieval_controls.py --db data/papers.sqlite3 --out results/packing-controls.json

# Requires a configured AMD Token Lab key; not run for this follow-up.
python3 research_lab.py evaluate --max-chunks-per-paper 6 --budget 6000 --out results/wide-context.json
python3 research_lab.py evaluate --max-chunks-per-paper 6 --chunk-chars 400 --budget 2400 --out results/small-chunks.json
```

## Limits

Phrase coverage means every required alias group appears within retrieved documents; it does not show correct reasoning or scientific validity. Arbitrary character cuts can split terms or evidence, and paper-level recall does not establish answer-bearing passage recall. Smaller retrieval units still change BM25 statistics. Report version 3 now keeps consolidation source units and call count unchanged. The same pilot questions were reused for diagnosis, so this is exploratory, not an independent confirmatory study.

No live Token Lab follow-up was run because no API key was configured in the current environment. Do not reuse the old pilot scores as scores for the new controls. The original corpus and published model-answer artifacts were preserved.

[Machine-readable control records](retrieval-packing-controls.json) · [Original live pilot](RESULTS.md)
