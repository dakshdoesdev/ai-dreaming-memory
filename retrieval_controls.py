"""Offline raw-RAG packing diagnostics; no API calls or generated-answer scores."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3

from memory_lab import Memory, normalized
from paper_eval import validate_questions


def run_controls(database, questions):
    with contextlib.closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT arxiv_id,chunk_index,text FROM paper_chunks ORDER BY arxiv_id,chunk_index").fetchall()
    if not rows:
        raise ValueError("Collect papers before running retrieval controls.")
    validate_questions(questions, {row[0] for row in rows})
    conditions = []
    for prefix in (6, None):
        selected = [row for row in rows if prefix is None or row[1] < prefix]
        for width in (None, 400):
            for budget in (2400, 6000):
                with contextlib.closing(Memory(":memory:")) as memory:
                    provenance = {}
                    for paper, parent, text in selected:
                        size = width or len(text)
                        for index, start in enumerate(range(0, len(text), size)):
                            source = memory.add(paper, "user", text[start:start + size])
                            provenance[source] = {"paper_id": paper, "chunk_index": parent, "subchunk_index": index}
                    records = []
                    for question in questions:
                        evidence = memory.retrieve(question["question"], "rag", k=4, budget=budget)
                        found = {provenance[sid]["paper_id"] for item in evidence for sid in item["sources"]}
                        support = set(question["support_papers"])
                        # Conservative proxy: aliases must occur within one retrieved document, not across slice boundaries.
                        texts = [" " + normalized(item["text"]) + " " for item in evidence]
                        covered = [any(" " + normalized(alias) + " " in text
                                       for alias in group for text in texts) for group in question["required"]]
                        records.append({"question_id": question["id"], "kind": question["kind"],
                            "documents": len(evidence), "text_characters": sum(len(e["text"]) for e in evidence),
                            "serialized_characters": sum(len(json.dumps(e, ensure_ascii=False)) for e in evidence),
                            "support_paper_recall": len(found & support) / len(support) if support else None,
                            "all_alias_groups_in_retrieved_text": all(covered) if support else None,
                            "provenance": [provenance[sid] for item in evidence for sid in item["sources"]]})
                    answerable = [row for row in records if row["kind"] != "abstention"]
                    conditions.append({"max_chunks_per_paper": prefix, "chunk_chars": width, "budget": budget,
                        "indexed_documents": len(provenance), "selected_source_chunks": len(selected),
                        "source_sha256": hashlib.sha256(json.dumps(selected).encode()).hexdigest(),
                        "mean_documents": sum(row["documents"] for row in records) / len(records),
                        "mean_serialized_characters": sum(row["serialized_characters"] for row in records) / len(records),
                        "support_paper_recall": sum(row["support_paper_recall"] for row in answerable) / len(answerable) if answerable else None,
                        "answerable_questions_with_all_alias_groups": sum(row["all_alias_groups_in_retrieved_text"] for row in answerable),
                        "answerable_question_count": len(answerable), "records": records})
    return {"experiment": "raw-rag-packing-controls", "model_calls": 0,
        "questions_sha256": hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest(),
        "conditions": conditions, "limitations": [
            "Retrieval-only diagnostics; alias presence is not model answer accuracy or scientific correctness.",
            "Questions are the original shallow pilot rubric, not an independent held-out dataset.",
            "Splitting can cut words and phrases; all-groups presence can undercount valid distributed evidence.",
            "A 6000-character budget is a packing control, not token-matched inference.",
            "Smaller chunks alter BM25 statistics and top-k coverage; no claim of universal improvement."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/papers.sqlite3")
    parser.add_argument("--questions", default="examples/paper_questions.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = run_controls(args.db, json.loads(Path(args.questions).read_text()))
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as handle:
        json.dump(report, handle, indent=2)
    print(target)


if __name__ == "__main__":
    main()
