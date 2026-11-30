"""Deterministic synthetic memory sessions; no private conversations or paper text."""

import hashlib
import json
import random


def data_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def build_dataset(seed=42):
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    used = set()

    def unique(prefix):
        while True:
            value = prefix + "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=6))
            if value not in used:
                used.add(value)
                return value

    first = [{"entity": unique("P"), "answer": unique("L")} for _ in range(16)]
    updates = [{"entity": row["entity"], "answer": unique("L")} for row in first[:4]]
    new = [{"entity": unique("P"), "answer": unique("L")} for _ in range(8)]
    retained = [dict(row) for row in first[4:]]

    def train(facts):
        return [{"entity": row["entity"], "question": template.format(entity=row["entity"]), "answer": row["answer"]}
                for row in facts for template in (
                    "What is the access label for project {entity}?",
                    "Give project {entity}'s access label.")]

    questions = []
    for kind, facts in (("retained", retained), ("updated", updates), ("new", new)):
        questions.extend({"id": kind + "-" + row["entity"], "entity": row["entity"], "kind": kind,
                          "question": "Recall the current access label assigned to project " + row["entity"] + ".",
                          "answer": row["answer"]} for row in facts)
    for index in range(4):
        entity = unique("P")
        questions.append({"id": "unknown-" + str(index), "entity": entity, "kind": "unknown",
                          "question": "Recall the current access label assigned to project " + entity + ".",
                          "answer": "UNKNOWN"})
    return {"scope": "synthetic-development-pilot-not-paper-benchmark", "seed": seed,
            "stage1": first, "stage2": updates + new, "retained": retained,
            "train_stage1": train(first), "train_stage2": train(updates + new), "train_replay": train(retained),
            "questions": questions, "current_facts": retained + updates + new}
