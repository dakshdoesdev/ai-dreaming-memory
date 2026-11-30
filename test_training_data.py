import unittest
import ast
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

from training_data import build_dataset, data_hash


class TrainingDataTests(unittest.TestCase):
    def test_kaggle_notebook_embeds_only_reviewed_sources_with_matching_hashes(self):
        spec = importlib.util.spec_from_file_location("kaggle_builder", Path(__file__).parent / "training/build_kaggle.py")
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        with tempfile.TemporaryDirectory() as temp:
            notebook = json.loads(builder.build(Path(temp) / "pilot.ipynb").read_text())
        codes = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        assignments = {}
        for node in ast.parse(codes[0]).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("payload", "manifest"):
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
        self.assertEqual(set(assignments["payload"]), set(builder.SOURCES))
        for name, encoded in assignments["payload"].items():
            data = base64.b64decode(encoded)
            self.assertEqual(hashlib.sha256(data).hexdigest(), assignments["manifest"]["source_sha256"][name])
            self.assertEqual(data, (builder.ROOT / name).read_bytes())
        for code in codes:
            ast.parse(code)
        self.assertIn("'--steps', '64'", codes[-1])

    def test_reproducibility_and_scope(self):
        data = build_dataset(42)
        self.assertEqual(data, build_dataset(42))
        self.assertNotEqual(data_hash(data), data_hash(build_dataset(43)))
        self.assertEqual(len(data["questions"]), 28)
        self.assertEqual(len(data["current_facts"]), 24)
        self.assertEqual(data["scope"], "synthetic-development-pilot-not-paper-benchmark")
        for value in (True, "42"):
            with self.assertRaises(ValueError):
                build_dataset(value)

    def test_replay_never_restores_obsolete_updated_values(self):
        data = build_dataset()
        original = {row["entity"]: row["answer"] for row in data["stage1"]}
        current = {row["entity"]: row["answer"] for row in data["current_facts"]}
        updated = {row["entity"] for row in data["stage2"] if row["entity"] in original}
        self.assertEqual(len(updated), 4)
        self.assertTrue(all(current[entity] != original[entity] for entity in updated))
        self.assertTrue(all(row["entity"] not in updated for row in data["train_replay"]))
        self.assertTrue(all(row["answer"] == current[row["entity"]] for row in data["train_replay"]))

    def test_evaluation_wording_and_unknown_entities_are_not_training_examples(self):
        data = build_dataset()
        training = data["train_stage1"] + data["train_stage2"] + data["train_replay"]
        prompts = {row["question"] for row in training}
        entities = {row["entity"] for row in training}
        self.assertTrue(all(row["question"] not in prompts for row in data["questions"]))
        self.assertTrue(all(row["entity"] not in entities and row["answer"] == "UNKNOWN"
                            for row in data["questions"] if row["kind"] == "unknown"))
        self.assertNotIn("UNKNOWN", {row["answer"] for row in training})


if __name__ == "__main__":
    unittest.main()
