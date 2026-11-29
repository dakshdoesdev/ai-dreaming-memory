import hashlib
from pathlib import Path
import sqlite3
import subprocess
import sys
import json
import tempfile
import unittest

from retrieval_controls import run_controls


class PackingControlsTests(unittest.TestCase):
    def test_rechunk_option_reaches_cli_report_without_modifying_database(self):
        from paper_store import PaperStore
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            database = root / "papers.db"
            store = PaperStore(str(database))
            store.upsert_paper({"arxiv_id": "2507.05257v1", "title": "Unicode evidence"},
                               ("mémoire evidence 検索 " * 160))
            store.close()
            before = hashlib.sha256(database.read_bytes()).hexdigest()
            questions = root / "questions.json"
            questions.write_text(json.dumps([{"id": "known", "question": "mémoire evidence?", "kind": "recall",
                "required": [["検索"]], "support_papers": ["2507.05257v1"]}]))
            target = root / "report.json"
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("research_lab.py")),
                "--offline", "--db", str(database), "evaluate", "--questions", str(questions),
                "--chunk-chars", "400", "--max-chunks-per-paper", "2", "--out", str(target)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(target.read_text())
            self.assertTrue(report["smoke_only"])
            self.assertEqual(report["chunk_chars"], 400)
            self.assertEqual(len(report["records"]), 3)
            self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), before)

    def test_controls_are_read_only_bounded_and_do_not_treat_unknown_as_recall(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "papers.db"
            with sqlite3.connect(path) as db:
                db.execute("CREATE TABLE paper_chunks(arxiv_id,chunk_index,text)")
                db.executemany("INSERT INTO paper_chunks VALUES (?,?,?)",
                               [("paper", i, "method retrieval " + "x" * 1280) for i in range(8)])
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            questions = [{"id": "known", "question": "method?", "kind": "recall", "required": [["retrieval"]], "support_papers": ["paper"]},
                         {"id": "unknown", "question": "private password?", "kind": "abstention", "required": [["UNKNOWN"]], "support_papers": []}]
            report = run_controls(path, questions)
            self.assertEqual(report["model_calls"], 0)
            self.assertEqual(len(report["conditions"]), 8)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            for condition in report["conditions"]:
                self.assertEqual(condition["answerable_question_count"], 1)
                self.assertEqual(condition["selected_source_chunks"], 6 if condition["max_chunks_per_paper"] else 8)
                for row in condition["records"]:
                    self.assertLessEqual(row["serialized_characters"], condition["budget"])
                    self.assertLessEqual(row["documents"], 4)
                    if row["kind"] == "abstention":
                        self.assertIsNone(row["all_alias_groups_in_retrieved_text"])


if __name__ == "__main__":
    unittest.main()
