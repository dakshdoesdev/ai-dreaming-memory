import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

import train_memory_lora as trainer


class FakeTokenizer:
    """Tiny character tokenizer with a predictable assistant prefix for stdlib tests."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "".join(f"<{row['role']}>{row['content']}" for row in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return list(text.encode())


class TrainingContractTests(unittest.TestCase):
    def test_assistant_only_mask_and_no_target_truncation(self):
        row = {"question": "Which project label?", "answer": "AB42"}
        encoded = trainer.encode_example(FakeTokenizer(), row, max_length=1000)
        prefix = encoded["prompt_tokens"]
        self.assertTrue(all(label == -100 for label in encoded["labels"][:prefix]))
        self.assertEqual(encoded["labels"][prefix:], list(b"AB42"))
        self.assertEqual(encoded["target_tokens"], 4)
        with self.assertRaisesRegex(ValueError, "truncate"):
            trainer.encode_example(FakeTokenizer(), row, max_length=3)
        with self.assertRaises(ValueError):
            trainer.encode_example(FakeTokenizer(), {"question": "x", "answer": ""})

    def test_bad_chat_template_prefix_is_rejected(self):
        class BadTokenizer(FakeTokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [1, 2, 3] if add_generation_prompt else [4, 5, 6, 7]
        with self.assertRaisesRegex(ValueError, "prefix"):
            trainer.encode_example(BadTokenizer(), {"question": "x", "answer": "y"})

    def test_replay_batch_is_equal_sized_and_contains_only_current_retained(self):
        current, retained = ["new"], ["old"]
        self.assertEqual(trainer.sample_batch(current, None, random.Random(2)), ["new"] * 4)
        batch = trainer.sample_batch(current, retained, random.Random(2))
        self.assertEqual(batch.count("new"), 2)
        self.assertEqual(batch.count("old"), 2)
        with self.assertRaises(ValueError):
            trainer.sample_batch([], retained, random.Random(2))
        with self.assertRaises(ValueError):
            trainer.sample_batch(current, [], random.Random(2))
        with self.assertRaises(ValueError):
            trainer.sample_batch(current, retained, random.Random(2), batch_size=3)

    def test_full_prompt_token_limit_includes_system_question_and_evidence(self):
        tokenizer = FakeTokenizer()
        baseline = len(trainer.inference_tokens(tokenizer, "label?", []))
        budget = len(trainer.inference_tokens(tokenizer, "label?", ["short fact"]))
        selected, tokens = trainer.pack_context(tokenizer, "label?", ["x" * 1000, "short fact"], budget)
        self.assertEqual(selected, ["short fact"])
        self.assertEqual(len(tokens), budget)
        self.assertGreater(budget, baseline)
        with self.assertRaisesRegex(ValueError, "alone exceeds"):
            trainer.pack_context(tokenizer, "label?", [], baseline - 1)

    def test_exact_scoring_never_finds_a_code_inside_a_wrong_answer(self):
        self.assertTrue(trainer.exact_answer('"AB42".', "AB42"))
        self.assertTrue(trainer.exact_answer("UNKNOWN", "UNKNOWN"))
        self.assertFalse(trainer.exact_answer("The label is AB42", "AB42"))
        self.assertFalse(trainer.exact_answer("UNKNOWN but AB42", "UNKNOWN"))

    def test_help_does_not_import_optional_training_packages(self):
        code = "import sys; import train_memory_lora; assert not any(x in sys.modules for x in ('torch','transformers','peft')); print('lazy imports verified')"
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).parent,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        help_result = subprocess.run([sys.executable, "-B", str(Path(trainer.__file__)), "--help"],
                                     text=True, capture_output=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--self-check", help_result.stdout)


if __name__ == "__main__":
    unittest.main()
