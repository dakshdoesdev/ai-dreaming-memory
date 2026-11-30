import json
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import Mock

import train_memory_lora as trainer


class FakeTokenizer:
    """Tiny character tokenizer with a predictable assistant prefix for stdlib tests."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "".join(f"<{row['role']}>{row['content']}" for row in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return list(text.encode())


class TrainingContractTests(unittest.TestCase):
    def test_amp_overflow_is_skipped_then_finite_update_is_counted(self):
        class FakeScaler:
            value = 16.0
            overflow = True

            def is_enabled(self):
                return True

            def get_scale(self):
                return self.value

            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                pass

            def step(self, optimizer):
                if not self.overflow:
                    optimizer.step()

            def update(self):
                if self.overflow:
                    self.value /= 2
                self.overflow = False

        scaler, optimizer, loss, clip = FakeScaler(), Mock(), Mock(), Mock()
        self.assertFalse(trainer.scaled_optimizer_step(loss, optimizer, [], scaler, clip))
        optimizer.step.assert_not_called()
        self.assertTrue(trainer.scaled_optimizer_step(loss, optimizer, [], scaler, clip))
        optimizer.step.assert_called_once_with()
        self.assertEqual(loss.backward.call_count, 2)
        self.assertFalse(clip.call_args.kwargs["error_if_nonfinite"])

    def test_cpu_clipping_still_rejects_nonfinite_gradients(self):
        scaler = Mock()
        scaler.is_enabled.return_value = False
        clip = Mock(side_effect=ValueError("nonfinite gradient"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            trainer.scaled_optimizer_step(Mock(), Mock(), [], scaler, clip)
        self.assertTrue(clip.call_args.kwargs["error_if_nonfinite"])
        scaler.step.assert_not_called()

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
