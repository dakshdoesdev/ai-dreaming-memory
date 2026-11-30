# Actual LLM training pilot

The original agent retrieves generated replay text without changing model weights. This optional pilot performs **LoRA adapter fine-tuning** of an open causal language model and tests sequential learning versus old-example replay. It does not train the hosted Token Lab model or pretrain an LLM from scratch.

## Model and environment

- Base: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`, Apache-2.0.
- Method: [PEFT LoRA](https://huggingface.co/docs/peft/en/quicktour), rank 8, alpha 16, q/v projection adapters, zero adapter dropout.
- Manual PyTorch loop: batch 4, AdamW learning rate 0.0003, 64 updates per stage, assistant-only loss, maximum 192 training tokens.
- Training-only packages are pinned in [training/requirements.txt](../training/requirements.txt). Kaggle supplies CUDA-enabled PyTorch. The core application and standard unit tests still need no external Python packages.

## What is being tested

The deterministic development data contains synthetic projects with opaque labels. Session one introduces 16 facts. Session two updates four and introduces eight; 12 earlier facts remain valid. Test question wording differs from the training questions. The facts and target labels are intentionally learned during training: this tests memory recall, not unseen-fact generalization or research-paper understanding.

1. Evaluate the unadapted base with and without raw RAG.
2. Train and save one session-one adapter; measure its recall on the 12 retained facts.
3. Reload that identical adapter into two branches with fresh optimizers.
4. Train the sequential branch on current facts only; train the replay branch with two current and two retained examples per batch. Superseded values are excluded from replay.
5. Evaluate both adapters with and without the same latest-facts RAG store.

The six final conditions use the same model/tokenizer, generation settings, and 384-token **full-prompt admission limit**. Tokenizer counts include system instructions and question. Realized token counts still differ between closed-book and RAG conditions. Equal optimizer steps also do not imply equal current-example exposure or FLOPs; per-entity/question exposure and actual training tokens are recorded.

## Execution

For a training-capable environment:

```bash
python -m pip install -r training/requirements.txt
python train_memory_lora.py --self-check --out results/tiny-training-check
python train_memory_lora.py --out results/lora-pilot --steps 64 --seed 42 --device cuda
```

The self-check performs two gradient updates on a randomly initialized tiny Qwen configuration on CPU. It checks masking, finite loss, changed adapters and frozen base weights. It is not a pretrained-model evaluation. Output directories must be new.

For Kaggle, use [the self-contained notebook](../notebooks/train_memory_lora.ipynb), enable Internet and a GPU, and run all cells. Its embedded source files are SHA256-verified before execution. It downloads the pinned public model without API secrets. The pilot uses `cuda:0` only, even if a two-T4 accelerator is assigned. Check quota before larger runs.

Rebuild the notebook after source edits:

```bash
python training/build_kaggle.py
```

Kaggle output is written below `/kaggle/working/memory-lora-run`: adapter checkpoints, provenance, full loss sequences, per-condition answers, progress events and `metrics.json`. A completed metrics file is written only after all conditions finish; setup/training failures are saved separately. Original model weights and downloaded papers are not committed to this repository.

## Interpreting results

Require actual changed adapter tensors, unchanged frozen-base hashes, and completed evaluations before calling a run successful. Report retained, updated, new and unknown cases separately; compare old-fact scores with the session-one diagnostic to measure forgetting.

This is a one-seed, small synthetic development experiment with exact label scoring. Curating replay to omit obsolete facts is an explicit policy, not autonomous discovery. A zero or negative result is valid. It cannot establish paper-research quality, biological dreaming, broad memory superiority or the effect of scaling up to a larger LLM. Do not infer successful Kaggle training from an uploaded or queued notebook.

## Hosted runtime compatibility

The first Kaggle attempt reached a Tesla T4 and passed the tiny CPU self-check, but stopped before adapter training because its Python SQLite omitted FTS5. New empty stores now fall back to Python token filtering with the same BM25 scorer; the evaluation report identifies the backend. Existing FTS5-indexed databases still require an FTS5-capable SQLite build. The fallback is tested on synthetic ASCII project labels; Unicode tokenization can differ from SQLite's tokenizer. The failed attempt is preserved in [the attempt log](../artifacts/kaggle-lora-attempts.json).

CUDA mixed-precision training counts only applied optimizer updates. Overflow batches are recorded, the scaler can reduce its scale, and recovery is bounded to four attempted batches per requested update. Exposure and token counts include skipped attempts. A local one-parameter CUDA overflow/recovery check is recorded separately from model training.
