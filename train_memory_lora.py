"""Bounded, actual LoRA memory training; optional dependencies are loaded only at run time."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import time


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SYSTEM = ("Return only the access label for the named project. If it is unknown, return UNKNOWN. "
          "These are synthetic labels, not real credentials.")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def encode_example(tokenizer, row, max_length=192):
    """Mask every prompt token and reject overflow rather than truncating the answer."""
    if not all(isinstance(row.get(field), str) and row[field].strip() for field in ("question", "answer")):
        raise ValueError("Training examples need a nonempty question and answer.")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
    prefix = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    tokens = list(tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": row["answer"]}],
                                               tokenize=True, add_generation_prompt=False))
    if tokens[:len(prefix)] != prefix or len(tokens) <= len(prefix):
        raise ValueError("Chat template does not expose a valid assistant-only target prefix.")
    if len(tokens) > max_length:
        raise ValueError("Training example exceeds max length; refusing to truncate its target.")
    return {"input_ids": tokens, "labels": [-100] * len(prefix) + tokens[len(prefix):],
            "prompt_tokens": len(prefix), "target_tokens": len(tokens) - len(prefix)}


def sample_batch(current, retained, rng, batch_size=4):
    if not current or batch_size < 1:
        raise ValueError("A nonempty current training set and positive batch size are required.")
    if retained is None:
        return [rng.choice(current) for _ in range(batch_size)]
    if not retained or batch_size % 2:
        raise ValueError("Replay needs retained examples and an even batch size.")
    rows = [rng.choice(current) for _ in range(batch_size // 2)]
    rows += [rng.choice(retained) for _ in range(batch_size // 2)]
    rng.shuffle(rows)
    return rows


def inference_tokens(tokenizer, question, context):
    content = question
    if context:
        content = "Evidence (latest synthetic facts):\n" + "\n".join(context) + "\n\nQuestion: " + question
    return list(tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=True))


def pack_context(tokenizer, question, candidates, budget=384):
    """Admit whole facts by actual full-prompt tokens, including system and question."""
    if budget < 1:
        raise ValueError("Token budget must be positive.")
    selected = []
    tokens = inference_tokens(tokenizer, question, selected)
    if len(tokens) > budget:
        raise ValueError("System/question prompt alone exceeds the token budget.")
    for text in candidates:
        proposed = selected + [text]
        encoded = inference_tokens(tokenizer, question, proposed)
        if len(encoded) <= budget:
            selected, tokens = proposed, encoded
    return selected, tokens


def exact_answer(answer, expected):
    # Strip surrounding punctuation, never extract a correct code from a longer wrong answer.
    return answer.strip().strip('"\'`.,:;!? ').casefold() == expected.strip().casefold()


def tensor_digest(named_tensors):
    import torch
    digest = hashlib.sha256()
    for name, tensor in sorted(named_tensors):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def parameter_digest(model, trainable):
    return tensor_digest([(name, value) for name, value in model.named_parameters()
                          if value.requires_grad == trainable])


def event(out, stage, **fields):
    record = {"stage": stage, **fields}
    with (out / "progress.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def _batch_tensors(rows, pad_id, device):
    import torch
    width = max(len(row["input_ids"]) for row in rows)
    return {
        "input_ids": torch.tensor([row["input_ids"] + [pad_id] * (width - len(row["input_ids"])) for row in rows], device=device),
        "attention_mask": torch.tensor([[1] * len(row["input_ids"]) + [0] * (width - len(row["input_ids"])) for row in rows], device=device),
        "labels": torch.tensor([row["labels"] + [-100] * (width - len(row["labels"])) for row in rows], device=device),
    }


def scaled_optimizer_step(loss, optimizer, parameters, scaler, clip_fn):
    """Let AMP skip overflowing gradients before counting an applied update."""
    enabled = scaler.is_enabled()
    before = scaler.get_scale()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    clip_fn(parameters, 1.0, error_if_nonfinite=not enabled)
    scaler.step(optimizer)
    scaler.update()
    return not enabled or scaler.get_scale() >= before


def train_stage(model, tokenizer, current, retained, steps, seed, device, out, name, max_length=192):
    import torch
    def encoded_row(row):
        return dict(encode_example(tokenizer, row, max_length), entity=row["entity"], question=row["question"])
    encoded = [encoded_row(row) for row in current]
    replay = None if retained is None else [encoded_row(row) for row in retained]
    if not encoded or replay == []:
        raise ValueError("Training pools must be nonempty.")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    trainable = [value for value in model.parameters() if value.requires_grad]
    if not trainable or any(value.requires_grad for name, value in model.named_parameters() if "lora_" not in name):
        raise ValueError("Only nonempty LoRA parameters may be trainable.")
    before_adapter = parameter_digest(model, True)
    before_base = parameter_digest(model, False)
    optimizer = torch.optim.AdamW(trainable, lr=3e-4)
    use_cuda = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    losses, total_tokens, target_tokens, entity_exposures, question_exposures = [], 0, 0, {}, {}
    updates, skipped = 0, 0
    started = time.monotonic()
    model.train()
    for attempt in range(1, 4 * steps + 1):
        rows = sample_batch(encoded, replay, rng)
        for row in rows:
            entity_exposures[row["entity"]] = entity_exposures.get(row["entity"], 0) + 1
            question_exposures[row["question"]] = question_exposures.get(row["question"], 0) + 1
        batch = _batch_tensors(rows, tokenizer.pad_token_id, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16) if use_cuda else contextlib.nullcontext():
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss in {name} at attempted batch {attempt}.")
        applied = scaled_optimizer_step(loss, optimizer, trainable, scaler, torch.nn.utils.clip_grad_norm_)
        updates += int(applied)
        skipped += int(not applied)
        losses.append(float(loss.detach().cpu()))
        total_tokens += sum(len(row["input_ids"]) for row in rows)
        target_tokens += sum(row["target_tokens"] for row in rows)
        if attempt == 1 or not applied or updates % 16 == 0 or updates == steps:
            event(out, name, step=updates, attempted_batches=attempt,
                  skipped_updates=skipped, loss=losses[-1])
        if updates == steps:
            break
    else:
        raise ValueError(f"AMP overflow recovery exhausted {4 * steps} attempted batches in {name}; "
                         f"only {updates}/{steps} optimizer updates applied, {skipped} skipped.")
    if use_cuda:
        torch.cuda.synchronize()
    after_adapter, after_base = parameter_digest(model, True), parameter_digest(model, False)
    if before_base != after_base:
        raise ValueError("Frozen base weights changed during adapter training.")
    if before_adapter == after_adapter:
        raise ValueError("Adapter weights did not change; this was not a successful training run.")
    destination = out / name
    model.save_pretrained(destination)
    tokenizer.save_pretrained(destination)
    report = {"stage": name, "optimizer_steps": updates, "attempted_batches": attempt,
        "skipped_updates": skipped, "batch_size": 4, "examples_seen": 4 * attempt,
        "applied_examples": 4 * updates,
        "input_tokens_seen": total_tokens, "target_tokens_seen": target_tokens,
        "seconds": time.monotonic() - started, "losses": losses,
        "adapter_before_sha256": before_adapter, "adapter_after_sha256": after_adapter,
        "base_before_sha256": before_base, "base_after_sha256": after_base,
        "base_unchanged": True, "adapter_changed": True,
        "entity_exposures": entity_exposures, "question_exposures": question_exposures,
        "current_pool": len(encoded), "retained_pool": len(replay) if replay is not None else 0}
    (out / (name + "-training.json")).write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(model, tokenizer, questions, current_facts, device, out, condition, use_rag, token_budget=384):
    import torch
    from memory_lab import Memory
    model.eval()
    records = []
    with contextlib.closing(Memory(":memory:")) as store:
        retrieval_backend = "sqlite_fts5_candidate_filter" if store.fts_enabled else "python_token_candidate_filter"
        for fact in current_facts:
            store.add("latest-facts", "user", f"Project {fact['entity']} access label is {fact['answer']}.")
        for row in questions:
            candidates = store.retrieve(row["entity"], "rag", k=len(current_facts), budget=100_000) if use_rag else []
            selected, tokens = pack_context(tokenizer, row["question"], [item["text"] for item in candidates], token_budget)
            inputs = torch.tensor([tokens], dtype=torch.long, device=device)
            started = time.monotonic()
            with torch.inference_mode():
                result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(result[0, len(tokens):], skip_special_tokens=True)
            records.append({"id": row["id"], "kind": row["kind"], "question": row["question"],
                "expected": row["answer"], "answer": answer, "passed": exact_answer(answer, row["answer"]),
                "input_tokens": len(tokens), "output_tokens": int(result.shape[1] - len(tokens)),
                "retrieved_facts": selected, "seconds": time.monotonic() - started})
    metrics = {}
    for kind in sorted({row["kind"] for row in records}):
        subset = [row for row in records if row["kind"] == kind]
        metrics[kind] = {"correct": sum(row["passed"] for row in subset), "count": len(subset),
                         "accuracy": sum(row["passed"] for row in subset) / len(subset)}
    report = {"condition": condition, "use_rag": use_rag, "full_prompt_token_budget": token_budget,
        "retrieval_backend": retrieval_backend,
        "metrics": metrics, "correct": sum(row["passed"] for row in records), "count": len(records), "records": records}
    (out / (condition + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    event(out, "evaluated", condition=condition, correct=report["correct"], count=report["count"])
    return report


def _load_dependencies():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    return torch, AutoModelForCausalLM, AutoTokenizer, LoraConfig, PeftModel, get_peft_model


def run(out, steps=64, seed=42, device="cuda"):
    from training_data import build_dataset, data_hash
    torch, AutoModelForCausalLM, AutoTokenizer, LoraConfig, PeftModel, get_peft_model = _load_dependencies()
    if device != "cuda" or not torch.cuda.is_available():
        raise ValueError("The actual pilot requires CUDA. Use --self-check only for a tiny CPU gradient check.")
    if steps < 1:
        raise ValueError("steps must be positive.")
    data = build_dataset(seed)
    (out / "dataset.json").write_text(json.dumps(data, indent=2) + "\n")
    versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "accelerate")}
    provenance = {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "dataset_sha256": data_hash(data),
        "seed": seed, "steps_per_stage": steps, "versions": versions,
        "device": device, "gpu": torch.cuda.get_device_name(0),
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in (Path(__file__).name, "training_data.py", "memory_lab.py")},
        "scope": data["scope"], "rank": 8, "lora_alpha": 16, "learning_rate": 3e-4,
        "training_max_tokens": 192, "full_prompt_token_budget": 384}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    event(out, "loading_model", model=MODEL_ID, revision=MODEL_REVISION, gpu=provenance["gpu"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    def base_model():
        return AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
            torch_dtype=torch.float16, trust_remote_code=False, attn_implementation="eager").to(device)
    torch.manual_seed(seed)
    model = base_model()
    evaluations = [evaluate(model, tokenizer, data["questions"], data["current_facts"], device, out,
                            "unadapted_" + mode, rag) for mode, rag in (("closed", False), ("rag", True))]
    config = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0,
                        target_modules=["q_proj", "v_proj"], bias="none")
    model = get_peft_model(model, config)
    provenance["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    provenance["total_parameters"] = sum(p.numel() for p in model.parameters())
    stages = [train_stage(model, tokenizer, data["train_stage1"], None, steps, seed, device, out, "stage1")]
    shared_hash = stages[0]["adapter_after_sha256"]
    stage1_retained = evaluate(model, tokenizer, [row for row in data["questions"] if row["kind"] == "retained"],
                              data["stage1"], device, out, "stage1_retained", False)
    del model
    torch.cuda.empty_cache()
    for name, replay in (("sequential", None), ("replay", data["train_replay"])):
        model = PeftModel.from_pretrained(base_model(), out / "stage1", is_trainable=True)
        if parameter_digest(model, True) != shared_hash:
            raise ValueError("Stage-two branches did not start from the exact same stage-one adapter.")
        stage = train_stage(model, tokenizer, data["train_stage2"], replay, steps, seed + 1,
                            device, out, name)
        stage["shared_stage1_sha256"] = shared_hash
        stages.append(stage)
        for mode, rag in (("closed", False), ("rag", True)):
            evaluations.append(evaluate(model, tokenizer, data["questions"], data["current_facts"], device,
                                        out, name + "_" + mode, rag))
        del model
        torch.cuda.empty_cache()
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    result = {"status": "complete", "experiment": "synthetic-lora-memory-pilot", "self_check": False,
        "provenance": provenance, "training": stages, "evaluations": evaluations,
        "stage1_retained": stage1_retained,
        "limitations": ["One synthetic development seed and a small model; not a paper benchmark or a general memory result.",
            "Equal optimizer steps and batch sizes are controlled; training token counts can differ and are reported.",
            "The same actual tokenizer-based prompt limit applies; realized inference tokens can differ.",
            "Replay excludes obsolete updated values; it tests a curated replay policy rather than autonomous memory discovery.",
            "RAG uses the latest factual store and an unadapted base model, so no trained-memory advantage is assumed.",
            "Exact code scoring can reject otherwise understandable responses. No expert or significance claim is made."]}
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    event(out, "complete", evaluations=len(evaluations), optimizer_steps=sum(stage["optimizer_steps"] for stage in stages))
    return result


def self_check(out):
    """Actual random tiny-model updates, not a pretrained-model quality result."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = get_peft_model(Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32,
        intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128)), LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8,
        lora_dropout=0, target_modules=["q_proj", "v_proj"], bias="none"))
    before, base_before = parameter_digest(model, True), parameter_digest(model, False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6]])
    labels = inputs.clone()
    labels[:, :3] = -100
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=inputs, labels=labels).loss
        if not torch.isfinite(loss):
            raise ValueError("Tiny model produced a nonfinite training loss.")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    after, base_after = parameter_digest(model, True), parameter_digest(model, False)
    assert before != after and base_before == base_after
    result = {"status": "complete", "self_check": True, "scope": "random-tiny-Qwen-CPU-gradient-check-only",
        "optimizer_steps": 2, "masked_prompt_tokens": 3, "losses": losses,
        "adapter_changed": True, "base_unchanged": True,
        "adapter_before_sha256": before, "adapter_after_sha256": after}
    (out / "self-check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=positive, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", choices=["cuda"])
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    try:
        return self_check(out) if args.self_check else run(out, args.steps, args.seed, args.device)
    except Exception as exc:
        (out / "failed-status.json").write_text(json.dumps({"status": "failed", "error_type": type(exc).__name__,
            "message": str(exc), "self_check": args.self_check}, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
