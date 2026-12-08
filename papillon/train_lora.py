#!/usr/bin/env python3
"""
LoRA SFT of Llama-3.1-8B-Instruct on the mixed Prompt-Creator + Aggregator data (runs on the GPU node).
One adapter learns BOTH roles, because the paper's pipeline uses the same local model for both modules.

  python train_lora.py --model_path /home/USER/models/Llama-3.1-8B-Instruct \
      --train_file data/train.jsonl --val_file data/val.jsonl --out_dir /home/USER/runs/sft_v1

Loss is computed on the assistant message only (prompt tokens are masked with -100). Examples longer than
--max_len tokens are SKIPPED (never truncated: a truncated answer would teach the model to stop mid-format).
Saves: <out_dir>/adapter (best epoch by val loss), <out_dir>/merged (full bf16 model for vLLM), train_summary.json
"""
import argparse
import inspect
import json
import random
from pathlib import Path


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def build_example(tok, messages, max_len):
    """-> (input_ids, labels) with prompt masked, or None if too long. Pure python so it can be unit-tested."""
    prompt_text = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(messages, tokenize=False)
    assert full_text.startswith(prompt_text), "chat template: full text does not start with the prompt text"
    answer_text = full_text[len(prompt_text):]            # assistant content + end-of-turn token
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]   # template already contains <|begin_of_text|>
    a_ids = tok(answer_text, add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    if len(ids) > max_len:
        return None
    return ids, [-100] * len(p_ids) + a_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, help="local folder with Llama-3.1-8B-Instruct")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--val_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_merge", action="store_true")
    args = ap.parse_args()

    import torch
    # cluster: cuDNN attention fails with CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH -> use flash / mem-efficient SDPA instead
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, Trainer,
                              TrainingArguments, set_seed)

    set_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def make_ds(path, name):
        items, skipped, lens = [], 0, []
        for r in load_jsonl(path):
            ex = build_example(tok, r["messages"], args.max_len)
            if ex is None:
                skipped += 1
                continue
            items.append({"input_ids": ex[0], "labels": ex[1]})
            lens.append(len(ex[0]))
        print(f"[{name}] kept {len(items)} | skipped (too long) {skipped} | "
              f"tokens mean {sum(lens) / max(1, len(lens)):.0f} max {max(lens) if lens else 0}")
        return items, {"kept": len(items), "skipped_too_long": skipped, "max_tokens": max(lens) if lens else 0}

    train_items, train_stats = make_ds(args.train_file, "train")
    val_items, val_stats = make_ds(args.val_file, "val")

    class DS(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, i): return self.items[i]

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(batch), m), -100, dtype=torch.long)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    import math
    steps_per_epoch = max(1, math.ceil(len(train_items) / args.grad_accum))
    warmup_steps = max(1, int(0.05 * steps_per_epoch * args.epochs))     # explicit steps: works in old and new transformers
    print(f"[train] steps/epoch {steps_per_epoch} | warmup steps {warmup_steps}")
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        lr_scheduler_type="cosine", warmup_steps=warmup_steps, weight_decay=0.0, bf16=True, logging_steps=5,
        save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, report_to="none", remove_unused_columns=False, seed=args.seed,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        **{eval_key: "epoch"})
    trainer = Trainer(model=model, args=targs, train_dataset=DS(train_items), eval_dataset=DS(val_items),
                      data_collator=collate, callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])
    trainer.train()
    metrics = trainer.evaluate()
    print("final val metrics:", metrics)

    trainer.save_model(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    summary = {"args": vars(args), "train": train_stats, "val": val_stats, "final_eval": metrics,
               "log_history": trainer.state.log_history}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    if not args.no_merge:
        del trainer, model
        torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
        merged = PeftModel.from_pretrained(base, str(out / "adapter")).merge_and_unload()
        merged.save_pretrained(str(out / "merged"), safe_serialization=True)
        tok.save_pretrained(str(out / "merged"))
        print("merged model saved to", out / "merged")


if __name__ == "__main__":
    main()
