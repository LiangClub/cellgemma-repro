#!/usr/bin/env python
"""Minimal, memory-frugal LoRA SFT for CellGemma on a single 24 GB GPU.

Key choices (see docs/18-finetune-playbook.md):
  * bf16 base + fp32 LoRA adapter (PEFT autocast), never fp16;
  * gradient checkpointing (use_reentrant=False) and ``use_cache=False``;
  * loss (and logits!) only on the target segment, not on the prompt;
  * optional CPU offload of the 3.03 B-parameter PLE table;
  * microbatch 1 x grad-accum 16, cosine schedule, grad-clip 1.0.

Example::

    USE_HUB_KERNELS=NO python code/scripts/train_lora.py \
      --model /work/weights --data runs/sft/train.jsonl \
      --out runs/lora-r16 --max-len 4096 --epochs 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # noqa: E402

try:
    from peft import LoraConfig, get_peft_model
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pip install peft>=0.14") from exc


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str, split: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("split", "train") == split:
                rows.append(r)
    return rows


class SFTDataset(Dataset):
    """Pre-tokenise prompt/target; labels are -100 on the prompt and padding."""

    def __init__(self, rows: list[dict], tok, max_len: int):
        self.items = []
        self.dropped = 0
        for r in rows:
            p_ids = tok(r["prompt"], add_special_tokens=False).input_ids
            t_ids = tok(r["target"], add_special_tokens=False).input_ids
            joint = tok(r["prompt"] + r["target"], add_special_tokens=False).input_ids
            if joint[: len(p_ids)] != p_ids:
                raise ValueError(f"{r.get('id')}: prompt is not a token prefix of prompt+target")
            ids = joint + [tok.eos_token_id]
            if len(ids) > max_len or len(t_ids) == 0:
                self.dropped += 1
                continue
            labels = [-100] * len(p_ids) + ids[len(p_ids) :]
            self.items.append({"ids": ids, "labels": labels, "p_len": len(p_ids), "t_len": len(ids) - len(p_ids)})
        if not self.items:
            raise SystemExit("no usable training rows (check --max-len and the jsonl)")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id: int = 0):
    n = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["ids"])
        ids[i, :L] = torch.tensor(b["ids"])
        labels[i, :L] = torch.tensor(b["labels"])
        mask[i, :L] = 1
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "labels": labels,
        "prompt_lens": [b["p_len"] for b in batch],
        "target_lens": [b["t_len"] for b in batch],
    }


def find_module(model, suffix: str):
    for name, mod in model.named_modules():
        if name.endswith(suffix):
            return mod
    raise AttributeError(f"module *{suffix} not found")


def offload_ple_to_cpu(model) -> None:
    """The PLE table is a 3.03 B-parameter sparse lookup: keep it off the GPU."""
    ple = find_module(model, "embed_tokens_per_layer")
    ple.to("cpu")
    orig = ple.forward

    def forward(ids, *a, **kw):
        return orig(ids.cpu(), *a, **kw).to(ids.device)

    ple.forward = forward  # instance-level override; ``orig`` is already bound


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/work/model/weights")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="all", help="all | attn | comma list")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--ple-cpu", action="store_true", help="offload the PLE table to CPU (saves ~5.7 GiB)")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap train/val rows")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.pad_token_id = 0
    tok.padding_side = "right"
    if tok.eos_token_id is None:
        raise SystemExit("tokenizer has no eos_token_id; target would never learn to stop")

    train_rows = read_jsonl(args.data, "train")
    val_rows = read_jsonl(args.data, "val")
    if args.limit:
        train_rows, val_rows = train_rows[: args.limit], val_rows[: args.limit]
    train_ds = SFTDataset(train_rows, tok, args.max_len)
    val_ds = SFTDataset(val_rows, tok, args.max_len) if val_rows else None
    print(f"train={len(train_ds)} val={len(val_ds) if val_ds else 0} dropped={train_ds.dropped}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation=args.attn,
    )
    model.to("cuda")
    if args.ple_cpu:
        offload_ple_to_cpu(model)
    for p in model.parameters():
        p.requires_grad_(False)

    if args.target_modules == "all":
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    elif args.target_modules == "attn":
        targets = ["q_proj", "o_proj"]
    else:
        targets = [s.strip() for s in args.target_modules.split(",") if s.strip()]
    cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=targets,
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    base = model.get_base_model()
    lm_head = base.get_output_embeddings()
    if lm_head is None:
        raise SystemExit("base model has no output embeddings (lm_head); cannot compute loss")
    txt = base.model
    if hasattr(txt, "language_model"):
        txt = txt.language_model
    softcap = getattr(base.config, "final_logit_softcapping", None)
    if softcap is None and hasattr(base.config, "text_config"):
        softcap = getattr(base.config.text_config, "final_logit_softcapping", None)
    print(f"transformer={type(txt).__name__} lm_head={type(lm_head).__name__} softcap={softcap}")

    train_loader = DataLoader(
        train_ds, batch_size=args.micro_batch, shuffle=True, collate_fn=collate, num_workers=0, pin_memory=True
    )
    val_loader = (
        DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate, num_workers=0) if val_ds else None
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    sched = get_cosine_schedule_with_warmup(opt, min(args.warmup, max(total_steps // 10, 1)), total_steps)

    def forward_loss(batch):
        ids = batch["input_ids"].cuda(non_blocking=True)
        mask = batch["attention_mask"].cuda(non_blocking=True)
        labels = batch["labels"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = txt(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            total, ntok = 0.0, 0
            for i in range(ids.shape[0]):
                p, L = int(batch["prompt_lens"][i]), int(batch["target_lens"][i])
                if L <= 0 or p < 1:
                    continue
                logits = lm_head(hidden[i, p - 1 : p - 1 + L])
                if softcap:
                    logits = torch.tanh(logits / softcap) * softcap
                total = total + F.cross_entropy(logits.float(), labels[i, p : p + L], reduction="sum")
                ntok += L
        return total / max(ntok, 1)

    @torch.no_grad()
    def evaluate() -> float:
        if val_loader is None:
            return float("nan")
        model.eval()
        losses = []
        for batch in val_loader:
            losses.append(float(forward_loss(batch)))
        model.train()
        return float(np.mean(losses))

    log: list[dict] = []
    best = float("inf")
    bad_epochs = 0
    global_step = 0
    tok_seen = 0
    t0 = time.time()
    model.train()
    stop = False

    for epoch in range(1, args.epochs + 1):
        for it, batch in enumerate(train_loader):
            loss = forward_loss(batch)
            if not torch.isfinite(loss):
                print(f"WARN non-finite loss at epoch {epoch} it {it}; skipping", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            (loss / args.grad_accum).backward()
            tok_seen += int(batch["attention_mask"].sum())
            last = it == len(train_loader) - 1
            if (it + 1) % args.grad_accum == 0 or last:
                torch.nn.utils.clip_grad_norm_(trainable, args.clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                lr = sched.get_last_lr()[0]
                peak = torch.cuda.max_memory_allocated() / 2**30
                rec = {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": round(float(loss), 4),
                    "lr": lr,
                    "peak_gib": round(peak, 2),
                    "tok_per_s": round(tok_seen / max(time.time() - t0, 1e-6)),
                }
                log.append(rec)
                print(json.dumps(rec), flush=True)
                (out / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
                if args.max_steps > 0 and global_step >= args.max_steps:
                    stop = True
                    break
        if stop:
            break
        if val_loader is None:
            model.save_pretrained(out / "last")
            tok.save_pretrained(out / "last")
            continue
        val = evaluate()
        print(f"epoch {epoch} val_loss={val:.4f}", flush=True)
        log.append({"epoch": epoch, "val_loss": round(val, 4)})
        if val == val and val < best:
            best, bad_epochs = val, 0
            model.save_pretrained(out / "best")
            tok.save_pretrained(out / "best")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stop", flush=True)
                break

    model.save_pretrained(out / "last")
    tok.save_pretrained(out / "last")
    (out / "run_config.json").write_text(
        json.dumps({**vars(args), "train_rows": len(train_ds), "val_rows": len(val_ds) if val_ds else 0}, indent=2),
        encoding="utf-8",
    )
    (out / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"done: {out} best_val={best:.4f} steps={global_step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
