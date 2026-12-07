# -*- coding: utf-8 -*-
"""LoRA fine-tuning for CellGemma (Stage-1), reply-token CE only.

Follows cellgemma-brain's recipe: LoRA r=16 alpha=32 on q_proj/o_proj only,
everything else frozen (MLP blocks, norms, lm_head, PLE table), bf16,
gradient checkpointing, AdamW lr=1e-4 cosine, loss on reply tokens only.
"""
from __future__ import annotations
import argparse, json, math, os, random, time
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="model/weights")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=50)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    recs = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit:
        recs = recs[: args.limit]
    print(f"[lora] {len(recs)} records", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True, device_map={"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    total_steps = max(1, int(math.ceil(len(recs) * args.epochs / args.grad_accum)))
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = min(10, max(1, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))

    def encode(rec):
        p = tok(rec["prompt"], add_special_tokens=False)["input_ids"]
        r = tok(rec["reply"], add_special_tokens=False)["input_ids"]
        ids = p + r
        if len(ids) > args.max_seq:
            return None
        labels = [-100] * len(p) + r
        return ids, labels

    step, micro, t0, losses = 0, 0, time.time(), []
    order = list(range(len(recs)))
    rng = random.Random(args.seed)
    for ep in range(int(math.ceil(args.epochs))):
        rng.shuffle(order)
        for i in order:
            enc = encode(recs[i])
            if enc is None:
                continue
            ids, labels = enc
            ids_t = torch.tensor([ids], device="cuda")
            lab_t = torch.tensor([labels], device="cuda")
            L = len([x for x in labels if x != -100])   # reply tokens
            # logits at position t predict token t+1 -> keep L+1 logits, drop the last
            try:
                out = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t),
                            use_cache=False, logits_to_keep=L + 1)
                logits = out.logits[:, :L, :]
            except TypeError:
                out = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), use_cache=False)
                logits = out.logits[:, -L - 1:-1, :]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                   lab_t[:, -L:].reshape(-1), ignore_index=-100)
            (loss / args.grad_accum).backward()
            losses.append(float(loss.detach()))
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    print(f"[lora] step {step}/{total_steps} loss {np.mean(losses[-20:]):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
                if step >= total_steps:
                    break
        if step >= total_steps:
            break
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    json.dump({"steps": step, "records": len(recs), "loss_last": float(np.mean(losses[-20:])) if losses else None,
               "lr": args.lr, "r": args.r, "alpha": args.alpha, "epochs": args.epochs,
               "max_seq": args.max_seq, "grad_accum": args.grad_accum},
              open(os.path.join(args.out, "train_log.json"), "w"), indent=2)
    print(f"[lora] done steps={step} loss={np.mean(losses[-20:]):.4f} -> {args.out}")

if __name__ == "__main__":
    main()
