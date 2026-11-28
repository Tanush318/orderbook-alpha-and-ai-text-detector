"""Fine-tuning a small pretrained encoder (DeBERTa-v3-small by default) as a human/machine scorer.

Allowed in Text Constrained (competition description: "small pretrained, non-generative models ... DeBERTa (base size or smaller)").
We start from the PLAIN pretrained checkpoint (never a model already trained to detect AI text) and train it on
our two training files only.

- Input: the cleaned text (tnorm.normalize), first MAX_LEN tokens.
- Output: one number per text (a logit); higher = more machine-like. Only the order matters for the grade.
- Loss: binary cross-entropy, human texts weighted up so both classes count equally.
- Augmentation: each time a text is shown, with probability `aug_share` one word-level attack is applied
  (typos, dropped articles, flipped capitals, changed digits), so the model learns to ignore them.
- Checkpoint choice: several times per epoch the model scores the early-stopping texts (TRAINING sources) with the
  official grade; the best state is kept."""
import copy
import glob
import json
import math
import os
import time

import numpy as np
import torch
from torch import nn

import taug
import tmetric

DEFAULT_MODEL = "microsoft/deberta-v3-base"


def find_local_weights(roots=("/kaggle/input",), hint="deberta"):
    """A folder with config.json whose path mentions `hint` (pretrained weights attached as a Kaggle input,
    for runs without internet). None if there is none."""
    for r in roots:
        for cfg in sorted(glob.glob(os.path.join(r, "**", "config.json"), recursive=True)):
            if hint in cfg.lower():
                return os.path.dirname(cfg)
    return None


def load(name_or_path, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1)
    # Newer transformers keep the checkpoint's own number format (fp16 for this model). Training needs fp32 weights:
    # mixed precision does the fp16 maths itself and refuses fp16 gradients ("Attempting to unscale FP16 gradients").
    model = model.float()
    return tok, model.to(device)


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def _batches(lengths, bs, rng, shuffle=True, mega=50):
    """'Smart batching': shuffle, then sort by length inside chunks of mega*bs texts, so each batch holds texts of
    similar length (less padding = faster) while the order stays random from batch to batch."""
    idx = rng.permutation(len(lengths)) if shuffle else np.arange(len(lengths))
    out = []
    for i in range(0, len(idx), mega * bs):
        chunk = idx[i:i + mega * bs]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        out += [chunk[j:j + bs] for j in range(0, len(chunk), bs)]
    if shuffle:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


def _encode(tok, texts, max_len, device):
    enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def predict(model, tok, texts, max_len=512, bs=64, device="cuda", amp=True):
    model.eval()
    lengths = np.array([len(t) for t in texts])
    out = np.zeros(len(texts), dtype=np.float32)
    for b in _batches(lengths, bs, np.random.default_rng(0), shuffle=False, mega=10 ** 9):
        enc = _encode(tok, [texts[i] for i in b], max_len, device)
        with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", enabled=amp and "cuda" in str(device)):
            out[b] = model(**enc).logits.float().squeeze(-1).cpu().numpy()
    return out


def train(model, tok, texts, y, es_texts, es_y, es_dom, cfg, log=print, device="cuda"):
    """cfg keys: max_len, bs, lr, epochs, warmup, weight_decay, evals_per_epoch, aug_share, seed, max_minutes."""
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    y = np.asarray(y, dtype=np.float32)
    w_h = float((y == 1).sum() / max((y == 0).sum(), 1))          # human weight -> both classes count equally
    lengths = np.array([len(t) for t in texts])
    steps_per_epoch = math.ceil(len(texts) / cfg["bs"])
    total = steps_per_epoch * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    # the schedule counts OPTIMIZER steps (one per grad_accum batches), not batches
    n_opt = math.ceil(total / max(1, cfg.get("grad_accum", 1)))
    warm = int(cfg["warmup"] * n_opt)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * max(0.0, (n_opt - s) / max(n_opt - warm, 1)))
    use_amp = "cuda" in str(device)
    scaler = (torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=use_amp))
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    eval_every = max(1, steps_per_epoch // cfg["evals_per_epoch"])
    grad_accum = max(1, cfg.get("grad_accum", 1))
    best = {"grade": -1.0, "step": 0, "state": None}
    history = []
    t0 = time.time()
    step = 0
    stop = False
    opt.zero_grad(set_to_none=True)
    for ep in range(cfg["epochs"]):
        model.train()
        run_loss = 0.0
        for b in _batches(lengths, cfg["bs"], rng):
            batch = []
            for i in b:
                t = texts[i]
                if rng.random() < cfg["aug_share"]:
                    t, _ = taug.augment_one(t, rng, taug.WORD_AUGS)
                batch.append(t)
            enc = _encode(tok, batch, cfg["max_len"], device)
            yt = torch.tensor(y[b], device=device)
            wt = torch.tensor(np.where(y[b] == 0, w_h, 1.0), dtype=torch.float32, device=device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                logits = model(**enc).logits.squeeze(-1)
            loss = (lossf(logits.float(), yt) * wt).sum() / (wt.sum() * grad_accum)
            scaler.scale(loss).backward()
            step += 1
            run_loss += loss.item() * grad_accum
            if step % grad_accum == 0 or step == total:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if step % eval_every == 0 or step == total:
                s = predict(model, tok, es_texts, cfg["max_len"], cfg["bs"] * 4, device)
                g = tmetric.tpr_at_fpr(es_y, s, es_dom)
                a = tmetric.auroc(es_y, s)
                mins = (time.time() - t0) / 60
                history.append({"step": step, "epoch": round(step / steps_per_epoch, 2), "loss": run_loss / eval_every,
                                "es_grade": round(g, 4), "es_auroc": round(a, 4), "minutes": round(mins, 1)})
                log(history[-1])
                run_loss = 0.0
                if g > best["grade"]:
                    best = {"grade": g, "step": step, "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}
                model.train()
                if mins > cfg["max_minutes"]:
                    log(f"time budget of {cfg['max_minutes']} min reached, stopping")
                    stop = True
                    break
        if stop:
            break
    model.load_state_dict(best["state"])
    log(f"best early-stopping grade {best['grade']:.4f} at step {best['step']} of {total}")
    return {"best_step": best["step"], "best_grade": best["grade"], "history": history, "total_steps": total}


def save(model, tok, folder):
    """fp16 weights (half the disk size; scores are unchanged to ~3 decimals)."""
    os.makedirs(folder, exist_ok=True)
    m = copy.deepcopy(model).half().cpu()
    m.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    return sum(os.path.getsize(p) for p in glob.glob(os.path.join(folder, "*")) if os.path.isfile(p))
