"""Language-model (LM) features ("perplexity features") from a small pretrained LM (default GPT-2, 124M parameters).

Allowed (open-track rules): the LM only turns each text into a few
numbers (features). Those go INTO our own LightGBM, which gives the score. The LM never gives the answer itself.
Its size counts toward the 1B / 2 GB limit (GPT-2: 124M parameters, ~250 MB in fp16).

How it works: the LM reads the text word piece by word piece ("tokens") and, at every step, guesses the next token.
We record how good its guesses were. Machine text is usually very predictable for another LM; human text surprises it more.
Per text (its first `max_tokens` tokens):
- lm_logp_mean / lm_logp_std / lm_logp_p10 / lm_logp_p90: log-probability the LM gave to each real next token
  (closer to 0 = more predictable). -lm_logp_mean is the log of the "perplexity".
- lm_ent_mean: how unsure the LM was on average (entropy of its guess), whatever the real token was.
- lm_logrank_mean: average log(rank) of the real token among all the LM's guesses (0 = always its first guess).
- lm_top1 / lm_top10: share of tokens that were the LM's first guess / among its top 10 guesses.
- lm_fdg: the "Fast-DetectGPT" number (Bao et al., ICLR 2024): how much more predictable the text is than texts the
  LM would write itself = (sum of logp - sum of expected logp) / sqrt(sum of variances). It corrects for topics that
  are easy or hard to predict anyway."""
import threading
import time

import numpy as np
import pandas as pd

COLS = ["lm_logp_mean", "lm_logp_std", "lm_logp_p10", "lm_logp_p90", "lm_ent_mean", "lm_logrank_mean",
        "lm_top1", "lm_top10", "lm_fdg"]
DEFAULT_LM = "openai-community/gpt2"
QWEN_LM = "Qwen/Qwen2.5-0.5B"          # v3: a 2024 LM (494M parameters) that has seen modern chat-assistant text


def cols(prefix="lm"):
    """Column names for one LM: GPT-2 keeps "lm_..." (as in v2), a second LM gets its own prefix, e.g. "qw_..."."""
    return [prefix + c[2:] for c in COLS]


def load(name_or_path, device, half=True):
    """Tokenizer + LM in eval mode. fp16 on a GPU (half the memory, faster) unless half=False; fp32 on CPU."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForCausalLM.from_pretrained(name_or_path)
    model = (model.half() if half and str(device).startswith("cuda") else model.float()).to(device).eval()
    return tok, model


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def encode(texts, tok, max_tokens=256, max_chars=2000):
    """Token ids per text: a start token + the first max_tokens-1 tokens (only the start of a long text is read)."""
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    enc = tok([t[:max_chars] for t in texts], add_special_tokens=False)["input_ids"]
    return [[start] + e[:max_tokens - 1] for e in enc]


def _token_stats(model, ids, device, pad_id):
    """One batch -> per-token arrays (real tokens only): logp, entropy, expected logp, variance, rank."""
    import torch
    L = max(len(x) for x in ids)
    x = torch.full((len(ids), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids), L), dtype=torch.long)
    for j, s in enumerate(ids):
        x[j, :len(s)] = torch.tensor(s)
        att[j, :len(s)] = 1
    x, att = x.to(device), att.to(device)
    logits = model(input_ids=x, attention_mask=att).logits[:, :-1].float()     # guess for token t+1 from tokens <= t
    tgt = x[:, 1:]
    lp = torch.log_softmax(logits, -1)
    del logits
    tok_lp = lp.gather(-1, tgt[..., None]).squeeze(-1)
    rank = (lp > tok_lp[..., None]).sum(-1) + 1                                 # 1 = the LM's first guess
    p = lp.exp()
    mu = (p * lp).sum(-1)                                                       # expected logp (= -entropy)
    var = (p * lp * lp).sum(-1) - mu * mu
    del p, lp
    keep = att[:, 1:].bool()
    out = [t.float().cpu().numpy() for t in (tok_lp, mu, var, rank)]
    k = keep.cpu().numpy()
    return [[a[j][k[j]] for a in out] for j in range(len(ids))]


def _aggregate(lp, mu, var, rank):
    if len(lp) == 0:
        return [np.nan] * len(COLS)
    return [lp.mean(), lp.std(), np.percentile(lp, 10), np.percentile(lp, 90), -mu.mean(), np.log(rank).mean(),
            (rank == 1).mean(), (rank <= 10).mean(), (lp.sum() - mu.sum()) / np.sqrt(max(var.sum(), 1e-6))]


def _run(model, ids, order, device, pad_id, batch_size, out, log, every):
    import torch
    t0 = time.time()
    with torch.inference_mode():
        for b in range(0, len(order), batch_size):
            sel = order[b:b + batch_size]
            for i, st in zip(sel, _token_stats(model, [ids[i] for i in sel], device, pad_id)):
                out[i] = _aggregate(*st)
            if log and every and (b // batch_size) % every == 0:
                log(f"  LM {device}: {b + len(sel):,}/{len(order):,} texts, {time.time() - t0:.0f}s")


def features(texts, tok, models, devices, max_tokens=256, batch_size=16, max_chars=2000, log=None, every=500, prefix="lm"):
    """DataFrame (len(texts) x COLS), same order as `texts`. Texts are sorted by length so a batch has little padding.
    Several GPUs (Kaggle "T4 x2"): one model copy per GPU, each takes every other batch of the sorted list."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = encode(texts, tok, max_tokens, max_chars)
    order = np.argsort([len(x) for x in ids], kind="stable")
    out = np.full((len(texts), len(COLS)), np.nan, np.float64)
    if len(devices) == 1:
        _run(models[0], ids, order, devices[0], pad_id, batch_size, out, log, every)
    else:
        chunks = [order[b:b + batch_size] for b in range(0, len(order), batch_size)]
        parts = [np.concatenate(chunks[k::len(devices)]) if chunks[k::len(devices)] else np.array([], int)
                 for k in range(len(devices))]
        th = [threading.Thread(target=_run, args=(m, ids, part, d, pad_id, batch_size, out, log, every))
              for m, d, part in zip(models, devices, parts)]
        for t in th:
            t.start()
        for t in th:
            t.join()
    return pd.DataFrame(out.astype(np.float32), columns=cols(prefix))
