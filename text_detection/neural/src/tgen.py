"""Generate modern AI texts (allowed in Unconstrained: "data generated with LLMs", must be described in the report).

Why: the test is written by newer chat assistants than our 11 training generators (2019-2023). Small 2024 instruct
models write in today's assistant style (markdown, em dashes, "delve", tidy structure), so their texts teach the
model what modern AI text looks like. The generator LLMs only make TRAINING data: they never see the test texts and
are not part of the prediction pipeline (so they do not count toward the 1B / 2 GB limit).

Prompts = the training rows' own `prompt` column (e.g. 'Write the body of a BBC news article titled "...". Do not
repeat the title.'), so every generated text has a source document, a domain and a matching human text in training."""
import re
import threading
import time

import numpy as np
import pandas as pd

MODELS = [("gen-qwen", "Qwen/Qwen2.5-1.5B-Instruct", 24),
          ("gen-smollm", "HuggingFaceTB/SmolLM2-1.7B-Instruct", 24),
          ("gen-phi", "microsoft/Phi-3.5-mini-instruct", 8)]
CHAT_MODELS = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
# a first line like "Sure! Here's a news article about ...:" is chat-interface talk, not part of the text
_PREAMBLE = re.compile(r"^\s*(sure|certainly|of course|absolutely|here(?: is|'s| are)|below is|i'd be happy)[^\n]{0,160}\n+",
                       re.IGNORECASE)


def pick_prompts(path_train, n_per_model, n_models, seed=0):
    """One prompt per source document (taken from a chat-model row), balanced over the 8 domains, a DIFFERENT
    sample of sources for each generator model. Returns a list (one DataFrame per model)."""
    cols = ["source_id", "model", "domain", "prompt"]
    d = pd.concat([c[c.model.isin(CHAT_MODELS) & c.prompt.notna()]
                   for c in pd.read_csv(path_train, usecols=cols, chunksize=100_000)])
    d = d.drop_duplicates("source_id").sample(frac=1.0, random_state=seed)
    per_dom = int(np.ceil(n_per_model / d.domain.nunique()))
    out = [[] for _ in range(n_models)]
    for _, g in d.groupby("domain"):
        for k in range(n_models):
            out[k].append(g.iloc[k * per_dom:(k + 1) * per_dom])
    return [pd.concat(o, ignore_index=True)[["source_id", "domain", "prompt"]] for o in out]


def clean(text):
    t = _PREAMBLE.sub("", text.strip(), count=1).strip()
    return t


def load(name_or_path, device, half=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path)
    tok.padding_side = "left"                       # generation continues after the prompt: pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(name_or_path)
    m = (m.half() if half and str(device).startswith("cuda") else m.float()).to(device).eval()
    return tok, m


def _inputs(tok, prompts):
    if getattr(tok, "chat_template", None):
        return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                for p in prompts]
    return list(prompts)


def _generate(tok, model, device, prompts, max_new, seed):
    import torch
    torch.manual_seed(seed)
    enc = tok(_inputs(tok, prompts), return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    with torch.inference_mode():
        out = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=max_new,
                             pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def generate(name, prompts, devices, batch_size, max_new=450, budget_s=1800, seed=0, log=print):
    """Texts for `prompts` (None where the time budget ran out). One model copy per GPU, each takes every other batch.
    fp16 first; if a model overflows in fp16 (inf/nan error), it is reloaded in fp32 and the batch is repeated."""
    out = [None] * len(prompts)
    batches = [list(range(b, min(b + batch_size, len(prompts)))) for b in range(0, len(prompts), batch_size)]
    t0 = time.time()

    def worker(k, device):
        try:
            _work(k, device)
        except Exception as e:          # a failed GPU must not hide the other one's texts
            log(f"  {name} {device}: ERROR {type(e).__name__}: {e}")

    def _work(k, device):
        tok, m = load(name, device)
        done = 0
        for j in range(k, len(batches), len(devices)):
            if time.time() - t0 > budget_s:
                log(f"  {name} {device}: time budget reached after {done} batches")
                break
            idx = batches[j]
            try:
                texts = _generate(tok, m, device, [prompts[i] for i in idx], max_new, seed + j)
            except RuntimeError as e:
                if "inf" not in str(e) and "nan" not in str(e):
                    raise
                log(f"  {name} {device}: fp16 overflow -> fp32")
                del m
                tok, m = load(name, device, half=False)
                texts = _generate(tok, m, device, [prompts[i] for i in idx], max_new, seed + j)
            for i, t in zip(idx, texts):
                out[i] = t
            done += 1
            if done % 10 == 0:
                log(f"  {name} {device}: {done} batches, {time.time() - t0:.0f}s")
        del m

    th = [threading.Thread(target=worker, args=(k, d)) for k, d in enumerate(devices)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out
