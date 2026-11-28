"""Tabular UNCONSTRAINED: train our own recurrent network (GRU / LSTM) in PyTorch on a Kaggle GPU.

What it does, in simple words:
- reads every training sequence (raw 112 columns + targets) once into a disk-backed array;
- trains a ONE-DIRECTIONAL recurrent network: row t only ever sees rows 0..t (no look-ahead), and the memory
  starts from zero at the start of every sequence (reset per seq_ix); seq_ix is never an input;
- early stopping on validation sequences 0-99 (full weighted Pearson, every scored row);
- writes the predictions on validation sequences 100-749, rows 100, 102, ..., 19998 (the same rows as the laptop cache
  of the train-only v13 parts), so the blend with v13 is chosen and judged on the laptop;
- checks whole sequence == chunked == row by row, no look-ahead, and times one sequence on the CPU.

Inputs per row: 112 raw columns (a5-a7: the missing code -5.199 -> 0, plus 3 flags), log(1 + step) / 10, and optionally
EMAs of the raw columns (spans 10 / 100 / 1000, computed causally with a linear filter, first row ema = x).
Nothing here reads the test file.
"""
import gc, glob, json, math, os, shutil, sys, threading, queue, time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from scipy.signal import lfilter

SEQ_LEN = 20_000
FIRST = 99                       # rows 0-98 are warm-up (no prediction)
RAW_COLS = []
for _inst in ("i0", "i1"):
    RAW_COLS += [f"{_inst}_p{i}" for i in range(22)] + [f"{_inst}_v{i}" for i in range(22)]
    RAW_COLS += [f"{_inst}_dp{i}" for i in range(4)] + [f"{_inst}_dv{i}" for i in range(4)]
RAW_COLS += [f"a{i}" for i in range(8)]
MISS_IDX = [RAW_COLS.index(c) for c in ("a5", "a6", "a7")]
EMA_SPANS = (10, 100, 1000)
VAL_ROWS = np.arange(100, SEQ_LEN, 2)          # rows of the laptop cache v13_preds.npz (9,950 per sequence)
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def find_file(name, data_dir=None):
    if data_dir:
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            return p
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if hits:
        return hits[0]
    raise FileNotFoundError(name)


# ----------------------------------------------------------------------------- data
def load_split(path, seq_list, mm_path=None, threads=4):
    """Raw columns (float16) and targets (float32) of the given sequences (= row groups), in that order."""
    pf = pq.ParquetFile(path)
    n = len(seq_list)
    shape = (n, SEQ_LEN, len(RAW_COLS))
    if mm_path:
        X = np.lib.format.open_memmap(mm_path, mode="w+", dtype=np.float16, shape=shape)
    else:
        X = np.empty(shape, dtype=np.float16)
    Y = np.empty((n, SEQ_LEN, 2), dtype=np.float32)
    cols = ["seq_ix", "step_in_seq"] + RAW_COLS + ["t0", "t1"]

    def one(i):
        f = pq.ParquetFile(path)          # one handle per call: safe across threads
        t = f.read_row_group(int(seq_list[i]), columns=cols)
        step = t["step_in_seq"].to_numpy()
        seq = t["seq_ix"].to_numpy()
        if len(step) != SEQ_LEN or not np.array_equal(step, np.arange(SEQ_LEN)) or seq.min() != seq.max():
            raise ValueError(f"row group {seq_list[i]} is not one complete ordered sequence")
        X[i] = np.column_stack([t[c].to_numpy() for c in RAW_COLS]).astype(np.float16)
        Y[i, :, 0] = t["t0"].to_numpy()
        Y[i, :, 1] = t["t1"].to_numpy()
        return int(seq[0])

    from concurrent.futures import ThreadPoolExecutor
    seq_ids = [None] * n
    with ThreadPoolExecutor(threads) as ex:
        for k, (i, s) in enumerate(zip(range(n), ex.map(one, range(n)))):
            seq_ids[i] = s
            if (k + 1) % 500 == 0:
                log(f"  loaded {k + 1}/{n} sequences of {os.path.basename(path)}")
    if mm_path:
        X.flush()
    return X, Y, seq_ids


def make_inputs(xb16, use_ema):
    """xb16: (B, T, 112) float16 raw rows of whole sequences from row 0. Returns (B, T, F) float32. Causal per row."""
    x = xb16.astype(np.float32)
    B, T, _ = x.shape
    miss = x[:, :, MISS_IDX] < -5.0
    xm = x[:, :, MISS_IDX]
    xm[miss] = 0.0
    x[:, :, MISS_IDX] = xm
    step = np.log1p(np.arange(T, dtype=np.float32)) / 10.0
    parts = [x, miss.astype(np.float32), np.broadcast_to(step[None, :, None], (B, T, 1))]
    if use_ema:
        for s in EMA_SPANS:
            a = 2.0 / (s + 1.0)
            zi = (1.0 - a) * x[:, 0:1, :]                       # so that ema[0] = x[0]
            e = lfilter([a], [1.0, -(1.0 - a)], x, axis=1, zi=zi)[0]
            parts.append(e.astype(np.float32))
    return np.ascontiguousarray(np.concatenate(parts, axis=2), dtype=np.float32)


def n_inputs(use_ema):
    return len(RAW_COLS) + 3 + 1 + (len(RAW_COLS) * len(EMA_SPANS) if use_ema else 0)


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    """input layer -> one-directional GRU/LSTM (memory) -> small head -> (t0, t1) [+ optional helper outputs]."""

    def __init__(self, n_in, hidden=128, layers=2, rnn="gru", dropout=0.0, n_out=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU())
        R = nn.GRU if rnn == "gru" else nn.LSTM
        self.rnn = R(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, n_out))

    def forward(self, x, h=None):
        z = self.inp(x)
        o, h = self.rnn(z, h)
        return self.head(torch.cat([o, z], dim=-1)), h


class TCN(nn.Module):
    """Causal convolution network ("WaveNet / TCN"): stacked 1-D filters with growing gaps (dilation 1, 2, 4, ..., 512),
    so row t sees rows t-2046..t and never a later row. Instead of a memory, its "state" between chunks is simply the
    last R = 2046 rows of its input (zeros before the sequence starts), so chunked == whole sequence == row by row."""

    def __init__(self, n_in, channels=128, levels=10, kernel=3, dropout=0.0, n_out=2):
        super().__init__()
        self.k = kernel
        self.dil = [2 ** i for i in range(levels)]
        self.R = (kernel - 1) * sum(self.dil)
        self.inp = nn.Sequential(nn.Linear(n_in, channels), nn.GELU())
        self.convs = nn.ModuleList([nn.Conv1d(channels, channels, kernel, dilation=d) for d in self.dil])
        self.mixes = nn.ModuleList([nn.Conv1d(channels, channels, 1) for _ in self.dil])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * channels, channels), nn.GELU(), nn.Linear(channels, n_out))

    def forward(self, x, h=None):
        z = self.inp(x)                                          # (B, L, C)
        B, L, C = z.shape
        ctx = z.new_zeros(B, self.R, C) if h is None else h.to(z.dtype)
        full = torch.cat([ctx, z], dim=1)                        # (B, R + L, C): the past this chunk may look at
        y = full.transpose(1, 2)
        for conv, mix, d in zip(self.convs, self.mixes, self.dil):
            cut = (self.k - 1) * d                               # no padding: each layer only uses rows already seen
            y = y[:, :, cut:] + mix(self.drop(torch.nn.functional.gelu(conv(torch.nn.functional.gelu(y)))))
        o = y.transpose(1, 2)                                    # (B, L, C): exactly the L new rows
        return self.head(torch.cat([o, z], dim=-1)), full[:, -self.R:]


def n_outputs(cfg):
    return 2 + 2 * len(cfg.get("aux_lags", []))


def build_model(cfg, n_in):
    if cfg.get("rnn") == "tcn":
        return TCN(n_in, cfg["hidden"], cfg.get("levels", 10), 3, cfg.get("dropout", 0.0), n_outputs(cfg))
    return Net(n_in, cfg["hidden"], cfg["layers"], cfg["rnn"], cfg.get("dropout", 0.0), n_outputs(cfg))


def detach(h):
    if h is None:
        return None
    if isinstance(h, tuple):
        return tuple(t.detach() for t in h)
    return h.detach()


@torch.no_grad()
def predict(model, X16, use_ema, device, batch=16, chunk=5000, rows=None):
    """Whole sequences, fp32, memory carried across chunks (identical to one long pass). Returns (n, T or len(rows), 2)."""
    model.eval()
    n = len(X16)
    out = np.empty((n, SEQ_LEN if rows is None else len(rows), 2), dtype=np.float32)
    for g in range(0, n, batch):
        xb = make_inputs(np.asarray(X16[g:g + batch]), use_ema)
        h, parts = None, []
        for c0 in range(0, SEQ_LEN, chunk):
            p, h = model(torch.from_numpy(xb[:, c0:c0 + chunk]).to(device), h)
            parts.append(p[..., :2].float().cpu().numpy())
        P = np.concatenate(parts, axis=1)
        out[g:g + batch] = P if rows is None else P[:, rows]
    model.train()
    return out


def wp_np(y, p):
    """The competition metric (weighted Pearson, both targets) on flattened rows."""
    res = []
    for k in range(2):
        yy = np.clip(y[:, k].astype(np.float64), -2, 2)
        pp = np.clip(p[:, k].astype(np.float64), -2, 2)
        w = np.abs(yy)
        sw = w.sum()
        my, mp = (w * yy).sum() / sw, (w * pp).sum() / sw
        dy, dp = yy - my, pp - mp
        c = (w * dy * dp).sum() / sw
        sy, sp = math.sqrt((w * dy * dy).sum() / sw), math.sqrt((w * dp * dp).sum() / sw)
        res.append(0.0 if sy < 1e-8 or sp < 1e-8 else c / (sy * sp))
    return (res[0] + res[1]) / 2, res[0], res[1]


def loss_fn(p, y, mask, kind):
    """p, y: (B, L, 2) fp32; mask: (L,) bool (scored rows). |target|-weighted, like the metric."""
    p, y = p[:, mask], y[:, mask].clamp(-2, 2)
    w = y.abs()
    sw = w.sum(dim=(0, 1)) + 1e-6
    mse = ((w * (p - y) ** 2).sum(dim=(0, 1)) / sw).mean()
    if kind == "mse":
        return mse
    my = (w * y).sum(dim=(0, 1)) / sw
    mp = (w * p).sum(dim=(0, 1)) / sw
    dy, dp = y - my, p - mp
    cov = (w * dy * dp).sum(dim=(0, 1)) / sw
    sy = ((w * dy * dy).sum(dim=(0, 1)) / sw).sqrt()
    sp = ((w * dp * dp).sum(dim=(0, 1)) / sw + 1e-8).sqrt()
    wp = cov / (sy * sp + 1e-8)
    return (1.0 - wp.mean()) + 0.05 * mse          # small MSE term keeps the output on the target's scale


# ----------------------------------------------------------------------------- one experiment
def aux_targets(yb, c0, c1, lags):
    """Helper ("hindsight") targets: for row t, the TRUE target of row t - lag (a training label, never an input).
    Returns (B, L, 2 * n_lags) and the mask of rows where t - lag >= 0 and t is a scored row."""
    rows = np.arange(c0, c1)
    ys, ok = [], np.ones(len(rows), dtype=bool)
    for lag in lags:
        src = rows - lag
        ys.append(yb[:, np.clip(src, 0, None)])
        ok &= src >= 0
    return np.ascontiguousarray(np.concatenate(ys, axis=2)), ok & (rows >= FIRST)


def run_experiment(cfg, data, out_dir, device, deadline):
    """Options in cfg (besides the network): wavg = decay of a running average of the weights (0 = off), saved and judged
    instead of the raw weights; aux_lags / aux_w = hindsight helper outputs; full = train on train + ALL validation for
    the fixed step sizes in fixed_lrs (no early stopping; its validation scores are then in-sample, not honest)."""
    import copy
    name = cfg["name"]
    torch.manual_seed(cfg.get("seed", 42))
    rng = np.random.default_rng(cfg.get("seed", 42))
    use_ema = cfg.get("ema", False)
    full = cfg.get("full", False)
    lags = cfg.get("aux_lags", [])
    Xtr, Ytr, Xes, Yes, Xvf, Yvf, val_ids = data
    sources = [(Xtr, Ytr)] + ([(Xes, Yes), (Xvf, Yvf)] if full else [])
    offsets = np.cumsum([0] + [len(x) for x, _ in sources])
    n_tr = int(offsets[-1])
    n_in = n_inputs(use_ema)
    model = build_model(cfg, n_in).to(device)
    wavg = float(cfg.get("wavg", 0.0))
    avg = copy.deepcopy(model) if wavg > 0 else None
    n_par = sum(p.numel() for p in model.parameters())
    log(f"=== {name}: {cfg} | inputs {n_in} | outputs {n_outputs(cfg)} | {n_par:,} weights ({n_par * 4 / 1e6:.1f} MB)"
        f" | training sequences {n_tr}{' (train + validation: scores below are IN-SAMPLE)' if full else ''}")
    lr0 = cfg["fixed_lrs"][0] if full else cfg.get("lr", 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=cfg.get("wd", 1e-4))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    B, L = cfg.get("batch", 32), cfg.get("chunk", 2000)
    t_start = time.time()
    budget = min(cfg.get("budget_min", 180) * 60, deadline - time.time() - 25 * 60)
    es_rows = np.arange(FIRST, SEQ_LEN)
    best, best_ep, bad, history = -1.0, -1, 0, []
    best_path = os.path.join(out_dir, f"{name}.pt")

    def judge():
        """The weights we evaluate and save: the running average if it is on, else the raw weights."""
        return avg if avg is not None else model

    def fetch(idx):
        xs, ys = [], []
        for k, (X_, Y_) in enumerate(sources):
            j = idx[(idx >= offsets[k]) & (idx < offsets[k + 1])] - offsets[k]
            if len(j):
                xs.append(np.asarray(X_[j]))
                ys.append(Y_[j])
        return np.concatenate(xs), np.concatenate(ys)

    # background thread prepares the next batch of whole sequences while the GPU trains on this one
    def producer(order, q, halt):
        for g in range(0, len(order), B):
            if halt.is_set():
                break
            xb, yb = fetch(np.sort(order[g:g + B]))
            q.put((make_inputs(xb, use_ema), yb))
        q.put(None)

    n_epochs = len(cfg["fixed_lrs"]) if full else cfg.get("max_epochs", 30)
    stop = False
    for ep in range(n_epochs):
        if full:
            for gr in opt.param_groups:
                gr["lr"] = cfg["fixed_lrs"][ep]
        te = time.time()
        q = queue.Queue(maxsize=2)
        halt = threading.Event()
        th = threading.Thread(target=producer, args=(rng.permutation(n_tr), q, halt), daemon=True)
        th.start()
        tot, cnt = 0.0, 0
        while True:
            item = q.get()
            if item is None:
                break
            xb, yb = item
            h = None
            for c0 in range(0, SEQ_LEN, L):
                c1 = min(c0 + L, SEQ_LEN)
                x = torch.from_numpy(xb[:, c0:c1]).to(device, non_blocking=True)
                y = torch.from_numpy(yb[:, c0:c1]).to(device, non_blocking=True)
                mask = torch.from_numpy(np.arange(c0, c1) >= FIRST).to(device)
                if not bool(mask.any()):
                    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                        _, h = model(x, h)
                    h = detach(h)
                    continue
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    p, h = model(x, h)
                p = p.float()
                loss = loss_fn(p[..., :2], y, mask, cfg.get("loss", "mse"))
                if lags:
                    ya, ma = aux_targets(yb, c0, c1, lags)
                    if ma.any():
                        ya_t = torch.from_numpy(ya).to(device)
                        ma_t = torch.from_numpy(ma).to(device)
                        aux = [loss_fn(p[..., 2 + 2 * i:4 + 2 * i], ya_t[..., 2 * i:2 * i + 2], ma_t, "mse")
                               for i in range(len(lags))]
                        loss = loss + cfg.get("aux_w", 0.5) * torch.stack(aux).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if avg is not None:                      # running average of the weights (like the SWA MLP in Constrained)
                    with torch.no_grad():
                        for pa, pm in zip(avg.parameters(), model.parameters()):
                            pa.lerp_(pm.detach(), 1.0 - wavg)
                h = detach(h)
                tot += loss.item()
                cnt += 1
            if time.time() - t_start > budget:
                stop = True
                halt.set()
                while q.get() is not None:        # let the producer finish its current batch and exit
                    pass
                break
        th.join()
        P = predict(judge(), Xes, use_ema, device)
        s = wp_np(Yes[:, es_rows].reshape(-1, 2), P[:, es_rows].reshape(-1, 2))
        history.append({"epoch": ep + 1, "loss": tot / max(cnt, 1), "es_wp": s[0], "t0": s[1], "t1": s[2],
                        "min": (time.time() - te) / 60, "lr": opt.param_groups[0]["lr"], "partial": stop})
        log(f"{name} epoch {ep + 1}: train loss {tot / max(cnt, 1):.4f} | val 0-99 WP {s[0]:.4f} (t0 {s[1]:.4f}, t1 {s[2]:.4f})"
            f"{' IN-SAMPLE' if full else ''} | {(time.time() - te) / 60:.1f} min | lr {opt.param_groups[0]['lr']:.2e}"
            f"{' | budget reached' if stop else ''}")
        if full:                                       # fixed recipe: nothing is chosen, keep the last epoch
            best, best_ep = s[0], ep + 1
            torch.save(judge().state_dict(), best_path)
        elif s[0] > best:
            best, best_ep, bad = s[0], ep + 1, 0
            torch.save(judge().state_dict(), best_path)
        else:
            bad += 1
            for gr in opt.param_groups:
                gr["lr"] *= 0.5                       # no improvement: halve the step size
            if bad >= cfg.get("patience", 3):
                log(f"{name}: early stop (best epoch {best_ep}, WP {best:.4f})")
                break
        if stop:
            break

    # ---- best model: validation predictions on 100-749 (rows 100::2), alone scores
    model.load_state_dict(torch.load(best_path, map_location=device))
    PV = predict(model, Xvf, use_ema, device, rows=VAL_ROWS)
    YV = Yvf[:, VAL_ROWS]
    n_a = sum(1 for s in val_ids if s < 300)
    a = wp_np(YV[:n_a].reshape(-1, 2), PV[:n_a].reshape(-1, 2))
    b = wp_np(YV[n_a:].reshape(-1, 2), PV[n_a:].reshape(-1, 2))
    tag = " (IN-SAMPLE: trained on these sequences)" if full else ""
    log(f"{name} BEST epoch {best_ep}: val 0-99 {best:.4f} | alone 100-299 {a[0]:.4f} (t0 {a[1]:.4f}, t1 {a[2]:.4f})"
        f" | alone LOCKED 300-749 {b[0]:.4f} (t0 {b[1]:.4f}, t1 {b[2]:.4f}){tag}")
    np.savez_compressed(os.path.join(out_dir, f"val_preds_{name}.npz"), P=PV, seq_ix=np.array(val_ids), rows=VAL_ROWS,
                        insample=np.array(full))

    # ---- checks on the CPU (the submission runs on the CPU): whole == chunked == row by row, no look-ahead, timing
    cpu = torch.device("cpu")
    mc = build_model(cfg, n_in).to(cpu)
    mc.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    mc.eval()
    torch.set_num_threads(4)
    with torch.no_grad():
        xs = make_inputs(np.asarray(Xes[0:1]), use_ema)
        xt = torch.from_numpy(xs)
        t1 = time.time()
        whole, _ = mc(xt)
        cpu_s = time.time() - t1
        h, parts = None, []
        for c0 in range(0, SEQ_LEN, 1000):
            p, h = mc(xt[:, c0:c0 + 1000], h)
            parts.append(p)
        chunked = torch.cat(parts, 1)
        h, rows = None, []
        for t in range(300):
            p, h = mc(xt[:, t:t + 1], h)
            rows.append(p)
        rowwise = torch.cat(rows, 1)
        x2 = xt.clone()
        x2[:, 5000:] = torch.randn_like(x2[:, 5000:])          # scramble the future
        fut, _ = mc(x2)
        gpu_vs_cpu = float(np.abs(predict(model, Xes[0:1], use_ema, device)[0] - whole[0, :, :2].numpy()).max())
    checks = {"whole_vs_chunked": float((whole - chunked).abs().max()), "whole_vs_rowbyrow_300": float((whole[:, :300] - rowwise).abs().max()),
              "lookahead_change_before_5000": float((whole[:, :5000] - fut[:, :5000]).abs().max()),
              "gpu_vs_cpu": gpu_vs_cpu, "cpu_seconds_per_sequence_4_threads": cpu_s}
    log(f"{name} CHECKS: {json.dumps(checks)}  -> 300 test sequences on CPU about {cpu_s * 300 / 60:.1f} min")
    summary = {"name": name, "cfg": cfg, "best_epoch": best_ep, "es_wp": best, "alone_100_299": a, "alone_locked_300_749": b,
               "history": history, "checks": checks, "train_minutes": (time.time() - t_start) / 60, "n_weights": n_par,
               "insample": full}
    with open(os.path.join(out_dir, f"summary_{name}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    del model, opt, mc, avg
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# ----------------------------------------------------------------------------- main
def ram_available():
    """Bytes of RAM still available (Linux /proc/meminfo; elsewhere a guess of 8 GB)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        return 8e9


def main(configs, out_dir="/kaggle/working", data_dir=None, max_hours=11.3, smoke=False):
    deadline = T0 + max_hours * 3600
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", "| torch", torch.__version__)
    f_tr, f_va = find_file("train.parquet", data_dir), find_file("validation.parquet", data_dir)
    log("train:", f_tr, "| validation:", f_va)
    n_tr_all = pq.ParquetFile(f_tr).metadata.num_row_groups
    n_va_all = pq.ParquetFile(f_va).metadata.num_row_groups
    per_seq = SEQ_LEN * len(RAW_COLS) * 2
    tmp = "/tmp/unc" if os.path.isdir("/kaggle") else os.path.join(out_dir, "tmp")
    os.makedirs(tmp, exist_ok=True)
    free = shutil.disk_usage(tmp).free
    if smoke:
        tr_list, es_list, vf_list = list(range(6)), list(range(4)), [100, 101, 300, 301]
    else:
        es_list, vf_list = list(range(100)), list(range(100, n_va_all))
    # where the training rows live: a file on disk if the disk is big enough, else RAM (whichever holds more sequences)
    n_disk = max(0, int((free - 6e9) // per_seq))
    n_ram = max(0, int((ram_available() - 14e9) // per_seq))
    on_disk = n_disk >= min(n_tr_all, n_ram)
    if not smoke:
        n_fit = max(1, min(n_tr_all, n_disk if on_disk else n_ram))
        tr_list = list(range(n_fit))
    log(f"disk free in {tmp}: {free / 1e9:.1f} GB, RAM available {ram_available() / 1e9:.1f} GB -> training sequences "
        f"{len(tr_list)} of {n_tr_all} ({len(tr_list) * per_seq / 1e9:.1f} GB float16, {'on disk' if on_disk else 'in RAM'})")
    Xtr, Ytr, _ = load_split(f_tr, tr_list, mm_path=os.path.join(tmp, "Xtr.npy") if on_disk else None)
    log("train loaded")
    Xes, Yes, _ = load_split(f_va, es_list)
    Xvf, Yvf, val_ids = load_split(f_va, vf_list)
    log(f"validation loaded: early stopping {len(es_list)} seqs, final predictions {len(vf_list)} seqs")
    data = (Xtr, Ytr, Xes, Yes, Xvf, Yvf, val_ids)
    results = []
    for cfg in configs:
        need = cfg.get("budget_min", 180) * 60 * 0.5
        if time.time() + need > deadline:
            log(f"skip {cfg['name']}: not enough session time left")
            continue
        try:
            results.append(run_experiment(cfg, data, out_dir, device, deadline))
        except Exception as e:                 # one failed setting must not lose the others
            import traceback
            traceback.print_exc()
            log(f"{cfg['name']} FAILED: {e!r}")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        with open(os.path.join(out_dir, "all_summaries.json"), "w") as f:
            json.dump(results, f, indent=1)
    log("ALL DONE")
    for r in results:
        log(f"  {r['name']}: val0-99 {r['es_wp']:.4f} | 100-299 {r['alone_100_299'][0]:.4f} | locked {r['alone_locked_300_749'][0]:.4f}"
            f" | epochs {r['best_epoch']} | CPU {r['checks']['cpu_seconds_per_sequence_4_threads']:.2f} s/seq")
    try:
        os.remove(os.path.join(tmp, "Xtr.npy"))
    except OSError:
        pass
    return results


if __name__ == "__main__":
    smoke = os.environ.get("SMOKE") == "1"
    cfgs = json.loads(os.environ.get("CONFIGS", "[]"))
    main(cfgs, out_dir=os.environ.get("OUT_DIR", "/kaggle/working"), data_dir=os.environ.get("DATA_DIR"), smoke=smoke)
