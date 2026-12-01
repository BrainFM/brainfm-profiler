"""Minimal 3D I-JEPA for brain MRI, with the checks that tell you whether its predictions mean anything.

Idea and follow-ups: representation_utility/JEPA_IDEAS.md. Server setup: scripts/jepa_build_cache.py.

What it does
  A context encoder sees part of a 128^3 volume (16^3 patches -> 8^3 = 512 tokens). A predictor guesses the
  embeddings that a target encoder (EMA copy, no gradient) produces at two hidden 2x2x2 token blocks
  (about a quarter of the head). The loss compares embeddings, never voxels. Target blocks are drawn only
  where tokens are mostly head, because background is trivially predictable.

Checks logged during training (logs/jepa3d_<run>.csv)
  loss vs baseline_loss   baseline = always predict the batch-mean target; loss must sit clearly below it
  top1 vs chance          does each predicted embedding retrieve its own target among all targets in the batch?
  std_per_dim, eff_rank   collapse monitors on a held-out eval set (mean-pooled embeddings, one per volume)
  pool_consistency        sequence-direction consistency among the eval datasets (paper's metric, no target data)

Usage (source configs/env.sh first)
  python scripts/jepa3d.py --smoke                                  # random tensors, checks the code runs
  python scripts/jepa3d.py --run s1 --max-steps 20                  # time a few steps
  python scripts/jepa3d.py --run s1 --epochs 50                     # Mac: small model, fp32
  python scripts/jepa3d.py --run b1 --size base --batch 32 --epochs 300 --amp bf16 --compile   # 48 GB GPU
  python scripts/jepa3d.py --run b1 --resume                        # continue weights/jepa3d/b1/last.pt
  python scripts/jepa3d.py --run b1 --export                        # outputs/emb_jepa_b1.parquet
Then add ("jepa_b1", "I-JEPA", ...) to ENCODERS in sequence_consistency.py and run the usual LODO scripts.

Learning rate scales linearly with batch: lr = --base-lr * batch / 8 (default base 1.5e-4).

Caveat: pretraining uses all 17 datasets (no labels). For a clean LODO claim, pretrain with
--exclude <held-out datasets> or note the overlap, as for the foundation models in the paper.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import LOG, OUT, SEED, WEIGHTS, get_device  # noqa: E402

P, G = 16, 8          # patch size, grid side (128 / 16)
N = G ** 3            # 512 tokens
N_TGT = 16            # 2 blocks of 2^3 tokens
MODS = ["T1", "T1c", "T2", "FLAIR"]
SIZES = {             # dim, heads, encoder depth, predictor depth
    "small": (384, 6, 6, 4),     # ~12M + 7M params
    "base": (768, 12, 12, 6),    # ViT-B/16-like, ~86M + 43M params
}


# ----------------------------------------------------------------------------- model

def transformer(dim, heads, depth):
    layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


def gather(t, idx):
    """Pick tokens idx (B, n) from t (B, N, D)."""
    return torch.gather(t, 1, idx[..., None].expand(-1, -1, t.size(-1)))


class Encoder(nn.Module):
    def __init__(s, dim, heads, depth):
        super().__init__()
        s.patch = nn.Conv3d(1, dim, P, P)
        s.pos = nn.Parameter(torch.randn(1, N, dim) * .02)
        s.blocks, s.norm = transformer(dim, heads, depth), nn.LayerNorm(dim)

    def forward(s, x, keep=None):
        t = s.patch(x).flatten(2).transpose(1, 2) + s.pos
        if keep is not None:
            t = gather(t, keep)  # context encoder sees only context tokens
        return s.norm(s.blocks(t))


class Predictor(nn.Module):
    def __init__(s, dim, heads, depth):
        super().__init__()
        s.mask = nn.Parameter(torch.zeros(1, 1, dim))
        s.pos = nn.Parameter(torch.randn(1, N, dim) * .02)
        s.blocks, s.norm = transformer(dim, heads, depth), nn.LayerNorm(dim)

    def forward(s, z, ctx_idx, tgt_idx):
        pos = s.pos.expand(z.size(0), -1, -1)
        queries = s.mask + gather(pos, tgt_idx)  # "what is at these positions?"
        h = s.blocks(torch.cat([z + gather(pos, ctx_idx), queries], 1))
        return s.norm(h[:, z.size(1):])


def sample_mask(fg, rng, blk=2, n_blocks=2, min_fg=0.5, tries=50):
    """One volume, on CPU (runs inside DataLoader workers). fg: (N,) bool numpy, token is head.

    Targets: n_blocks non-overlapping blk^3 token blocks, each mostly head. The head covers only ~40-250 of the
    512 tokens (see JEPA_IDEAS.md), so 2 blocks of 2^3 = 16 tokens hide about a quarter of a typical brain.
    Context: every other token. Fixed sizes, so a batch stacks.
    """
    grid = np.arange(N).reshape(G, G, G)
    taken, blocks = set(), []

    def draw():
        i, j, k = rng.integers(0, G - blk + 1, 3)
        return grid[i:i + blk, j:j + blk, k:k + blk].ravel()

    while len(blocks) < n_blocks:
        for _ in range(tries):
            t = draw()
            if fg[t].mean() > min_fg and not taken.intersection(t.tolist()):
                break
        else:  # no head block found (e.g. empty mask): any non-overlapping block
            while taken.intersection(t.tolist()):
                t = draw()
        blocks.append(t)
        taken.update(t.tolist())
    tgt = np.concatenate(blocks)
    return np.setdiff1d(np.arange(N), tgt), tgt


# ----------------------------------------------------------------------------- checks

@torch.no_grad()
def check_predictions(p, y):
    """Loss of the trivial predictor, and whether each prediction retrieves its own target."""
    p, y = p.float(), y.float()
    base = F.smooth_l1_loss(y.mean((0, 1), keepdim=True).expand_as(y).contiguous(), y).item()
    pf = F.normalize(p.reshape(-1, p.size(-1)), dim=-1)
    yf = F.normalize(y.reshape(-1, y.size(-1)), dim=-1)
    top1 = ((pf @ yf.T).argmax(1) == torch.arange(len(pf), device=pf.device)).float().mean().item()
    return dict(baseline_loss=base, top1=top1, chance=1 / len(pf))


def collapse_stats(E):
    """E: (n_volumes, D) numpy. Per-dimension std and effective rank (exp entropy of singular values)."""
    E = E - E.mean(0)
    s = np.linalg.svd(E, compute_uv=False)
    q = s / s.sum()
    return dict(std_per_dim=float(E.std(0).mean()),
                eff_rank=float(np.exp(-(q * np.log(np.clip(q, 1e-12, None))).sum())))


def pool_consistency(E, mods, dsets):
    """Mean agreement of each dataset's sequence offsets with the other datasets' (paper, Sec. 4.2)."""
    from sequence_consistency import agreement, offsets
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(E)
    multi = [s for s in sorted(set(dsets)) if len(set(mods[dsets == s])) > 1]
    if len(multi) < 2:
        return float("nan")
    offs = {s: offsets(X[dsets == s], mods[dsets == s])[0] for s in multi}
    return float(np.mean([agreement(offs[s], [offs[e] for e in multi if e != s]) for s in multi]))


# ----------------------------------------------------------------------------- data

def foreground_tokens(vol, frac=0.3):
    """vol: (128,128,128) after resample+crop, before z-scoring. Token is head if > frac of its voxels are.

    frac=0.3, not 0.5: thick-slice MS-60 FLAIR never fills half a token (0 tokens at 0.5, ~60 at 0.3).
    In non-skull-stripped datasets this is head, not brain.
    """
    thr = 0.05 * np.percentile(vol, 99)
    m = (vol > thr).reshape(G, P, G, P, G, P).mean((1, 3, 5))
    return m.reshape(-1) > frac


def cache_path(cache, image_id):
    return Path(cache) / f"{image_id}.npz"


def prepare_volume(path):
    """NIfTI -> (z-scored float32 128^3, head-token mask). Same geometry as the paper's encoders."""
    from io_utils import center_crop_pad, load_volume, normalize, resample_iso
    data, zooms = load_volume(path)
    vol = center_crop_pad(resample_iso(data, zooms))
    return normalize(vol), foreground_tokens(vol)


def write_cache(f, x, fg):
    np.savez_compressed(f, x=x.astype(np.float16), fg=fg)


class MRIVolumes(torch.utils.data.Dataset):
    """Reads the cache first; falls back to the NIfTI path in file_index.parquet only when an item is not cached,
    so a server with a full cache never needs the original files."""

    def __init__(self, df, cache=None):
        self.df = df.reset_index(drop=True)
        self.cache = Path(cache) if cache else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        f = cache_path(self.cache, r["image_id"]) if self.cache else None
        if f is not None and f.exists():
            z = np.load(f)
            x, fg = z["x"].astype(np.float32), z["fg"]
        else:
            x, fg = prepare_volume(r["path"])
            if f is not None:
                write_cache(f, x, fg)
        rng = np.random.default_rng(torch.randint(2 ** 31, (1,)).item())  # torch seeds each worker differently
        ctx, tgt = sample_mask(fg, rng)
        return torch.from_numpy(x)[None], torch.from_numpy(ctx), torch.from_numpy(tgt), i


def load_index(exclude=()):
    import pandas as pd
    df = pd.read_parquet(OUT / "file_index.parquet")
    return df[~df["dataset"].isin(exclude)].reset_index(drop=True)


def eval_subset(df, per_dataset=40):
    """Fixed eval set: multi-sequence datasets, up to per_dataset volumes each, balanced over sequences."""
    import pandas as pd
    d = df[df["modality"].isin(MODS)]
    multi = [s for s, g in d.groupby("dataset") if g["modality"].nunique() > 1]
    d = d[d["dataset"].isin(multi)]
    n_mod = d.groupby("dataset")["modality"].nunique()
    parts = [g.sample(min(len(g), per_dataset // n_mod[ds]), random_state=SEED)
             for (ds, _), g in d.groupby(["dataset", "modality"])]
    return pd.concat(parts).reset_index(drop=True)


# ----------------------------------------------------------------------------- train / embed

def autocast(device, amp):
    if amp == "none":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16)


@torch.no_grad()
def embed(encoder, loader, device, amp):
    encoder.eval()
    out = []
    for x, *_ in loader:
        with autocast(device, amp):
            out.append(encoder(x.to(device, non_blocking=True)).mean(1).float().cpu().numpy())
    return np.concatenate(out)


def cosine_lr(step, total, base, warmup):
    if step < warmup:
        return base * step / max(1, warmup)
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def build(device, size="small", lr=1.5e-4):
    dim, heads, enc_depth, pred_depth = SIZES[size]
    enc = Encoder(dim, heads, enc_depth).to(device)
    tgt = copy.deepcopy(enc).requires_grad_(False)
    pred = Predictor(dim, heads, pred_depth).to(device)
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=lr, weight_decay=0.05)
    return enc, tgt, pred, opt


def train_step(nets, opt, x, ctx_idx, tgt_idx, m, device, amp):
    """nets = (enc, tgt, pred, enc_fwd, tgt_fwd, pred_fwd): *_fwd may be torch.compile wrappers of the first three."""
    enc, tgt, pred, enc_fwd, tgt_fwd, pred_fwd = nets
    with autocast(device, amp):
        with torch.no_grad():
            h = tgt_fwd(x)
            y = gather(F.layer_norm(h.float(), (h.size(-1),)), tgt_idx)  # targets: no gradient
        p = pred_fwd(enc_fwd(x, ctx_idx), ctx_idx, tgt_idx)
    loss = F.smooth_l1_loss(p.float(), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([*enc.parameters(), *pred.parameters()], 1.0)
    opt.step()
    with torch.no_grad():  # EMA: target encoder follows slowly
        torch._foreach_mul_(list(tgt.parameters()), m)
        torch._foreach_add_(list(tgt.parameters()), list(enc.parameters()), alpha=1 - m)
    return loss.item(), p.detach(), y


def smoke(device, size, amp):
    torch.manual_seed(SEED)
    enc, tgt, pred, opt = build(device, size)
    nets = (enc, tgt, pred, enc, tgt, pred)
    B = 2
    x = torch.randn(B, 1, 128, 128, 128, device=device)
    rng = np.random.default_rng(SEED)
    masks = [sample_mask(np.ones(N, bool), rng) for _ in range(B)]
    ctx = torch.from_numpy(np.stack([c for c, _ in masks])).to(device)
    tg = torch.from_numpy(np.stack([t for _, t in masks])).to(device)
    for step in range(3):
        loss, p, y = train_step(nets, opt, x, ctx, tg, 0.996, device, amp)
        print(f"step {step}: loss={loss:.4f}", check_predictions(p, y))
    print(f"smoke test OK (size={size}, amp={amp}, device={device})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="default", help="run name: weights/jepa3d/<run>/, logs/jepa3d_<run>.csv")
    ap.add_argument("--size", choices=list(SIZES), default="small")
    ap.add_argument("--amp", choices=["auto", "bf16", "none"], default="auto", help="auto = bf16 on CUDA only")
    ap.add_argument("--compile", action="store_true", help="torch.compile the three networks (CUDA)")
    ap.add_argument("--device", default=None, help="override, e.g. cuda:1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--base-lr", type=float, default=1.5e-4, help="lr at batch 8; scaled linearly with --batch")
    ap.add_argument("--eval-every", type=int, default=500, help="steps between collapse/consistency evals")
    ap.add_argument("--cache", default=str(OUT / "jepa_cache"), help="volume cache (scripts/jepa_build_cache.py)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (timing, quick tests)")
    ap.add_argument("--exclude", nargs="*", default=[], help="datasets left out of pretraining")
    args = ap.parse_args()
    device = args.device or get_device()
    amp = args.amp if args.amp != "auto" else ("bf16" if device.startswith("cuda") else "none")
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.smoke:
        return smoke(device, args.size, amp)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ck_dir = WEIGHTS / "jepa3d" / args.run
    ck_dir.mkdir(parents=True, exist_ok=True)
    ck = ck_dir / "last.pt"
    if args.export and not ck.exists():
        sys.exit(f"no checkpoint at {ck}: train first")

    saved = torch.load(ck, map_location=device) if (args.resume or args.export) and ck.exists() else None
    if saved is not None and saved["args"]["size"] != args.size:
        print(f"using size={saved['args']['size']} from the checkpoint")
        args.size = saved["args"]["size"]
    lr = args.base_lr * args.batch / 8
    enc, tgt, pred, opt = build(device, args.size, lr)
    state = {"step": 0, "epoch": 0}
    if saved is not None:
        enc.load_state_dict(saved["enc"]); tgt.load_state_dict(saved["tgt"]); pred.load_state_dict(saved["pred"])
        opt.load_state_dict(saved["opt"]); state = saved["state"]
        print(f"resumed {ck} at epoch {state['epoch']}, step {state['step']}")
    fwd = (torch.compile(enc), torch.compile(tgt), torch.compile(pred)) if args.compile else (enc, tgt, pred)
    nets = (enc, tgt, pred, *fwd)

    cache = args.cache or None
    mk = lambda d, shuffle: torch.utils.data.DataLoader(
        MRIVolumes(d, cache), batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
        drop_last=shuffle, persistent_workers=args.workers > 0, pin_memory=device.startswith("cuda"))

    if args.export:
        import pandas as pd
        full = load_index()
        E = embed(fwd[1], mk(full, False), device, amp)
        meta = full[["image_id", "dataset", "domain", "patient", "modality"]]
        out = pd.concat([meta, pd.DataFrame(E, columns=[f"emb_{i}" for i in range(E.shape[1])])], axis=1)
        path = OUT / f"emb_jepa_{args.run}.parquet"
        out.to_parquet(path, index=False)
        print(f"wrote {path}: {len(out)} rows")
        return

    df = load_index(args.exclude)
    train_loader = mk(df, True)
    ev = eval_subset(df)
    eval_loader = mk(ev, False)
    total = args.epochs * len(train_loader)
    warmup = min(2000, total // 10)
    log_path = LOG / f"jepa3d_{args.run}.csv"
    new_log = not log_path.exists() or not args.resume
    logf = open(log_path, "w" if new_log else "a", newline="")
    w = csv.writer(logf)
    if new_log:
        w.writerow(["epoch", "step", "lr", "m", "loss", "baseline_loss", "top1", "chance",
                    "std_per_dim", "eff_rank", "pool_consistency", "sec_per_step"])
    n_params = sum(p.numel() for p in [*enc.parameters(), *pred.parameters()]) / 1e6
    print(f"run={args.run} size={args.size} ({n_params:.0f}M params) amp={amp} compile={args.compile} "
          f"batch={args.batch} lr={lr:.2e} | {len(df)} train / {len(ev)} eval volumes, {total} steps, {device}")

    def save():
        torch.save(dict(enc=enc.state_dict(), tgt=tgt.state_dict(), pred=pred.state_dict(),
                        opt=opt.state_dict(), state=state, args=vars(args)), ck)

    t0 = t_last = time.time()
    done = False
    for epoch in range(state["epoch"], args.epochs):
        enc.train(); pred.train()
        for x, ctx, tg, _ in train_loader:
            step = state["step"]
            cur_lr = cosine_lr(step, total, lr, warmup)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            m = 0.996 + (1.0 - 0.996) * step / max(1, total)
            x, ctx, tg = (t.to(device, non_blocking=True) for t in (x, ctx, tg))
            loss, p, y = train_step(nets, opt, x, ctx, tg, m, device, amp)
            row = [epoch, step, f"{cur_lr:.2e}", f"{m:.5f}", f"{loss:.5f}"]
            if step % 50 == 0:
                c = check_predictions(p, y)
                sps = (time.time() - t_last) / (50 if step else 1)
                t_last = time.time()
                row += [f"{c['baseline_loss']:.5f}", f"{c['top1']:.4f}", f"{c['chance']:.4f}"]
                print(f"ep {epoch} step {step} loss {loss:.4f} base {c['baseline_loss']:.4f} "
                      f"top1 {c['top1']:.3f} (chance {c['chance']:.3f}) {sps:.2f}s/step "
                      f"{(time.time() - t0) / 3600:.2f}h", flush=True)
            else:
                row += ["", "", ""]
                sps = None
            if step % args.eval_every == 0:
                E = embed(fwd[1], eval_loader, device, amp)
                cs = collapse_stats(E)
                pc = pool_consistency(E, ev["modality"].to_numpy(), ev["dataset"].to_numpy())
                row += [f"{cs['std_per_dim']:.4f}", f"{cs['eff_rank']:.1f}", f"{pc:.4f}"]
                print(f"  eval: std {cs['std_per_dim']:.4f} eff_rank {cs['eff_rank']:.1f} "
                      f"pool_consistency {pc:.3f}", flush=True)
                enc.train(); pred.train()
                t_last = time.time()
            else:
                row += ["", "", ""]
            row.append(f"{sps:.3f}" if sps is not None else "")
            w.writerow(row)
            state["step"] += 1
            if args.max_steps and state["step"] >= args.max_steps:
                done = True
                break
        if done:
            print(f"stopped at --max-steps {args.max_steps} after {time.time() - t0:.0f}s (no checkpoint saved)")
            break
        state["epoch"] = epoch + 1
        logf.flush()
        save()
    logf.close()


if __name__ == "__main__":
    main()
