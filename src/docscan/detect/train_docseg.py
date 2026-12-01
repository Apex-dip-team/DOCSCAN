"""
docscan.detect.train_docseg -- train the learned document maps (detect/docseg.py).

    python -m docscan.detect.train_docseg --train data/synth/train [--train data/synth/train_extra] \
        --val data/synth/val [--epochs 20] [--out models/docseg.pt]

Scenes and their targets are cached once at CACHE_SIDE (long side) in data/cache/, then every
epoch draws random crops (close-up framing), flips, quarter turns and photometric jitter (colour,
gamma, blur, noise) so the network does not learn the generator's exact look.
Loss: BCE on both channels (border positives up-weighted) + soft Dice on the border.
Reports interior IoU and border F1 (2 px tolerance) on val after every epoch; keeps the best epoch.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from ..config import load_config, resolve_path
from ..data.annotations import list_annotations, load_annotation
from ..io_utils import read_image
from .docseg import MODEL_VERSION, _build_net, input_size, render_targets, to_tensor

log = logging.getLogger("docscan.detect.train_docseg")

CACHE_SIDE = 512


def _load_split(root: Path, cache_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """(images (N,h,w,3) uint8, targets (N,h,w,2) uint8) at CACHE_SIDE, landscape 4:3 frames.
    Scenes of another shape are letterboxed (all synthetic scenes are 1600 x 1200)."""
    files = list_annotations(root)
    key = hashlib.sha1(f"{root.resolve()}:{len(files)}:{CACHE_SIDE}:v1".encode()).hexdigest()[:12]
    cache = cache_dir / f"docseg_{root.name}_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"]
    w, h = CACHE_SIDE, CACHE_SIDE * 3 // 4
    xs = np.zeros((len(files), h, w, 3), np.uint8)
    ys = np.zeros((len(files), h, w, 2), np.uint8)
    t = time.time()
    for i, f in enumerate(files):
        ann = load_annotation(f)
        img = read_image(ann.image_path)
        xs[i] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        inter, border = render_targets(ann, w, h)
        ys[i, ..., 0], ys[i, ..., 1] = inter, border
        if i % 500 == 0:
            log.info("%s: cached %d/%d (%.0fs)", root.name, i, len(files), time.time() - t)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=xs, y=ys)
    return xs, ys


def _augment(rng: np.random.Generator, img: np.ndarray, tgt: np.ndarray, out_wh: Tuple[int, int]):
    """Random crop (40-100% of the side), flips, photometric jitter; output resized to out_wh."""
    h, w = img.shape[:2]
    s = rng.uniform(0.55, 1.0) if rng.random() < 0.6 else 1.0
    cw, ch = int(w * s), int(h * s)
    x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    img, tgt = img[y0:y0 + ch, x0:x0 + cw], tgt[y0:y0 + ch, x0:x0 + cw]
    img = cv2.resize(img, out_wh, interpolation=cv2.INTER_AREA)
    tgt = cv2.resize(tgt, out_wh, interpolation=cv2.INTER_NEAREST)
    if rng.random() < 0.5:
        img, tgt = img[:, ::-1], tgt[:, ::-1]
    if rng.random() < 0.5:
        img, tgt = img[::-1], tgt[::-1]
    f = img.astype(np.float32)
    # colour: per-channel gain (white balance), brightness, contrast, gamma
    f *= rng.uniform(0.85, 1.15, 3).astype(np.float32)
    f = (f - 128.0) * rng.uniform(0.7, 1.3) + 128.0 + rng.uniform(-30, 30)
    f = 255.0 * (np.clip(f, 0, 255) / 255.0) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.15:
        f[:] = f.mean(axis=2, keepdims=True)
    if rng.random() < 0.4:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.4:
        f += rng.normal(0, rng.uniform(2, 10), f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8), np.ascontiguousarray(tgt)


def _batches(rng, n: int, bs: int) -> List[np.ndarray]:
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n - bs + 1, bs)]


def evaluate(net, xs: np.ndarray, ys: np.ndarray, side: int, bs: int = 32) -> dict:
    """Interior IoU and border F1 (a predicted border pixel counts if a true one is within 2 px)."""
    import torch
    h, w = xs.shape[1:3]
    iw, ih = input_size(w, h, side)
    inter_i = inter_u = 0
    btp = bfp = bfn = 0
    k = np.ones((5, 5), np.uint8)
    net.eval()
    with torch.no_grad():
        for i in range(0, len(xs), bs):
            x = np.stack([cv2.resize(v, (iw, ih), interpolation=cv2.INTER_AREA) for v in xs[i:i + bs]])
            p = torch.sigmoid(net(to_tensor(x))).numpy()
            for j, pj in enumerate(p):
                t = cv2.resize(ys[i + j], (iw, ih), interpolation=cv2.INTER_NEAREST)
                pi, ti = pj[0] > 0.5, t[..., 0] > 0
                inter_i += int((pi & ti).sum())
                inter_u += int((pi | ti).sum())
                pb, tb = (pj[1] > 0.5).astype(np.uint8), t[..., 1].astype(np.uint8)
                btp += int((pb & cv2.dilate(tb, k)).sum())
                bfp += int((pb & ~cv2.dilate(tb, k).astype(bool)).sum())
                bfn += int((tb & ~cv2.dilate(pb, k).astype(bool)).sum())
    prec, rec = btp / max(btp + bfp, 1), (btp + 0.0) / max(btp + bfn, 1)
    return {"interior_iou": inter_i / max(inter_u, 1), "border_p": prec, "border_r": rec,
            "border_f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def train(train_roots, val_root, out, cfg, epochs: int = 20, bs: int = 24, lr: float = 2e-3,
          seed: int = 0, threads: int = 0, init=None) -> dict:
    import torch
    import torch.nn.functional as F
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = resolve_path(cfg.paths.data_root) / "cache"
    parts = [_load_split(Path(r), cache) for r in train_roots]
    xs, ys = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    vx, vy = _load_split(Path(val_root), cache)
    side = int(cfg.detect.learned.input_side)
    log.info("train %d scenes, val %d, input side %d", len(xs), len(vx), side)
    border_pos = float(ys[..., 1].mean())
    pos_w = torch.tensor([1.0, min(20.0, (1 - border_pos) / max(border_pos, 1e-6) / 4)]).view(1, 2, 1, 1)

    net = _build_net(pretrained=init is None)
    if init is not None:  # fine-tune from an earlier model (e.g. step 1's) instead of ImageNet
        net.load_state_dict(torch.load(init, map_location="cpu", weights_only=False)["state_dict"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(xs) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, hist = -1.0, []
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for b in _batches(rng, len(xs), bs):
            portrait = rng.random() < 0.3  # phone photos are often portrait
            h, w = xs.shape[1:3]
            iw, ih = input_size(w, h, side)
            pairs = [_augment(rng, xs[i], ys[i], (iw, ih)) for i in b]
            xb = np.stack([p[0] for p in pairs])
            yb = np.stack([p[1] for p in pairs]).astype(np.float32)
            if portrait:
                xb, yb = np.ascontiguousarray(np.rot90(xb, 1, (1, 2))), np.ascontiguousarray(np.rot90(yb, 1, (1, 2)))
            x = to_tensor(xb)
            y = torch.from_numpy(yb.transpose(0, 3, 1, 2).copy())
            logit = net(x)
            bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_w)
            pb = torch.sigmoid(logit[:, 1])
            dice = 1 - (2 * (pb * y[:, 1]).sum() + 1) / (pb.sum() + y[:, 1].sum() + 1)
            loss = bce + dice
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        m = evaluate(net, vx, vy, side)
        m.update(epoch=ep + 1, loss=tot / max(1, len(xs) // bs), secs=time.time() - t0)
        hist.append(m)
        log.info("epoch %d  loss %.4f  val interior IoU %.3f  border F1 %.3f (P %.3f R %.3f)  %.0fs",
                 ep + 1, m["loss"], m["interior_iou"], m["border_f1"], m["border_p"], m["border_r"], m["secs"])
        score = m["interior_iou"] + m["border_f1"]
        if score > best:
            best = score
            out = Path(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"version": MODEL_VERSION, "state_dict": net.state_dict(), "input_side": side,
                        "epoch": ep + 1, "val": m}, out)
    return {"history": hist, "best": max(hist, key=lambda m: m["interior_iou"] + m["border_f1"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the learned document maps")
    ap.add_argument("--train", action="append", default=None)
    ap.add_argument("--val", default="data/synth/val")
    ap.add_argument("--out", default=None, help="default: detect.learned.model_path")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--init", default=None, help="start from this model file instead of ImageNet weights")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    c = load_config(a.config)
    rep = train([resolve_path(r) for r in (a.train or ["data/synth/train"])], resolve_path(a.val),
                resolve_path(a.out or c.detect.learned.model_path), c, a.epochs, a.bs, a.lr, threads=a.threads,
                init=resolve_path(a.init) if a.init else None)
    from ..io_utils import write_json
    write_json(resolve_path("results/train_docseg.json"), rep)
    print("best:", rep["best"])
